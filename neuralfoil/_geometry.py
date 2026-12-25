"""Fit Kulfan parameters to the coordinates of an airfoil, in the array library of the coordinates."""

import math
from collections.abc import Sequence
from types import NoneType
from typing import Any, NamedTuple

import numpy as np

from neuralfoil._arrays import (
    Array,
    as_like,
    full_precision,
    is_casadi,
    join,
    library,
    torch_is_compiling,
)
from neuralfoil._spec import N_WEIGHTS_PER_SIDE


class Placement(NamedTuple):
    """Where the unit-chord airfoil lies in the coordinates that it was fitted to."""

    x_leading_edge: Array
    y_leading_edge: Array
    chord: Array
    incidence: Array  # Of the chord line against the x-axis, positive nose up [degrees]


def _shape_functions(x: Array, is_upper: Array) -> Array:
    """Return the height at each x/c that a unit of each Kulfan parameter adds, in the last axis."""
    xp = library(x)
    # The slope of sqrt(x) is infinite at x = 0, which would make all derivatives NaN.
    sqrt_x = xp.where(x > 0, xp.sqrt(xp.where(x > 0, x, 1.0)), 0.0)
    n = N_WEIGHTS_PER_SIDE - 1
    shapes = [sqrt_x * (1 - x) * math.comb(n, i) * x**i * (1 - x) ** (n - i) for i in range(n + 1)]
    return xp.stack(
        [
            *(xp.where(is_upper, shape, 0.0) for shape in shapes),
            *(xp.where(is_upper, 0.0, shape) for shape in shapes),
            x * xp.clip(1 - x, 0, None) ** (n + 1.5),
            xp.where(is_upper, x / 2, -x / 2),
        ],
        axis=-1,
    )


# The shape functions are nearly dependent. These combinations of them are orthonormal at points with
# cosine spacing, and nearly so at those of real airfoils, so a fit in them loses hardly any digits.
_angles = np.linspace(0, 2 * np.pi, 401)
_reference = _shape_functions((1 + np.cos(_angles)) / 2, _angles <= np.pi)
_BASIS = np.linalg.inv(np.linalg.qr(_reference / math.sqrt(len(_angles)), mode="r"))
# Only matters for few points, which leave some combinations open: prefer small Kulfan weights.
_RIDGE = 1e-9 * _BASIS.T @ _BASIS


def fit_kulfan_parameters(
    coordinates: Any, conditions: Sequence[Any] = ()
) -> tuple[dict[str, Any], Placement]:
    """
    Fit Kulfan parameters to points around an airfoil that start at either trailing edge.

    Several airfoils are an array with the shape (..., n_points, 2), or a list of arrays that can
    have different numbers of points. Then, each result has the shape of the leading axes.
    """
    first = coordinates[0] if isinstance(coordinates, (list, tuple)) and coordinates else None
    is_array = not isinstance(first, (list, tuple, float, int, NoneType))
    if is_array and (is_casadi(first) or first.ndim == 2):
        fits = join(*[_fit(points, conditions) for points in coordinates])
        fit = library(fits).stack(fits, -2)
    else:
        fit = _fit(coordinates, conditions)
    values = [fit[..., i] for i in range(fit.shape[-1])]
    n = N_WEIGHTS_PER_SIDE
    return {
        "upper_weights": values[:n],
        "lower_weights": values[n : 2 * n],
        "leading_edge_weight": values[2 * n],
        "TE_thickness": values[2 * n + 1],
    }, Placement(*values[2 * n + 2 :])


def _fit(coordinates: Any, conditions: Sequence[Any]) -> Array:
    """Return the Kulfan parameters and the placement in the last axis of one array."""
    if is_casadi(coordinates):
        raise TypeError(
            "CasADi cannot search symbolic coordinates for the leading edge: use "
            "get_aero_from_kulfan_parameters()."
        )
    # torch.compile cannot trace all of NumPy's functions, so let the coordinates join its tensors.
    coordinates, *_ = join(coordinates, *(conditions if torch_is_compiling() else ()))
    if coordinates.ndim < 2 or min(coordinates.shape[-2:]) != 2 or max(coordinates.shape[-2:]) < 3:
        raise ValueError(
            f"The coordinates of an airfoil must have the shape (n_points, 2), with at least three "
            f"points, not {tuple(coordinates.shape)}."
        )
    xp = library(coordinates)
    if coordinates.shape[-1] != 2:
        coordinates = xp.swapaxes(coordinates, -1, -2)
    x, y = coordinates[..., 0], coordinates[..., 1]
    n_points = x.shape[-1]

    # Points that start at the lower trailing edge enclose a negative area: turn them around.
    area = xp.sum(x * xp.roll(y, -1, -1) - xp.roll(x, -1, -1) * y, -1)[..., None]
    x, y = (xp.where(area < 0, xp.flip(values, (-1,)), values) for values in (x, y))

    # The leading edge is farthest from the trailing edge, and mostly lies between two points. Follow
    # the surface through the farthest point and its neighbors along parabolas.
    x_TE, y_TE = (x[..., :1] + x[..., -1:]) / 2, (y[..., :1] + y[..., -1:]) / 2
    points = xp.stack([x, y, (x - x_TE) ** 2 + (y - y_TE) ** 2])
    index = as_like(np.arange(n_points), x)
    nose = xp.argmax(points[2, ..., 1:-1], -1)[..., None] + 1
    previous, farthest, following = (
        xp.sum(xp.where(index == nose + i, points, 0.0), -1)[..., None] for i in (-1, 0, 1)
    )
    steps = farthest - previous, following - farthest
    # The tiny numbers only matter for repeated points, which have a distance of zero.
    a, b = (xp.sqrt(step[0] ** 2 + step[1] ** 2 + 1e-30) for step in steps)
    before, after = steps[0] / a, steps[1] / b
    bend = before - after
    distance = (before[2] * b + after[2] * a) / (2 * (bend[2] + 1e-30))
    x_LE, y_LE, _ = farthest + distance * (before * b + after * a - distance * bend) / (a + b)
    is_upper = index <= xp.where(distance < 0, nose - 1, nose)

    chord = xp.sqrt((x_TE - x_LE) ** 2 + (y_TE - y_LE) ** 2)
    # Real trailing edges are up to 0.24 chords thick. Only NumPy can always look at its values.
    if xp is np and np.any(np.hypot(x[..., :1] - x_TE, y[..., :1] - y_TE) > chord / 2):
        raise ValueError(
            "The points must go around the airfoil, from trailing edge to trailing edge, but the "
            "first and the last one are far apart."
        )
    cos, sin = (x_TE - x_LE) / chord, (y_TE - y_LE) / chord
    x, y = (
        ((x - x_LE) * cos + (y - y_LE) * sin) / chord,
        ((y - y_LE) * cos - (x - x_LE) * sin) / chord,
    )

    basis = as_like(_BASIS, x)
    with full_precision(x):
        A = _shape_functions(xp.clip(x, 0, None), is_upper) @ basis
        normal_matrix, projection = A.mT @ A, A.mT @ y[..., None]
        inverse = xp.linalg.inv(normal_matrix + n_points * as_like(_RIDGE, x))
        solution = inverse @ projection
        # Without this step, the ridge would change the results of ordinary airfoils a little.
        solution = solution + inverse @ (projection - normal_matrix @ solution)
        weights = (basis @ solution)[..., 0]
        # The best fit with a closed trailing edge, if its thickness would be negative.
        thickening = inverse @ basis[-1] @ basis.T
        weights = weights - thickening * xp.clip(weights[..., -1:], None, 0) / thickening[..., -1:]

    placement = Placement(x_LE, y_LE, chord, -xp.arctan2(sin, cos) * (180 / math.pi))
    return xp.concatenate([weights, *placement], axis=-1)
