"""Fit Kulfan parameters to the coordinates of an airfoil, in the array library of the coordinates."""

import math
from typing import Any, NamedTuple

import numpy as np

from neuralfoil._arrays import Array, as_like, full_precision, is_casadi, join, library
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


def fit_kulfan_parameters(coordinates: Any) -> tuple[dict[str, Array], Placement]:
    """
    Fit Kulfan parameters to points around an airfoil that start at either trailing edge.

    The coordinates have the shape (..., n_points, 2), and the results one more value for each
    airfoil in the last axes.
    """
    if is_casadi(coordinates):
        raise TypeError(
            "CasADi cannot search symbolic coordinates for the leading edge: use "
            "get_aero_from_kulfan_parameters()."
        )
    coordinates = join(coordinates)[0]
    if coordinates.ndim < 2 or 2 not in coordinates.shape[-2:]:
        raise ValueError(
            f"The coordinates of an airfoil must have the shape (n_points, 2), not "
            f"{tuple(coordinates.shape)}."
        )
    xp = library(coordinates)
    if coordinates.shape[-1] != 2:
        coordinates = xp.swapaxes(coordinates, -1, -2)
    x, y = coordinates[..., 0], coordinates[..., 1]
    n_points = x.shape[-1]

    # Points that start at the lower trailing edge enclose a negative area: turn them around.
    area = xp.sum(x * xp.roll(y, -1, -1) - xp.roll(x, -1, -1) * y, -1)[..., None]
    x, y = (xp.where(area < 0, xp.flip(values, (-1,)), values) for values in (x, y))

    # The leading edge is the point farthest from the trailing edge. Move the chord to (0, 1).
    x_TE, y_TE = (x[..., :1] + x[..., -1:]) / 2, (y[..., :1] + y[..., -1:]) / 2
    index = as_like(np.arange(n_points), x)
    nose = xp.argmax((x - x_TE) ** 2 + (y - y_TE) ** 2, -1)[..., None]
    x_LE, y_LE = (xp.sum(xp.where(index == nose, v, 0.0), -1)[..., None] for v in (x, y))
    chord = xp.sqrt((x_TE - x_LE) ** 2 + (y_TE - y_LE) ** 2)
    cos, sin = (x_TE - x_LE) / chord, (y_TE - y_LE) / chord
    x, y = (
        ((x - x_LE) * cos + (y - y_LE) * sin) / chord,
        ((y - y_LE) * cos - (x - x_LE) * sin) / chord,
    )

    basis = as_like(_BASIS, x)
    with full_precision(x):
        A = _shape_functions(xp.clip(x, 0, None), index <= nose) @ basis
        normal_matrix, projection = A.mT @ A, A.mT @ y[..., None]
        inverse = xp.linalg.inv(normal_matrix + n_points * as_like(_RIDGE, x))
        solution = inverse @ projection
        # Without this step, the ridge would change the results of ordinary airfoils a little.
        solution = solution + inverse @ (projection - normal_matrix @ solution)
        weights = (basis @ solution)[..., 0]
        # The best fit with a closed trailing edge, if its thickness would be negative.
        thickening = inverse @ basis[-1] @ basis.T
        weights = weights - thickening * xp.clip(weights[..., -1:], None, 0) / thickening[..., -1:]

    n = N_WEIGHTS_PER_SIDE
    placement = (x_LE, y_LE, chord, -xp.arctan2(sin, cos) * (180 / math.pi))
    return {
        "upper_weights": [weights[..., i] for i in range(n)],
        "lower_weights": [weights[..., i] for i in range(n, 2 * n)],
        "leading_edge_weight": weights[..., -2],
        "TE_thickness": weights[..., -1],
    }, Placement(*(value[..., 0] for value in placement))
