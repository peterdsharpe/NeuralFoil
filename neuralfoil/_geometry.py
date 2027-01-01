"""Fit Kulfan parameters to the coordinates of an airfoil, in the array library of the coordinates."""

import math
from collections.abc import Sequence
from types import NoneType
from typing import Any, NamedTuple

import numpy as np

from neuralfoil._arrays import (
    Array,
    as_like,
    cholesky,
    constant,
    full_precision,
    inverse,
    is_casadi,
    is_torch,
    join,
    library,
    numbers,
    torch_is_compiling,
)
from neuralfoil._spec import N_WEIGHTS_PER_SIDE

_IDENTITY = np.eye(2 * N_WEIGHTS_PER_SIDE + 2)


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
    shapes = [math.comb(n, i) * x**i * (1 - x) ** (n - i) for i in range(n + 1)]
    x, sqrt_x, is_upper = x[..., None], sqrt_x[..., None], is_upper[..., None]
    shapes = sqrt_x * (1 - x) * xp.stack(shapes, axis=-1)
    return xp.concatenate(
        [
            xp.where(is_upper, shapes, 0.0),
            xp.where(is_upper, 0.0, shapes),
            x * xp.clip(1 - x, 0, None) ** (n + 1.5),
            xp.where(is_upper, x / 2, -x / 2),
        ],
        axis=-1,
    )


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
    coordinates = numbers(coordinates)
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
    index = xp.arange(n_points, device=x.device) if is_torch(x) else as_like(np.arange(n_points), x)
    nose = xp.argmax(points[2, ..., 1:-1], -1)[..., None] + 1
    previous, farthest, following = (
        xp.sum(xp.where(index == nose + i, points, 0.0), -1)[..., None] for i in (-1, 0, 1)
    )
    steps = farthest - previous, following - farthest
    # The tiny numbers only matter for repeated points, which have a distance of zero.
    a, b = (xp.sqrt(step[0] ** 2 + step[1] ** 2 + 1e-12 * farthest[2]) for step in steps)
    before, after = steps[0] / a, steps[1] / b
    bend = before - after
    distance = (before[2] * b + after[2] * a) / (2 * (bend[2] + 1e-30))
    # A nose that turns by over 120 degrees in one point is a corner, and that point is its tip.
    cosine_of_turn = before[0] * after[0] + before[1] * after[1]
    distance = distance * xp.clip(2 + 2 * cosine_of_turn, 0, 1) ** 2
    # The parabolas are wrong if the nose is rounder on one side, and the farthest point can be the
    # leading edge itself. So fit with both, in a new first axis, to choose between them at the end.
    distance = xp.stack([0 * distance, distance])
    x_LE, y_LE = (
        farthest[i] + distance * (before[i] * b + after[i] * a - distance * bend[i]) / (a + b)
        for i in (0, 1)
    )
    is_upper = index <= xp.where(distance < 0, nose - 1, nose)

    chord = xp.sqrt((x_TE - x_LE) ** 2 + (y_TE - y_LE) ** 2)
    cos, sin = (x_TE - x_LE) / chord, (y_TE - y_LE) / chord
    x, y = (
        ((x - x_LE) * cos + (y - y_LE) * sin) / chord,
        ((y - y_LE) * cos - (x - x_LE) * sin) / chord,
    )
    # The middle between both ends is now at (1, 0). The ends of a blunt trailing edge lie above each
    # other. If one lies behind the other instead, by more than 2% of the chord, then a piece is
    # missing. Only NumPy can always look at its values.
    if xp is np and np.any(np.abs(x[..., 0] - 1) > np.maximum(0.01, 2 * np.abs(y[..., 0]))):
        raise ValueError(
            "The points must go around the airfoil, from trailing edge to trailing edge, but the "
            "first and the last one are far apart along the chord."
        )

    # Least squares. The shape functions are nearly dependent, and few points do not determine all
    # weights, so prefer small ones a little: this adds the rows of a small multiple of the identity.
    # Then make the columns orthonormal by two Cholesky factorizations, which a GPU can do for many
    # airfoils at once, unlike a QR or singular value decomposition.
    identity = constant(_IDENTITY, x)
    with full_precision(x):
        # NaN, or points far behind the trailing edge, must not raise an error for other airfoils.
        A = xp.nan_to_num(_shape_functions(xp.clip(x, 0, 1.1), is_upper)) / math.sqrt(n_points)
        ridge = xp.broadcast_to(1e-4 * identity, (*A.shape[:-2], *identity.shape))
        columns, transform = xp.concatenate([A, ridge], axis=-2), identity
        for _ in range(2):
            factor = cholesky(columns.mT @ columns + 1e-6 * identity)
            columns, transform = (M @ inverse(factor).mT for M in (columns, transform))
        A, y = columns[..., :n_points, :], y[..., None] / math.sqrt(n_points)
        projection = A.mT @ y
        projection = projection + A.mT @ (y - A @ projection)  # Undoes the effect of small weights
        errors = (y - A @ projection)[..., 0]
        weights = (transform @ projection)[..., 0]
        # The best fit with a closed trailing edge, if its thickness would be negative.
        thickening = (transform @ transform[..., -1:, :].mT)[..., 0]
        weights = weights - thickening * xp.clip(weights[..., -1:], None, 0) / thickening[..., -1:]

    # Go the part of the way from the farthest point (0) to the leading edge of the parabolas (1) that
    # leaves the smallest errors. Real airfoils also have errors for other reasons, so this part stays
    # near 1 (standard deviation 0.02) unless the errors clearly say otherwise. That takes more than 21
    # points: the farthest point always fits fewer, since both chord ends tell nothing about the rest.
    change = errors[1] - errors[0]
    slope = xp.sum(errors[1] * change, -1)[..., None]
    curvature = xp.sum(change**2, -1)[..., None] + 1e-20
    smallest = xp.sum(errors[1] ** 2, -1)[..., None] - slope**2 / curvature
    spare = max(n_points - 21, 0)
    cut = slope * spare / (curvature * spare + smallest / 0.02**2 + 1e-20)
    part = 1 - xp.clip(cut, 0, 1)
    fits = xp.concatenate([weights, x_LE, y_LE, chord, cos, sin], axis=-1)
    fit = fits[0] + part * (fits[1] - fits[0])
    incidence = -xp.arctan2(fit[..., -1:], fit[..., -2:-1]) * (180 / math.pi)
    return xp.concatenate([fit[..., :-2], incidence], axis=-1)
