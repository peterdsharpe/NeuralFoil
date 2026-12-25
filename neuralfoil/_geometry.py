"""Fit Kulfan parameters to the coordinates of an airfoil, in the array library of the coordinates."""

import math
from typing import Any, NamedTuple

import numpy as np

from neuralfoil._arrays import Array, as_like, full_precision, is_casadi, library, to_array
from neuralfoil._spec import N_WEIGHTS_PER_SIDE


class Placement(NamedTuple):
    """Where the unit-chord airfoil lies in the coordinates that it was fitted to."""

    x_leading_edge: Array
    y_leading_edge: Array
    chord: Array
    incidence: Array  # Of the chord line against the x-axis, positive nose up [degrees]


def fit_kulfan_parameters(coordinates: Any) -> tuple[dict[str, Array], Placement]:
    """Fit Kulfan parameters to points around an airfoil that start at either trailing edge."""
    if is_casadi(coordinates):
        raise TypeError(
            "CasADi cannot search symbolic coordinates for the leading edge: use "
            "get_aero_from_kulfan_parameters()."
        )
    coordinates = to_array(coordinates)
    if coordinates.ndim != 2 or 2 not in coordinates.shape:
        raise ValueError(
            f"The coordinates of an airfoil must have the shape (n_points, 2), not "
            f"{tuple(coordinates.shape)}. Use a loop or `vmap` for several airfoils."
        )
    x, y = (coordinates if coordinates.shape[1] == 2 else coordinates.T).T
    xp = library(x)

    # Points that start at the lower trailing edge enclose a negative area: turn them around.
    is_reversed = xp.sum(x * xp.roll(y, -1) - xp.roll(x, -1) * y) < 0
    x, y = (xp.where(is_reversed, xp.flip(values, (0,)), values) for values in (x, y))

    # The leading edge is the point farthest from the trailing edge. Move the chord to (0, 1).
    x_TE, y_TE = (x[0] + x[-1]) / 2, (y[0] + y[-1]) / 2
    nose = xp.argmax((x - x_TE) ** 2 + (y - y_TE) ** 2)[None]  # Not a scalar: for torch.func.vmap
    x_LE, y_LE = x[nose][0], y[nose][0]
    chord = xp.sqrt((x_TE - x_LE) ** 2 + (y_TE - y_LE) ** 2)
    cos, sin = (x_TE - x_LE) / chord, (y_TE - y_LE) / chord
    x, y = (
        ((x - x_LE) * cos + (y - y_LE) * sin) / chord,
        ((y - y_LE) * cos - (x - x_LE) * sin) / chord,
    )

    # Each point gives an equation that is linear in the Kulfan parameters.
    is_upper = as_like(np.arange(len(x)), x) <= xp.argmin(x)
    x = xp.clip(x, 0, None)
    # The slope of sqrt(x) is infinite at x = 0, which would make all derivatives NaN.
    sqrt_x = xp.where(x > 0, xp.sqrt(xp.where(x > 0, x, 1.0)), 0.0)
    n = N_WEIGHTS_PER_SIDE - 1
    shapes = [sqrt_x * (1 - x) * math.comb(n, i) * x**i * (1 - x) ** (n - i) for i in range(n + 1)]
    A = xp.stack(
        [
            *(xp.where(is_upper, shape, 0.0) for shape in shapes),
            *(xp.where(is_upper, 0.0, shape) for shape in shapes),
            x * xp.clip(1 - x, 0, None) ** (n + 1.5),
            xp.where(is_upper, x / 2, -x / 2),
        ],
        axis=1,
    )
    with full_precision(x):
        # Leave out directions that the points hardly determine: their weights would be huge.
        inverse = xp.linalg.pinv(A, rtol=1e-4)
        weights = inverse @ y
        # The best fit with a closed trailing edge, if its thickness would be negative.
        last = inverse[-1]
        weights = weights - inverse @ last * (xp.clip(weights[-1], None, 0) / (last @ last))

    return {
        "upper_weights": weights[: n + 1],
        "lower_weights": weights[n + 1 : -2],
        "leading_edge_weight": weights[-2],
        "TE_thickness": weights[-1],
    }, Placement(x_LE, y_LE, chord, -xp.arctan2(sin, cos) * (180 / math.pi))
