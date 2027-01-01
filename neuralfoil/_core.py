"""Model encoding, evaluation, fusion, and decoding, in the array library of the inputs.

Physical fields and latent layouts come from :mod:`neuralfoil._spec`, and the array operations
from the library that :func:`neuralfoil._arrays.library` finds.
"""

import math
from collections.abc import Iterable, Iterator
from typing import TypeVar

import numpy as np

from neuralfoil import _arrays, _spec
from neuralfoil._arrays import Array, library


def sind(degrees: Array) -> Array:
    return library(degrees).sin(degrees * (math.pi / 180))


def cosd(degrees: Array) -> Array:
    return library(degrees).cos(degrees * (math.pi / 180))


def layer_sizes(n_residual_blocks: int, width: int) -> tuple[int, ...]:
    """Sizes of every neuron layer, from model inputs through outputs."""
    return (_spec.N_INPUTS, *([width] * (2 * n_residual_blocks + 1)), _spec.N_OUTPUTS)


_LayerT = TypeVar("_LayerT")


def residual_blocks(layers: Iterable[_LayerT]) -> Iterator[tuple[_LayerT, _LayerT]]:
    """Pair the width-to-width layers between the input and output projections."""
    hidden_layers = list(layers)[1:-1]
    if len(hidden_layers) % 2:
        raise ValueError("A residual network needs pairs of width-to-width layers.")
    return zip(hidden_layers[::2], hidden_layers[1::2], strict=True)


def sigmoid(x: Array) -> Array:
    """Evaluate the logistic function in its overflow-free form."""
    return 0.5 * (1 + library(x).tanh(x / 2))


def squareplus(x: Array) -> Array:
    """Evaluate Squareplus with ``b=1``, stably on the negative branch."""
    xp = library(x)
    root = xp.sqrt(1 + x**2)
    return xp.where(x >= 0, 0.5 * (x + root), 0.5 / (root + xp.abs(x)))


def _at_least_zero(x: Array) -> Array:
    return library(x).where(x < 0, 0.0, x)  # Unlike `clip`, keeps the full slope at 0 everywhere


# How far `limit()` blends at a limit, in the units of the network's inputs and outputs
LIMIT_WIDTH = 0.01


def _at_least(x: Array, lower: float, inside: bool) -> Array:
    """
    Return x above `lower` and `lower` far below it, joined continuously differentiably by a cubic
    over `LIMIT_WIDTH`, with u = x - lower:

    - outside the limit, `lower + u * (u + width)**2 / width**2` for -width < u < 0, which keeps
      every valid x exactly, and every x beyond -width exactly at the limit (it dips below the
      limit by at most 4/27 of the width between). This is for inputs, whose valid values must not
      change, nor those far beyond, which AeroSandbox compares with its own copy of the network.
    - inside the limit, `lower + u**2 * (2 / width - u / width**2)` for 0 < u < width, which stays
      within the limit. This is for the transition outputs, which must stay within [0, 1].
    """
    xp, width = library(x), LIMIT_WIDTH
    u = x - lower
    if inside:
        v = xp.clip(u, 0.0, width)  # Finite slopes, also where unused
        return xp.where(u >= width, x, lower + v**2 * (2 / width - v / width**2))
    v = xp.clip(u, -width, 0.0)
    return xp.where(u >= 0, x, lower + v * (v + width) ** 2 / width**2)


def limit(
    x: Array, lower: float | None = None, upper: float | None = None, *, inside: bool = False
) -> Array:
    """Limit x from below and from above, continuously differentiably: see `_at_least()`."""
    if _arrays.is_torch(x):  # The forward mode's derivatives can be in double precision
        x = x.to(x.dtype, copy=True)  # See `_arrays.stack_features()`
    if lower is not None:
        x = _at_least(x, lower, inside)
    if upper is not None:
        x = -_at_least(-x, -upper, inside)
    return x


def limit_off_blends(
    x: np.ndarray, lower: float, upper: float, inside: bool = False
) -> np.ndarray | None:
    """
    Return `limit()` of NumPy's x if no entry is in a blend, as usual, else None. Then it is a clip,
    which takes less time, and its slopes are 1 where it returns x, and 0 elsewhere.
    """
    # In a blend, `_at_least()` has u in [-w, 0), or [0, w) inside. Here, upper - x stands for
    # upper - limit(x): they differ only for x below lower, and give the same answer there for limits
    # at least LIMIT_WIDTH apart, as all of NeuralFoil's are
    u, u_upper = x - lower, upper - x
    start, stop = (0.0, LIMIT_WIDTH) if inside else (-LIMIT_WIDTH, 0.0)
    if np.all(((u < start) | (u >= stop)) & ((u_upper < start) | (u_upper >= stop))):
        return x.clip(lower, upper)
    return None


def limit_transitions(x: Array) -> Array:
    """Limit the transition outputs to [0, 1]."""
    return limit(x, 0.0, 1.0, inside=True)


# Where n_crit is 0, in the units of the network's inputs, and the limits of forced transitions
N_CRIT_LIMIT = -_spec.N_CRIT_CENTER / _spec.N_CRIT_SCALE
XTR_LIMITS = 0.0, 1.0


def encode_inputs(
    kulfan_parameters: dict[str, Array],
    alpha: Array | float,
    Re: Array | float,
    mach: Array | float,
    n_crit: Array | float,
    xtr_upper: Array | float,
    xtr_lower: Array | float,
    *,
    within_limits: bool = False,
) -> list[Array | float]:
    """
    Transform physical inputs into the schema-ordered input latent columns.

    Values beyond a physical limit count as the limit. For example, a forced transition behind the
    trailing edge is none. The networks have never seen such values, and can give absurd results.
    Within `LIMIT_WIDTH` beyond the limit, in the units of the network's inputs, a smooth blend
    keeps the slopes continuous. A caller that knows that all values are `within_limits`, where the
    limits return them unchanged, can leave these out to save time.

    Columns are returned unstacked (each is a scalar or vector of case values),
    since vectorization/broadcasting policy is the caller's concern.
    """

    def limited(x: Array, lower: float, upper: float | None = None) -> Array:
        return x if within_limits else limit(x, lower, upper)

    return _spec.pack_columns(
        _spec.SCHEMA.inputs,
        {
            ("kulfan_parameters", "upper_weights"): tuple(
                kulfan_parameters["upper_weights"][i] for i in range(_spec.N_WEIGHTS_PER_SIDE)
            ),
            ("kulfan_parameters", "lower_weights"): tuple(
                kulfan_parameters["lower_weights"][i] for i in range(_spec.N_WEIGHTS_PER_SIDE)
            ),
            ("kulfan_parameters", "leading_edge_weight"): (
                kulfan_parameters["leading_edge_weight"],
            ),
            ("kulfan_parameters", "TE_thickness"): (
                limited(kulfan_parameters["TE_thickness"] * _spec.TE_THICKNESS_SCALE, lower=0.0),
            ),
            ("alpha",): (sind(2 * alpha), cosd(alpha), 1 - cosd(alpha) ** 2),
            ("Re",): ((library(Re).log(Re) - _spec.LN_RE_CENTER) / _spec.LN_RE_SCALE,),
            ("mach",): (mach,),
            ("n_crit",): (
                limited((n_crit - _spec.N_CRIT_CENTER) / _spec.N_CRIT_SCALE, lower=N_CRIT_LIMIT),
            ),
            ("xtr_upper",): (limited(xtr_upper, *XTR_LIMITS),),
            ("xtr_lower",): (limited(xtr_lower, *XTR_LIMITS),),
        },
    )


def encode_outputs(outputs, Re: Array | float) -> list[Array]:
    """Transform canonical physical outputs into schema-ordered latent columns."""
    xp = library(outputs["CD"])
    latent: dict[_spec.KeyPath, tuple[Array, ...]] = {
        # For XFoil training data, this is the binary convergence label. A NaN
        # marks synthetic data with no convergence label and is masked by the
        # training loss.
        ("analysis_confidence",): (outputs["analysis_confidence"],),
        ("CL",): (outputs["CL"] * _spec.CL_SCALE,),
        ("CD",): (xp.log(outputs["CD"]) / _spec.LN_CD_SCALE + _spec.LN_CD_SHIFT,),
        ("CM",): (outputs["CM"] * _spec.CM_SCALE,),
        ("transition", "upper"): (outputs["transition"]["upper"],),
        ("transition", "lower"): (outputs["transition"]["lower"],),
    }
    Re_column = _arrays.add_feature_axis(Re)
    for side in ("upper", "lower"):
        boundary_layer = outputs["boundary_layer"][side]
        ue_over_vinf = boundary_layer["ue_over_vinf"]
        # Each boundary-layer profile is one (*batch, N_BL_POINTS) array here,
        # unstacked below into the per-station latent columns.
        profiles = {
            # Momentum thickness is carried as a momentum-thickness Reynolds number.
            "theta": xp.log10(
                xp.abs(ue_over_vinf) * boundary_layer["theta"] * Re_column + _spec.RET_OFFSET
            ),
            "H": xp.log(boundary_layer["H"] / _spec.H_REF),
            "ue_over_vinf": ue_over_vinf,
        }
        for quantity, profile in profiles.items():
            latent[("boundary_layer", side, quantity)] = tuple(
                _arrays.feature_item(profile, i) for i in range(_spec.N_BL_POINTS)
            )

    return _spec.pack_columns(_spec.SCHEMA.outputs, latent)


def hidden_layers(x: Array, layer_weights_and_biases: list[tuple[Array, Array]]) -> Array:
    """Evaluate the residual MLP, up to its output layer, over the last axis of ``x``."""
    input_weight, input_bias = layer_weights_and_biases[0]
    x = squareplus(_arrays.linear(x, input_weight, input_bias))
    for block_index, ((first_weight, first_bias), (second_weight, second_bias)) in enumerate(
        residual_blocks(layer_weights_and_biases)
    ):
        # The first block reuses the activation applied to the input projection.
        branch_input = x if block_index == 0 else squareplus(x)
        branch = _arrays.linear(branch_input, first_weight, first_bias)
        branch = _arrays.linear(squareplus(branch), second_weight, second_bias)
        x = x + branch
    return x


def squared_mahalanobis_distance(x: Array, input_distribution: dict[str, Array]) -> Array:
    """Compute squared Mahalanobis distance in the input latent space."""
    return _arrays.squared_mahalanobis_distance(
        x=x,
        mean=input_distribution["mean_inputs_scaled"],
        whitener=input_distribution["input_whitener_scaled"],
    )


def _with_confidence_correction(
    y: Array, x: Array, x_flipped: Array, input_distribution: dict[str, Array]
) -> Array:
    """Reduce confidence for inputs far from the training distribution."""
    if "confidence_mean_inputs_scaled" in input_distribution:
        correction = (
            _arrays.squared_mahalanobis_distance(
                x=x,
                mean=input_distribution["confidence_mean_inputs_scaled"],
                whitener=input_distribution["confidence_input_whitener_scaled"],
            )
            + input_distribution["confidence_distance_offset"]
        ) / (2 * _spec.N_INPUTS)
    else:
        correction = (
            squared_mahalanobis_distance(x, input_distribution)
            + squared_mahalanobis_distance(x_flipped, input_distribution)
        ) / (4 * _spec.N_INPUTS)
    confidence = _spec.OUTPUT_SLICES[("analysis_confidence",)]
    return _arrays.concatenate_features(
        [
            _arrays.feature_slice(y, 0, confidence.start),
            _arrays.feature_slice(y, confidence.start, confidence.stop)
            - _arrays.add_feature_axis(correction),
            _arrays.feature_slice(y, confidence.stop),
        ]
    )


def evaluate_fused(
    x: Array,
    layer_weights_and_biases: list[tuple[Array, Array]],
    input_distribution: dict[str, Array],
    output_flip: _spec.LatentFlip = _spec.OUTPUT_FLIP,
) -> Array:
    """Evaluate and average the original and alpha-flipped latent inputs."""
    x_flipped = _arrays.flip_features(x, _spec.INPUT_FLIP)

    hidden = hidden_layers(_arrays.stack_symmetry_branches(x, x_flipped), layer_weights_and_biases)
    y_fused = _arrays.fused_output(hidden, *layer_weights_and_biases[-1], output_flip)
    y_fused = _with_confidence_correction(y_fused, x, x_flipped, input_distribution)

    # Both transition fields are adjacent in the latent layout.
    transition_start = _spec.OUTPUT_SLICES[("transition", "upper")].start
    transition_stop = _spec.OUTPUT_SLICES[("transition", "lower")].stop
    return _arrays.concatenate_features(
        [
            _arrays.feature_slice(y_fused, 0, transition_start),
            limit_transitions(_arrays.feature_slice(y_fused, transition_start, transition_stop)),
            _arrays.feature_slice(y_fused, transition_stop),
        ]
    )


def mach_factor(mach: Array | float) -> Array | float:
    """The factor of the confidence beyond the Mach numbers of the training data."""
    excess_mach = _at_least_zero(mach - _spec.MAX_MACH) / _spec.MACH_STANDARD_DEVIATION
    return library(mach).exp(-(excess_mach**2))


# Where the sides are checked for crossings, as a fraction of the chord: the stations of the boundary
# layer, and 5 more toward the leading edge, x/c = 1/2048 to 1/128, since the first station is at
# 1/64 and an optimizer can move a crossing in front of it. Near the nose, the local thickness is
# about sqrt(x) times the difference of the first weights. On random samples (UIUC airfoils with
# their first two weights moved, not a proof), the 32 stations alone missed crossings at the nose
# of up to about 0.03 beyond the tolerance, and these miss none deeper than about 0.00005; more
# toward the nose would catch no more. Every UIUC airfoil is at least 0.00095 thick at these. Stations after the last
# one, 0.984, would catch nothing more: toward the trailing edge, crossings shrink as 1 - x.
CROSSING_X_POINTS = np.concatenate([2.0 ** np.arange(-11, -6), _spec.BL_X_POINTS])


def _thickness_matrix() -> np.ndarray:
    """The matrix from the network's inputs to the local thickness at `CROSSING_X_POINTS`, as a
    fraction of the chord. The leading-edge weight adds to both sides, so it cancels."""
    x, n = CROSSING_X_POINTS, _spec.N_WEIGHTS_PER_SIDE - 1
    matrix = np.zeros((_spec.N_INPUTS, len(x)))
    for i in range(n + 1):
        shape = np.sqrt(x) * (1 - x) * math.comb(n, i) * x**i * (1 - x) ** (n - i)
        matrix[_spec.INPUT_SLICES["kulfan_parameters", "upper_weights"].start + i] = shape
        matrix[_spec.INPUT_SLICES["kulfan_parameters", "lower_weights"].start + i] = -shape
    matrix[_spec.INPUT_SLICES["kulfan_parameters", "TE_thickness"].start] = (
        x / _spec.TE_THICKNESS_SCALE
    )
    return matrix


THICKNESS_MATRIX = _thickness_matrix()
# Fits of thin trailing edges can dip to -0.00076 (m9, the worst of the UIUC airfoils), so crossings
# by less than this, as a fraction of the chord, don't count.
CROSSING_TOLERANCE = 0.001
_CROSSING_TOLERANCES = np.full(len(CROSSING_X_POINTS), CROSSING_TOLERANCE)
# Crossings beyond that start smoothly over about this much, as a fraction of the chord: they count
# as u^2 exp(-ONSET / u), for a crossing u beyond the tolerance, so that every derivative is 0 at u = 0
CROSSING_ONSET = 0.001
# The crossing far beyond that, at one point, as a fraction of the chord, that would halve the
# confidence without the onset. With it, the confidence halves at a crossing of 0.0105 beyond the
# tolerance, 1.15% of the chord in all; a crossing of 0.5% at one point leaves 0.89 of it. At 0.002,
# optimizers that started from a crossing shape stalled against the factor (Feather's glider, 2026);
# the price of 0.01 is that shallow crossings barely lower the confidence.
CROSSING_SCALE = 0.01


def crossing_factor(x: Array) -> Array:
    """
    The factor of the confidence for the network's inputs `x`, which is below 1 where the sides of
    the airfoil cross: 1 / (1 + E / `CROSSING_SCALE`^2), with E the sum over `CROSSING_X_POINTS` of
    u^2 exp(-`CROSSING_ONSET` / u), for the crossings u beyond `CROSSING_TOLERANCE` there. It is
    exactly 1 for every other shape, and smooth (C-infinity) where crossings start to count. Its
    tail is heavy, so that the confidence of a deep crossing keeps a slope back toward shapes that
    don't cross: where E is well beyond `CROSSING_SCALE`^2, its logarithm falls by about
    2 / sqrt(E).
    """
    xp = library(x)
    u = -_arrays.linear(  # The crossings beyond the tolerance
        x, _arrays.constant(THICKNESS_MATRIX, x).T, _arrays.constant(_CROSSING_TOLERANCES, x)
    )
    is_crossing = u > CROSSING_ONSET / 600  # Below, the terms are under exp(-600), and 0 here
    u = xp.where(is_crossing, u, 1.0)  # A safe value where unused, so that gradients aren't NaN
    terms = xp.where(is_crossing, u**2 * xp.exp(-CROSSING_ONSET / u), 0.0)
    excess = xp.sum(terms, axis=1 if _arrays.is_casadi(x) else -1)
    return 1 / (1 + excess / CROSSING_SCALE**2)


def theta_denominator(ue_over_vinf: Array, theta_denominator_floor: float) -> Array:
    """The edge velocity in the momentum-thickness Reynolds number, kept away from zero."""
    xp = library(ue_over_vinf)
    if theta_denominator_floor:
        return xp.sqrt(ue_over_vinf**2 + theta_denominator_floor**2)
    return xp.abs(ue_over_vinf)


def decode_fields(
    y_fused: Array, include_boundary_layer: bool = True
) -> dict[_spec.KeyPath, Array]:
    """
    Decode each output from its own latent field. The confidence is still without its Mach factor,
    and the momentum thickness without its denominator, which `decode_outputs()` apply.
    """
    xp = library(y_fused)
    slices = _spec.OUTPUT_SLICES

    def scalar(key_path: _spec.KeyPath) -> Array:
        return _arrays.feature_item(y_fused, slices[key_path].start)

    def vector(key_path: _spec.KeyPath) -> Array:
        field_slice = slices[key_path]
        return _arrays.feature_slice(y_fused, field_slice.start, field_slice.stop)

    values: dict[_spec.KeyPath, Array] = {
        ("analysis_confidence",): sigmoid(scalar(("analysis_confidence",))),
        ("CL",): scalar(("CL",)) / _spec.CL_SCALE,
        ("CD",): xp.exp((scalar(("CD",)) - _spec.LN_CD_SHIFT) * _spec.LN_CD_SCALE),
        ("CM",): scalar(("CM",)) / _spec.CM_SCALE,
        ("transition", "upper"): scalar(("transition", "upper")),
        ("transition", "lower"): scalar(("transition", "lower")),
    }
    if include_boundary_layer:
        for side in ("upper", "lower"):
            theta_path = ("boundary_layer", side, "theta")
            H_path = ("boundary_layer", side, "H")
            ue_path = ("boundary_layer", side, "ue_over_vinf")
            values[theta_path] = (10 ** vector(theta_path)) - _spec.RET_OFFSET
            values[H_path] = _spec.H_REF * xp.exp(vector(H_path))
            values[ue_path] = vector(ue_path)
    return values


def decode_outputs(
    y_fused: Array,
    Re: Array | float,
    mach: Array | float = 0.0,
    include_boundary_layer: bool = True,
    theta_denominator_floor: float = 0.0,
    x: Array | None = None,
) -> dict[str, Array]:
    """
    Transform a fused latent output array into the canonical physical output tree.

    ``Re`` is needed to reconstruct boundary-layer momentum thickness, and ``mach`` to lower the
    confidence beyond the Mach numbers of the training data, which the networks do not do reliably.
    The network's inputs ``x`` lower it for airfoils whose sides cross.
    """
    values = decode_fields(y_fused, include_boundary_layer)
    values["analysis_confidence",] = values["analysis_confidence",] * mach_factor(mach)
    if x is not None:
        values["analysis_confidence",] = values["analysis_confidence",] * crossing_factor(x)
    if include_boundary_layer:
        Re_column = _arrays.add_feature_axis(Re)
        for side in ("upper", "lower"):
            theta_path = ("boundary_layer", side, "theta")
            ue_over_vinf = values["boundary_layer", side, "ue_over_vinf"]
            values[theta_path] = values[theta_path] / (
                theta_denominator(ue_over_vinf, theta_denominator_floor) * Re_column
            )
    return _spec.tree_from_key_paths(values)
