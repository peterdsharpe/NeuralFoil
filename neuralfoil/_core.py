"""Array-library-independent model encoding, evaluation, fusion, and decoding.

Physical fields and latent layouts come from :mod:`neuralfoil._spec`; callers
supply the small set of array operations used here.
"""

from collections.abc import Iterable, Iterator
from typing import Any, TypeAlias, TypeVar

from neuralfoil import _backend_numpy as _numpy_backend
from neuralfoil import _spec

# NumPy, CasADi, and PyTorch arrays have no useful common static base type.
Array: TypeAlias = Any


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


def sigmoid(x: Array, backend=_numpy_backend) -> Array:
    """Evaluate the logistic function in its overflow-free form."""
    return 0.5 * (1 + backend.tanh(x / 2))


def encode_inputs(
    kulfan_parameters: dict[str, Array],
    alpha: Array | float,
    Re: Array | float,
    mach: Array | float,
    n_crit: Array | float,
    xtr_upper: Array | float,
    xtr_lower: Array | float,
    backend=_numpy_backend,
) -> list[Array | float]:
    """
    Transform physical inputs into the schema-ordered input latent columns.

    Columns are returned unstacked (each is a scalar or vector of case values),
    since vectorization/broadcasting policy is the caller's concern.
    """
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
                kulfan_parameters["TE_thickness"] * _spec.TE_THICKNESS_SCALE,
            ),
            ("alpha",): (
                backend.sind(2 * alpha),
                backend.cosd(alpha),
                1 - backend.cosd(alpha) ** 2,
            ),
            ("Re",): ((backend.log(Re) - _spec.LN_RE_CENTER) / _spec.LN_RE_SCALE,),
            ("mach",): (mach,),
            ("n_crit",): ((n_crit - _spec.N_CRIT_CENTER) / _spec.N_CRIT_SCALE,),
            ("xtr_upper",): (xtr_upper,),
            ("xtr_lower",): (xtr_lower,),
        },
    )


def encode_outputs(outputs, Re: Array | float, backend=_numpy_backend) -> list[Array]:
    """Transform canonical physical outputs into schema-ordered latent columns."""
    latent: dict[_spec.KeyPath, tuple[Array, ...]] = {
        # For XFoil training data, this is the binary convergence label. A NaN
        # marks synthetic data with no convergence label and is masked by the
        # training loss.
        ("analysis_confidence",): (outputs["analysis_confidence"],),
        ("CL",): (outputs["CL"] * _spec.CL_SCALE,),
        ("CD",): (backend.log(outputs["CD"]) / _spec.LN_CD_SCALE + _spec.LN_CD_SHIFT,),
        ("CM",): (outputs["CM"] * _spec.CM_SCALE,),
        ("transition", "upper"): (outputs["transition"]["upper"],),
        ("transition", "lower"): (outputs["transition"]["lower"],),
    }
    Re_column = backend.add_feature_axis(Re)
    for side in ("upper", "lower"):
        boundary_layer = outputs["boundary_layer"][side]
        ue_over_vinf = boundary_layer["ue_over_vinf"]
        # Each boundary-layer profile is one (*batch, N_BL_POINTS) array here,
        # unstacked below into the per-station latent columns.
        profiles = {
            # Momentum thickness is carried as a momentum-thickness Reynolds number.
            "theta": backend.log10(
                backend.abs(ue_over_vinf) * boundary_layer["theta"] * Re_column + _spec.RET_OFFSET
            ),
            "H": backend.log(boundary_layer["H"] / _spec.H_REF),
            "ue_over_vinf": ue_over_vinf,
        }
        for quantity, profile in profiles.items():
            latent[("boundary_layer", side, quantity)] = tuple(
                backend.feature_item(profile, i) for i in range(_spec.N_BL_POINTS)
            )

    return _spec.pack_columns(_spec.SCHEMA.outputs, latent)


def net_forward(
    x: Array, layer_weights_and_biases: list[tuple[Array, Array]], backend=_numpy_backend
) -> Array:
    """Evaluate the residual MLP over the last axis of ``x``."""
    input_weight, input_bias = layer_weights_and_biases[0]
    x = backend.squareplus(backend.linear(x, input_weight, input_bias))
    for block_index, ((first_weight, first_bias), (second_weight, second_bias)) in enumerate(
        residual_blocks(layer_weights_and_biases)
    ):
        # The first block reuses the activation applied to the input projection.
        branch_input = x if block_index == 0 else backend.squareplus(x)
        branch = backend.linear(branch_input, first_weight, first_bias)
        branch = backend.linear(backend.squareplus(branch), second_weight, second_bias)
        x = x + branch
    output_weight, output_bias = layer_weights_and_biases[-1]
    return backend.linear(x, output_weight, output_bias)


def squared_mahalanobis_distance(
    x: Array, input_distribution: dict[str, Array], backend=_numpy_backend
) -> Array:
    """Compute squared Mahalanobis distance in the input latent space."""
    return backend.squared_mahalanobis_distance(
        x=x,
        mean=input_distribution["mean_inputs_scaled"],
        whitener=input_distribution["input_whitener_scaled"],
    )


def _with_confidence_correction(
    y: Array, x: Array, x_flipped: Array, input_distribution: dict[str, Array], backend
) -> Array:
    """Reduce confidence for inputs far from the training distribution."""
    if "confidence_mean_inputs_scaled" in input_distribution:
        correction = (
            backend.squared_mahalanobis_distance(
                x=x,
                mean=input_distribution["confidence_mean_inputs_scaled"],
                whitener=input_distribution["confidence_input_whitener_scaled"],
            )
            + input_distribution["confidence_distance_offset"]
        ) / (2 * _spec.N_INPUTS)
    else:
        correction = (
            squared_mahalanobis_distance(x, input_distribution, backend)
            + squared_mahalanobis_distance(x_flipped, input_distribution, backend)
        ) / (4 * _spec.N_INPUTS)
    confidence = _spec.OUTPUT_SLICES[("analysis_confidence",)]
    return backend.concatenate_features(
        [
            backend.feature_slice(y, 0, confidence.start),
            backend.feature_slice(y, confidence.start, confidence.stop)
            - backend.add_feature_axis(correction),
            backend.feature_slice(y, confidence.stop),
        ]
    )


def evaluate_fused(
    x: Array,
    layer_weights_and_biases: list[tuple[Array, Array]],
    input_distribution: dict[str, Array],
    backend=_numpy_backend,
    output_flip: _spec.LatentFlip = _spec.OUTPUT_FLIP,
) -> Array:
    """Evaluate and average the original and alpha-flipped latent inputs."""
    x_flipped = backend.flip_features(x, _spec.INPUT_FLIP)

    y_branches = net_forward(
        backend.stack_symmetry_branches(x, x_flipped),
        layer_weights_and_biases,
        backend,
    )
    y, y_flipped = backend.unstack_symmetry_branches(y_branches)
    y_unflipped = backend.flip_features(y_flipped, output_flip)

    y_fused = (y + y_unflipped) / 2
    y_fused = _with_confidence_correction(y_fused, x, x_flipped, input_distribution, backend)

    # Both transition fields are adjacent in the latent layout.
    transition_start = _spec.OUTPUT_SLICES[("transition", "upper")].start
    transition_stop = _spec.OUTPUT_SLICES[("transition", "lower")].stop
    return backend.concatenate_features(
        [
            backend.feature_slice(y_fused, 0, transition_start),
            backend.clip(backend.feature_slice(y_fused, transition_start, transition_stop), 0, 1),
            backend.feature_slice(y_fused, transition_stop),
        ]
    )


def decode_outputs(
    y_fused: Array,
    Re: Array | float,
    backend=_numpy_backend,
    include_boundary_layer: bool = True,
    theta_denominator_floor: float = 0.0,
) -> dict[str, Array]:
    """
    Transform a fused latent output array into the canonical physical output tree.

    ``Re`` is needed to reconstruct boundary-layer momentum thickness.
    """
    slices = _spec.OUTPUT_SLICES

    def scalar(key_path: _spec.KeyPath) -> Array:
        return backend.feature_item(y_fused, slices[key_path].start)

    def vector(key_path: _spec.KeyPath) -> Array:
        field_slice = slices[key_path]
        return backend.feature_slice(y_fused, field_slice.start, field_slice.stop)

    values: dict[_spec.KeyPath, Array] = {
        ("analysis_confidence",): sigmoid(scalar(("analysis_confidence",)), backend),
        ("CL",): scalar(("CL",)) / _spec.CL_SCALE,
        ("CD",): backend.exp((scalar(("CD",)) - _spec.LN_CD_SHIFT) * _spec.LN_CD_SCALE),
        ("CM",): scalar(("CM",)) / _spec.CM_SCALE,
        ("transition", "upper"): scalar(("transition", "upper")),
        ("transition", "lower"): scalar(("transition", "lower")),
    }
    if not include_boundary_layer:
        return _spec.tree_from_key_paths(values)

    Re_column = backend.add_feature_axis(Re)
    for side in ("upper", "lower"):
        theta_path = ("boundary_layer", side, "theta")
        H_path = ("boundary_layer", side, "H")
        ue_path = ("boundary_layer", side, "ue_over_vinf")
        ue_over_vinf = vector(ue_path)
        if theta_denominator_floor:
            theta_denominator = backend.sqrt(ue_over_vinf**2 + theta_denominator_floor**2)
        else:
            theta_denominator = backend.abs(ue_over_vinf)
        values[theta_path] = ((10 ** vector(theta_path)) - _spec.RET_OFFSET) / (
            theta_denominator * Re_column
        )
        values[H_path] = _spec.H_REF * backend.exp(vector(H_path))
        values[ue_path] = ue_over_vinf

    return _spec.tree_from_key_paths(values)
