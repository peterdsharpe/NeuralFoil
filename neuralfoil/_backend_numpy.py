"""NumPy/CasADi binding of the array protocol used by :mod:`neuralfoil._core`."""

import math
from functools import cache
from typing import Any, TypeAlias

import numpy as np

from neuralfoil import _spec

Array: TypeAlias = Any
Scalar: TypeAlias = Any


def _is_casadi_type(value: Any) -> bool:
    if isinstance(value, np.ndarray):
        return value.dtype == object and any(_is_casadi_type(item) for item in value.flat)
    if isinstance(value, dict):
        return any(_is_casadi_type(item) for item in value.values())
    if isinstance(value, (list, tuple, set)):
        return any(_is_casadi_type(item) for item in value)
    return type(value).__module__.startswith("casadi")


@cache
def _aerosandbox_numpy():
    """Import the CasADi-dispatch namespace only when symbolic inputs require it."""
    import aerosandbox.numpy as anp

    return anp


def _elementwise(name: str, numpy_function, x: Array) -> Array:
    if _is_casadi_type(x):
        return getattr(_aerosandbox_numpy(), name)(x)
    return numpy_function(x)


def abs(x: Array) -> Array:
    return _elementwise("abs", np.abs, x)


def clip(x: Array, lower: float, upper: float) -> Array:
    if _is_casadi_type(x):
        return _aerosandbox_numpy().clip(x, lower, upper)
    return np.clip(x, lower, upper)


def cosd(x: Array) -> Array:
    if _is_casadi_type(x):
        return _aerosandbox_numpy().cosd(x)
    return np.cos(np.deg2rad(x))


def exp(x: Array) -> Array:
    return _elementwise("exp", np.exp, x)


def log(x: Array) -> Array:
    return _elementwise("log", np.log, x)


def log10(x: Array) -> Array:
    return _elementwise("log10", np.log10, x)


def sqrt(x: Array) -> Array:
    return _elementwise("sqrt", np.sqrt, x)


def sind(x: Array) -> Array:
    if _is_casadi_type(x):
        return _aerosandbox_numpy().sind(x)
    return np.sin(np.deg2rad(x))


def tanh(x: Array) -> Array:
    return _elementwise("tanh", np.tanh, x)


def squareplus(x: Array) -> Array:
    """Evaluate Squareplus with ``b=1``, stably on the negative branch."""
    if _is_casadi_type(x):
        anp = _aerosandbox_numpy()
        root = anp.sqrt(1 + x**2)
        negative_denominator = root - anp.minimum(x, 0)
        return anp.where(x >= 0, 0.5 * (x + root), 0.5 / negative_denominator)
    root = np.sqrt(1 + np.square(x))
    negative_denominator = root - np.minimum(x, 0)
    return np.where(x >= 0, 0.5 * (x + root), 0.5 / negative_denominator)


_SHAPE_ERROR = "Each input must be a scalar or one-dimensional, with one value per case."


def asarray(x: Array) -> Array:
    """Copy a scalar or one value per case, lists included, to an array, or to a CasADi column."""
    if _is_casadi_type(x):
        import casadi

        if isinstance(x, (list, tuple, np.ndarray)):
            n_values = len(x)
            try:
                x = casadi.vertcat(*x)
            except NotImplementedError as error:  # Nested lists or arrays
                raise ValueError(_SHAPE_ERROR) from error
        else:
            n_values, x = x.numel(), x.T if x.shape[0] == 1 else x
        is_vector = x.shape == (n_values, 1)
        if isinstance(x, casadi.DM):  # Numbers, not symbols
            x = np.squeeze(x.full())
    else:
        x = np.array(x)
        is_vector = x.ndim <= 1
    if not is_vector:
        raise ValueError(_SHAPE_ERROR)
    return x


def rows(x: Array) -> tuple[Array, ...]:
    """Split the leading axis. Indexing a CasADi matrix with ``x[i]`` is linear, not by row."""
    if type(x).__module__.startswith("casadi"):
        x = x.T if x.shape[0] == 1 else x  # CasADi vectors can also be rows
        return tuple(asarray(x[i, :]) for i in range(x.shape[0]))
    return tuple(map(asarray, x))


def length(x: Array) -> int:
    if _is_casadi_type(x):
        return max(x.shape)
    try:
        return len(x)
    except TypeError:
        return 1


def stack(arrays: list[Array], axis: int) -> Array:
    if _is_casadi_type(arrays):
        return _aerosandbox_numpy().stack(arrays, axis=axis)
    return np.stack(arrays, axis=axis)


def reshape(x: Array, shape: tuple[int, ...] | int) -> Array:
    if _is_casadi_type(x):
        return _aerosandbox_numpy().reshape(x, shape)
    return np.reshape(x, shape)


def linear(x: Array, weight: Array, bias: Array) -> Array:
    """Applies a linear layer over the last axis, preserving all leading axes."""
    if _is_casadi_type((x, weight, bias)):
        anp = _aerosandbox_numpy()
        bias_rows = np.ones((x.shape[0], 1)) @ anp.reshape(bias, (1, -1))
        return x @ anp.transpose(weight) + bias_rows
    # This BLAS orientation is faster for C-contiguous weights and activations.
    leading_shape = x.shape[:-1]
    columns = np.reshape(x, (-1, x.shape[-1]))
    return np.reshape((weight @ columns.T).T + bias, (*leading_shape, weight.shape[0]))


def feature_slice(x: Array, start: int, stop: int | None = None) -> Array:
    if _is_casadi_type(x):
        return x[:, start:stop]
    return x[..., start:stop]


def feature_item(x: Array, index: int) -> Array:
    if _is_casadi_type(x):
        return x[:, index]
    return x[..., index]


def concatenate_features(arrays: list[Array]) -> Array:
    if _is_casadi_type(arrays):
        return _aerosandbox_numpy().concatenate(arrays, axis=1)
    return np.concatenate(arrays, axis=-1)


def add_feature_axis(x: Array) -> Array:
    if _is_casadi_type(x):
        return _aerosandbox_numpy().reshape(x, (-1, 1))
    return np.expand_dims(x, axis=-1)


def stack_symmetry_branches(x: Array, x_flipped: Array) -> Array:
    if _is_casadi_type((x, x_flipped)):
        return _aerosandbox_numpy().concatenate((x, x_flipped), axis=0)
    return np.stack((x, x_flipped), axis=-2)


def unstack_symmetry_branches(x: Array) -> tuple[Array, Array]:
    if _is_casadi_type(x):
        split = x.shape[0] // 2
        return x[:split, :], x[split:, :]
    return x[..., 0, :], x[..., 1, :]


def flip_features(x: Array, flip: _spec.LatentFlip) -> Array:
    """Applies an alpha-flip signed permutation over the last axis, exactly."""
    if _is_casadi_type(x):
        return x @ flip.matrix
    return x[..., flip.indices] * flip.signs


def fused_output(hidden: Array, weight: Array, bias: Array, flip: _spec.LatentFlip) -> Array:
    """Apply the output layer to both symmetry branches, and average them."""
    if _is_casadi_type(hidden):
        # One product for each output field, with the flip in its weights: CasADi then leaves out
        # the fields that nobody reads, and does not multiply by the flip matrix.
        branch, flipped_branch = unstack_symmetry_branches(hidden)
        flipped_weight = weight[flip.indices] * flip.signs[:, None]
        flipped_bias = bias[flip.indices] * flip.signs
        return concatenate_features(
            [
                (
                    linear(branch, weight[field], bias[field])
                    + linear(flipped_branch, flipped_weight[field], flipped_bias[field])
                )
                / 2
                for field in _spec.OUTPUT_SLICES.values()
                if field.stop <= len(bias)
            ]
        )
    y, y_flipped = unstack_symmetry_branches(linear(hidden, weight, bias))
    return (y + flip_features(y_flipped, flip)) / 2


def squared_mahalanobis_distance(x: Array, mean: Array, whitener: Array) -> Scalar | Array:
    """
    Squared Mahalanobis distance for NumPy arrays or CasADi symbolics.

    Uses the whitening transform W (with ``W.T @ W`` the inverse covariance):
    ``||W @ (x - mean)||**2``, which is nonnegative by construction.
    """
    if _is_casadi_type((x, mean, whitener)):
        anp = _aerosandbox_numpy()
        mean_rows = np.ones((x.shape[0], 1)) @ anp.reshape(mean, (1, -1))
        centered = x - mean_rows
        whitened = centered @ anp.transpose(whitener)
        return anp.sum(whitened**2, axis=1)

    whitened = (x - mean) @ whitener.T
    return np.sum(whitened**2, axis=-1)


def _squareplus_into(x: np.ndarray, out: np.ndarray, scratch: np.ndarray) -> None:
    # Inference uses float64; cancellation only clips the vanishing negative tail to zero.
    np.multiply(x, x, out=scratch)
    scratch += 1
    np.sqrt(scratch, out=scratch)
    np.add(x, scratch, out=out)
    out *= 0.5


def _unhalved_squareplus_into(x: np.ndarray, out: np.ndarray, scratch: np.ndarray) -> None:
    np.multiply(x, x, out=scratch)
    scratch += 1
    np.sqrt(scratch, out=scratch)
    np.add(x, scratch, out=out)


def _affine_into(x: np.ndarray, parameters: tuple[np.ndarray, np.ndarray], out: np.ndarray) -> None:
    weight, bias = parameters
    np.matmul(x, weight.T, out=out)
    out += bias


# Cases evaluated together: few enough for their activations to stay in cache, and
# for memory not to grow with the number of cases.
_BLOCK_SIZE = 2048


def evaluate_model(x: np.ndarray, model, *, scalar_output: bool) -> np.ndarray:
    """Evaluate a prepared release model with allocation-light NumPy kernels."""
    if x.ndim != 2:
        raise ValueError(f"Public inference expects a two-dimensional input array, got {x.shape}")
    blocks = np.array_split(x, max(1, math.ceil(len(x) / _BLOCK_SIZE)))
    return np.concatenate(
        [_evaluate_block(block, model, scalar_output=scalar_output) for block in blocks]
    )


def _evaluate_block(x: np.ndarray, model, *, scalar_output: bool) -> np.ndarray:
    layers = model.folded_layers
    width = layers[0][0].shape[0]
    n_cases = len(x)
    dtype = np.result_type(x, *(array for pair in layers for array in pair))
    paired_input_projection = np.empty((n_cases, 2 * width), dtype=dtype)
    branch = np.empty((2 * n_cases, width), dtype=dtype)
    scratch = np.empty_like(branch)

    _affine_into(x, model.paired_input, paired_input_projection)
    trunk = paired_input_projection.reshape(2 * n_cases, width)
    _squareplus_into(trunk, trunk, branch)
    for block_index, (first_pair, second_pair) in enumerate(
        zip(layers[1:-1:2], layers[2:-1:2], strict=True)
    ):
        # The first block receives the activation already stored in ``trunk``.
        if block_index:
            _unhalved_squareplus_into(trunk, branch, scratch)
            branch_input = branch
        else:
            branch_input = trunk
        _affine_into(branch_input, first_pair, scratch)
        _unhalved_squareplus_into(scratch, scratch, branch)
        _affine_into(scratch, second_pair, branch)
        trunk += branch

    paired_output = model.paired_scalar_output if scalar_output else model.paired_output
    y = np.empty((n_cases, paired_output[0].shape[0]), dtype=dtype)
    _affine_into(trunk.reshape(n_cases, 2 * width), paired_output, y)

    distribution = model.distribution
    centered = x - distribution["confidence_mean_inputs_scaled"]
    whitened = centered @ distribution["confidence_input_whitener_scaled"].T
    correction = (np.sum(whitened**2, axis=-1) + distribution["confidence_distance_offset"]) / (
        2 * _spec.N_INPUTS
    )
    confidence = _spec.OUTPUT_SLICES[("analysis_confidence",)]
    y[:, confidence.start] -= correction
    transition_start = _spec.OUTPUT_SLICES[("transition", "upper")].start
    transition_stop = _spec.OUTPUT_SLICES[("transition", "lower")].stop
    np.clip(
        y[:, transition_start:transition_stop], 0, 1, out=y[:, transition_start:transition_stop]
    )
    return y
