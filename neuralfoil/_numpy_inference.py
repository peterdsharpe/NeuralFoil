"""A faster evaluation of a release model for NumPy arrays, algebraically equal to `_core`'s."""

import math

import numpy as np

from neuralfoil import _core, _spec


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
    """Evaluate a prepared release model over the last axis, with allocation-light NumPy kernels."""
    *shape, n_inputs = x.shape
    x = x.reshape(-1, n_inputs)
    blocks = np.array_split(x, max(1, math.ceil(len(x) / _BLOCK_SIZE)))
    y = np.concatenate(
        [_evaluate_block(block, model, scalar_output=scalar_output) for block in blocks]
    )
    return y.reshape(*shape, y.shape[-1])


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
    y[:, transition_start:transition_stop] = _core.limit_transitions(
        y[:, transition_start:transition_stop]
    )
    return y
