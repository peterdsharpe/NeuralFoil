"""NeuralFoil computes in the array library of its inputs.

NumPy, JAX, PyTorch, and CasADi (through ``_casadi_arrays``) share most functions, so the code
asks for ``xp = library(x)`` and then calls ``xp.exp(x)``. This module has that dispatch, and the
operations in which the libraries differ.
"""

import sys
import weakref
from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
from types import ModuleType
from typing import Any, TypeAlias

import numpy as np

from neuralfoil import _spec

# The arrays of these libraries have no useful common static base type.
Array: TypeAlias = Any


def is_casadi(value: Any) -> bool:
    casadi = sys.modules.get("casadi")
    return casadi is not None and isinstance(value, (casadi.MX, casadi.SX, casadi.DM))


def numbers(value: Any) -> Any:
    """Return a CasADi DM, which holds numbers and no symbols, as a NumPy array; else the value."""
    casadi = sys.modules.get("casadi")
    return value.full() if casadi is not None and isinstance(value, casadi.DM) else value


def is_torch(value: Any) -> bool:
    torch = sys.modules.get("torch")
    return torch is not None and isinstance(value, torch.Tensor)


def torch_is_compiling() -> bool:
    """Whether torch.compile is tracing this code. It cannot trace all of NumPy."""
    torch = sys.modules.get("torch")
    return torch is not None and torch.compiler.is_compiling()


def _first_foreign(value: Any) -> Array | None:
    """Return the first array of another library than NumPy in a value or its items."""
    if isinstance(value, (float, int, np.generic)):
        return None
    if isinstance(value, (list, tuple, np.ndarray)):
        if isinstance(value, np.ndarray):
            if torch_is_compiling() or value.dtype != object:
                return None
            value = value.flat
        for item in value:
            array = _first_foreign(item)
            if array is not None:
                return array
        return None
    if is_torch(value) or is_casadi(value) or hasattr(value, "__array_namespace__"):
        return value
    return None


def library(value: Any) -> ModuleType:
    """
    Return the module that has NumPy's functions for an array, or for the items of a list.

    In a mixture, the library that is not NumPy decides, because NumPy's values can join it.
    """
    array = _first_foreign(value)
    if array is None:
        return np
    if is_torch(array):
        return sys.modules["torch"]
    if is_casadi(array):
        from neuralfoil import _casadi_arrays

        return _casadi_arrays
    return array.__array_namespace__()  # The Python array API standard, which JAX follows


def as_like(x: Array, like: Array, is_constant: bool = False) -> Array:
    """
    Convert an array to the library, type, and device of another one. CasADi takes NumPy's.

    `is_constant` says that it is one of NeuralFoil's own arrays, such as a weight, which never
    changes. Nobody may write to the result, which others can use, too.
    """
    if is_torch(like):
        if not is_torch(x) and like.is_cuda and not torch_is_compiling():
            return _on_gpu(np.asarray(x), like.dtype, like.device, is_constant)
        return sys.modules["torch"].as_tensor(x, dtype=like.dtype, device=like.device)
    xp = library(like)
    return x if xp is np or is_casadi(like) else xp.asarray(x, dtype=like.dtype)


# Copies of NumPy's arrays on a GPU: NeuralFoil's own arrays, and the last small ones, by their
# contents. Each copy to the card takes longer than most operations there.
_constants: dict[tuple, tuple[np.ndarray, Array]] = {}
_small_arrays: dict[tuple, Array] = {}
_MAX_SMALL_ARRAYS, _MAX_SMALL_BYTES = 2**11, 2**15


def _on_gpu(x: np.ndarray, dtype: Any, device: Any, is_constant: bool) -> Array:
    """
    Copy an array to a GPU, once. While a CUDA graph is captured (`torch.cuda.graph()`), nothing may
    wait for the card, so the graph then copies an array that is not there yet at each replay.
    """
    torch = sys.modules["torch"]
    is_captured = torch.cuda.is_current_stream_capturing()
    key, result = None, None
    if is_constant:
        key = (id(x), dtype, device)  # (Kept with the array, so that no other one gets its id)
        result = _constants[key][1] if key in _constants else None
    elif x.nbytes <= _MAX_SMALL_BYTES:
        key = (x.tobytes(), x.shape, x.dtype, dtype, device)
        result = _small_arrays.get(key)
    if result is None:
        # Not in a transform of `torch.func`, nor in inference mode, since others use it later
        with torch._C._DisableFuncTorch(), torch.inference_mode(False):
            result = torch.from_numpy(x.copy()).to(dtype)
            if is_captured:
                _keep_for_graph(result := result.pin_memory())
                return result.to(device, non_blocking=True)
            result = result.to(device)
        if is_constant:
            _constants[key] = x, result
        elif key is not None:
            _small_arrays[key] = result
            if len(_small_arrays) > _MAX_SMALL_ARRAYS:
                del _small_arrays[next(iter(_small_arrays))]
    if is_captured:
        _keep_for_graph(result)
    return result


def _keep_for_graph(x: Array) -> None:
    """Keep a tensor, which the CUDA graph being captured reads at each replay, as long as that."""
    graph = sys.modules["torch"].cuda.CUDAGraph.get_currently_capturing_graph()
    weakref.finalize(graph, lambda x: None, x).atexit = False


def full_precision(x: Array) -> AbstractContextManager:
    """Turn off PyTorch's automatic mixed precision, which has too few digits for some products."""
    if is_torch(x):
        return sys.modules["torch"].autocast(device_type=x.device.type, enabled=False)
    return nullcontext()


def _at_least_single(x: Array) -> Array:
    """Convert integers to floating-point numbers, and half precision to single precision."""
    xp = library(x)
    x = x if "float" in str(x.dtype) else 1.0 * x
    dtype = xp.promote_types(x.dtype, xp.float32)
    return x.to(dtype) if is_torch(x) else xp.asarray(x, dtype=dtype)


def _to_numpy(value: Any) -> Array:
    """Copy a value to a NumPy array of double precision, or of complex numbers."""
    return np.array(value) * np.float64(1)


def join(*values: Any) -> list[Array]:
    """
    Convert numbers, lists, and arrays to arrays of one library.

    NumPy's values take the library, precision, and device of the first value that is not NumPy's.
    Only CasADi's symbols can stay next to NumPy's arrays.
    """
    like = _first_foreign(values)
    if like is None or is_casadi(like):
        return [
            # Copies: old result keys can need the inputs again later
            _to_numpy(value) if _first_foreign(value) is None else _casadi_column(value)
            for value in values
        ]
    like = _at_least_single(like)

    def convert(value: Any) -> Array:
        if _first_foreign(value) is None:
            # PyTorch cannot read all of NumPy's arrays, such as reversed ones
            return as_like(value if torch_is_compiling() else _to_numpy(value), like)
        if isinstance(value, (list, tuple, np.ndarray)):
            return library(like).stack([convert(item) for item in value])
        return _at_least_single(value)

    return [convert(value) for value in values]


_SHAPE_ERROR = "With CasADi, each input must be a scalar or have one value per case."


def _casadi_column(x: Any) -> Array:
    import casadi

    if isinstance(x, (list, tuple, np.ndarray)):
        n_values = len(x)
        try:
            x = casadi.vertcat(*x)
        except NotImplementedError as error:  # Nested lists or arrays
            raise ValueError(_SHAPE_ERROR) from error
    else:
        n_values, x = x.numel(), x.T if x.shape[0] == 1 else x
    if x.shape != (n_values, 1):
        raise ValueError(_SHAPE_ERROR)
    return np.squeeze(x.full()) if isinstance(x, casadi.DM) else x  # DM has numbers, not symbols


def rows(x: Any) -> tuple[Any, ...]:
    """Split the leading axis. Indexing a CasADi matrix with ``x[i]`` is linear, not by row."""
    if is_casadi(x):
        x = x.T if x.shape[0] == 1 else x  # CasADi vectors can also be rows
        return tuple(x[i, :] for i in range(x.shape[0]))
    return tuple(x)


def stack_features(features: Sequence[Array]) -> Array:
    """Broadcast arrays to one shape, and stack them along a new last axis."""
    xp = library(features)
    if xp is np or xp.__name__ in ("neuralfoil._casadi_arrays", "aerosandbox.numpy"):
        # CasADi has no `broadcast_to`, and NumPy's is slow. A CasADi column has the shape (n, 1).
        shape = np.broadcast_shapes(*{x.shape[:1] if is_casadi(x) else x.shape for x in features})
        if xp is not np and len(shape) > 1:
            raise ValueError(_SHAPE_ERROR)
        ones = np.ones(shape)
        return xp.stack([ones * x for x in features], axis=-1)
    shape = xp.broadcast_shapes(*[x.shape for x in features])
    stacked = xp.stack([xp.broadcast_to(x, shape) for x in features], axis=-1)
    # PyTorch's forward mode gives a 0-d tensor times a number a derivative in double precision,
    # which a matrix product refuses. A conversion corrects it.
    return stacked.to(stacked.dtype, copy=True) if is_torch(stacked) else stacked


def feature_slice(x: Array, start: int, stop: int | None = None) -> Array:
    return x[:, start:stop] if is_casadi(x) else x[..., start:stop]


def feature_item(x: Array, index: int) -> Array:
    return x[:, index] if is_casadi(x) else x[..., index]


def add_feature_axis(x: Array) -> Array:
    return x if is_casadi(x) else library(x).reshape(x, (*np.shape(x), 1))


def concatenate_features(arrays: Sequence[Array]) -> Array:
    return library(arrays[0]).concatenate(arrays, axis=1 if is_casadi(arrays[0]) else -1)


def linear(x: Array, weight: Array, bias: Array) -> Array:
    """Apply a linear layer over the last axis."""
    if is_casadi(x):
        return x @ weight.T + np.ones((x.shape[0], 1)) @ np.reshape(bias, (1, -1))
    if is_torch(x):  # In mixed precision, `+ bias` would return to full precision
        return sys.modules["torch"].nn.functional.linear(x, weight, bias)
    return x @ weight.T + bias


def flip_features(x: Array, flip: _spec.LatentFlip) -> Array:
    """Apply an alpha-flip signed permutation over the last axis, exactly."""
    if is_casadi(x):
        return x @ flip.matrix
    indices = flip.indices
    if is_torch(x):  # On a GPU, compiled training is 20% slower with indices from NumPy
        torch = sys.modules["torch"]
        if x.is_cuda and not torch_is_compiling():
            indices = _on_gpu(indices, torch.int64, x.device, is_constant=True)
        else:
            indices = torch.as_tensor(indices, device=x.device)
    return x[..., indices] * as_like(flip.signs, x, is_constant=True)


def stack_symmetry_branches(x: Array, x_flipped: Array) -> Array:
    if is_casadi(x):
        return library(x).concatenate((x, x_flipped), axis=0)
    return library(x).stack((x, x_flipped), axis=-2)


def unstack_symmetry_branches(x: Array) -> tuple[Array, Array]:
    if is_casadi(x):
        split = x.shape[0] // 2
        return x[:split, :], x[split:, :]
    return x[..., 0, :], x[..., 1, :]


def fused_output(hidden: Array, weight: Array, bias: Array, flip: _spec.LatentFlip) -> Array:
    """Apply the output layer to both symmetry branches, and average them."""
    if is_casadi(hidden):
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


def squared_mahalanobis_distance(x: Array, mean: Array, whitener: Array) -> Array:
    """
    Compute the squared Mahalanobis distance.

    Uses the whitening transform W (with ``W.T @ W`` the inverse covariance):
    ``||W @ (x - mean)||**2``, which is nonnegative by construction.
    """
    if is_casadi(x):
        whitened = (x - np.ones((x.shape[0], 1)) @ np.reshape(mean, (1, -1))) @ whitener.T
        return library(x).sum(whitened**2, axis=1)
    with full_precision(x):
        whitened = (x - as_like(mean, x, True)) @ as_like(whitener, x, True).T
        return library(x).sum(whitened**2, axis=-1)
