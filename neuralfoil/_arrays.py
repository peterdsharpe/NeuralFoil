"""NeuralFoil computes in the array library of its inputs.

NumPy, JAX, PyTorch, and CasADi (through ``_casadi_arrays``) share most functions, so the code
asks for ``xp = library(x)`` and then calls ``xp.exp(x)``. This module has that dispatch, and the
operations in which the libraries differ.
"""

import sys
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


def as_like(x: Array, like: Array, dtype: Any = None) -> Array:
    """
    Convert an array to the library, type, and device of another one. CasADi takes NumPy's.

    PyTorch can also get another `dtype`.
    """
    if is_torch(like):
        torch, dtype = sys.modules["torch"], dtype or like.dtype
        if like.is_cuda and not is_torch(x) and not torch_is_compiling():
            # Numbers are made on the GPU, which takes less time than a copy. But beyond the range of
            # single precision, `full()` raises an error, and a copy gives infinity
            if np.ndim(x) == 0 and not 3.4e38 < abs(x) < np.inf:
                return torch.full((), float(x), dtype=dtype, device=like.device)
            if torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing():
                return _copied_by_graph(x, dtype, like.device)
        return torch.as_tensor(x, dtype=dtype, device=like.device)
    xp = library(like)
    return x if xp is np or is_casadi(like) else xp.asarray(x, dtype=like.dtype)


def _copied_by_graph(x: np.ndarray, dtype: Any, device: Any) -> Array:
    """
    Copy an array to the GPU while a CUDA graph is captured (`torch.cuda.graph()`). Nothing may wait
    for the GPU then, so each replay copies the array again, from pinned memory, which PyTorch keeps
    as long as the graph.
    """
    torch = sys.modules["torch"]
    if torch.__version__ < "2.11":  # There, pinned memory makes the capture fail
        raise RuntimeError(
            "Before PyTorch 2.11, NeuralFoil can only run in a CUDA graph after an ordinary call with "
            "the same options, and if its inputs are numbers or tensors on the GPU, not arrays of NumPy."
        )
    return torch.as_tensor(x, dtype=dtype).pin_memory().to(device, non_blocking=True)


# NeuralFoil's own arrays on each GPU, by identity, with the arrays themselves
_on_gpu: dict[tuple, tuple[np.ndarray, Array]] = {}


def constant(x: np.ndarray, like: Array, dtype: Any = None) -> Array:
    """
    Convert one of NeuralFoil's own arrays, such as a weight, like `as_like()`.

    A GPU gets it once, for all later calls. So nobody may write to the result, and `x` must be an
    array that lives as long as the program.
    """
    torch = sys.modules.get("torch")
    if (
        not is_torch(like)
        or not like.is_cuda
        or torch_is_compiling()
        or type(torch.empty(0)) is not torch.Tensor  # PyTorch traces this, without any numbers
    ):
        return as_like(x, like, dtype)
    key = id(x), dtype or like.dtype, like.device
    if key not in _on_gpu:
        if torch.cuda.is_current_stream_capturing():
            return as_like(x, like, dtype)
        # In a new thread, because PyTorch's modes and transforms, such as `torch.inference_mode()`
        # and `torch.func.grad()`, act on one thread, and the tensor must not depend on them
        try:
            from concurrent.futures import ThreadPoolExecutor  # Here, since it takes 3 ms

            with ThreadPoolExecutor(1) as thread:
                copy = thread.submit(torch.tensor, x, dtype=key[1], device=key[2])
        except RuntimeError:  # Python starts no more threads once the main thread has ended
            return as_like(x, like, dtype)
        _on_gpu[key] = x, copy.result()
    return _on_gpu[key][1]


def cholesky(x: Array) -> Array:
    """
    Factorize matrices, which must be positive definite. Others raise an error, but PyTorch's check
    would wait for a GPU, so there they give NaN.
    """
    linalg = library(x).linalg
    return linalg.cholesky_ex(x).L if is_torch(x) and x.is_cuda else linalg.cholesky(x)


def inverse(x: Array) -> Array:
    """Invert matrices, which must be regular. PyTorch's check would wait for a GPU."""
    linalg = library(x).linalg
    return linalg.inv_ex(x).inverse if is_torch(x) and x.is_cuda else linalg.inv(x)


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
        indices = constant(indices, x, dtype=sys.modules["torch"].int64)
    return x[..., indices] * constant(flip.signs, x)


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
        whitened = (x - as_like(mean, x)) @ as_like(whitener, x).T
        return library(x).sum(whitened**2, axis=-1)
