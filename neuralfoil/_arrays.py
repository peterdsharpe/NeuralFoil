"""NeuralFoil computes in the array library of its inputs.

NumPy, JAX, PyTorch, and CasADi (through ``aerosandbox.numpy``) share most functions, so the code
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
    return type(value).__module__.startswith("casadi")


def is_torch(value: Any) -> bool:
    torch = sys.modules.get("torch")
    return torch is not None and isinstance(value, torch.Tensor)


def library(value: Any) -> ModuleType:
    """
    Return the module that has NumPy's functions for an array, or for the items of a list.

    In a mixture, the library that is not NumPy decides, because NumPy's values can join it.
    """
    if isinstance(value, (float, int, np.generic)):
        return np
    if isinstance(value, np.ndarray) and value.dtype != object:
        return np
    if isinstance(value, (list, tuple, np.ndarray)):
        items = value.flat if isinstance(value, np.ndarray) else value
        return next((xp for xp in map(library, items) if xp is not np), np)
    if is_torch(value):
        return sys.modules["torch"]
    if is_casadi(value):
        import aerosandbox.numpy

        return aerosandbox.numpy
    if hasattr(value, "__array_namespace__"):  # The Python array API standard, which JAX follows
        return value.__array_namespace__()
    return np


def as_like(x: Array, like: Array) -> Array:
    """Convert an array to the library, type, and device of another one. CasADi takes NumPy's."""
    if is_torch(like):
        return sys.modules["torch"].as_tensor(x, dtype=like.dtype, device=like.device)
    xp = library(like)
    return x if xp is np or is_casadi(like) else xp.asarray(x, dtype=like.dtype)


def full_precision(x: Array) -> AbstractContextManager:
    """Turn off PyTorch's automatic mixed precision, which has too few digits for some products."""
    if is_torch(x):
        return sys.modules["torch"].autocast(device_type=x.device.type, enabled=False)
    return nullcontext()


def join(*values: Array) -> list[Array]:
    """Give NumPy's values the library, type, and device of the first value that is not NumPy's."""
    like = next((value for value in values if library(value) is not np), None)
    return [as_like(value, like) if library(value) is np else value for value in values]


def to_array(x: Any) -> Array:
    """
    Convert numbers, lists, or an array to an array of their own library.

    Other libraries than NumPy get at least single precision, for integers as well.
    """
    xp = library(x)
    if xp is np:
        return np.array(x)  # A copy: old result keys can need the inputs again later
    if isinstance(x, (list, tuple, np.ndarray)):
        return xp.stack(join(*map(to_array, x)))
    dtype = xp.promote_types(xp.result_type(x, 1.0), xp.float32)
    return x.to(dtype) if is_torch(x) else xp.asarray(x, dtype=dtype)


_SHAPE_ERROR = "Each input must be a scalar or one-dimensional, with one value per case."


def asarray(x: Any) -> Array:
    """Convert a scalar or one value per case to an array, or to a CasADi column."""
    if library(x).__name__ == "aerosandbox.numpy":
        return _casadi_column(x)
    x = to_array(x)
    if x.ndim > 1:
        raise ValueError(_SHAPE_ERROR)
    return x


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


def rows(x: Any) -> tuple[Array, ...]:
    """Split the leading axis. Indexing a CasADi matrix with ``x[i]`` is linear, not by row."""
    if is_casadi(x):
        x = x.T if x.shape[0] == 1 else x  # CasADi vectors can also be rows
        return tuple(asarray(x[i, :]) for i in range(x.shape[0]))
    return tuple(map(asarray, x))


def stack_columns(columns: Sequence[Array], n_cases: int) -> Array:
    """Make a matrix with a row for each case from columns, or from scalars for all cases."""
    xp = library(columns)
    if xp is np or xp.__name__ == "aerosandbox.numpy":  # CasADi has no `broadcast_to`
        return xp.stack([np.ones(n_cases) * column for column in columns], axis=1)
    return xp.stack([xp.broadcast_to(column, (n_cases,)) for column in join(*columns)], axis=1)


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
        indices = sys.modules["torch"].as_tensor(indices, device=x.device)
    return x[..., indices] * as_like(flip.signs, x)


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
