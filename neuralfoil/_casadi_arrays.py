"""NumPy's functions that NeuralFoil's formulas use, for CasADi's matrices.

``_arrays.library()`` returns this module for CasADi's matrices, so that NeuralFoil's graph of
CasADi depends on no other package: AeroSandbox 5's ``aerosandbox.numpy`` turns CasADi's matrices
into arrays of its own, with other shapes. These compute as AeroSandbox 4's did, so the graph is
the same. A vector is a column (n, 1), and a point's features are a row of a matrix. Where no
argument is a matrix of CasADi, NumPy computes.
"""

from collections.abc import Sequence
from typing import Any

import casadi as cas
import numpy as np

_CASADI_TYPES = (cas.MX, cas.SX, cas.DM)


def _has_casadi(x: Any) -> bool:
    if isinstance(x, _CASADI_TYPES):
        return True
    if isinstance(x, (list, tuple)):
        return any(map(_has_casadi, x))
    return isinstance(x, np.ndarray) and x.dtype == object and any(map(_has_casadi, x.flat))


def _elementwise(numpy_function: Any, casadi_function: Any) -> Any:
    def function(x: Any) -> Any:
        return casadi_function(x) if _has_casadi(x) else numpy_function(x)

    function.__name__ = numpy_function.__name__
    return function


sin = _elementwise(np.sin, cas.sin)
cos = _elementwise(np.cos, cas.cos)
tanh = _elementwise(np.tanh, cas.tanh)
sqrt = _elementwise(np.sqrt, cas.sqrt)
exp = _elementwise(np.exp, cas.exp)
log = _elementwise(np.log, cas.log)
log10 = _elementwise(np.log10, cas.log10)
abs = _elementwise(np.abs, cas.fabs)


def _to_casadi(x: Any) -> Any:
    return x if isinstance(x, _CASADI_TYPES) else cas.DM(np.asarray(x))


def _broadcast(*arrays: Any) -> list:
    """
    Convert the arguments of an elementwise function to CasADi's matrices of one shape. As in
    NumPy, a vector of NumPy is a row where it meets a matrix; CasADi's vectors stay columns.
    Numbers stay as they are, since CasADi broadcasts them itself.
    """
    is_row = [not _has_casadi(x) and np.ndim(x) == 1 for x in arrays]
    matrices = [_to_casadi(x) for x in arrays]
    if max(x.shape[1] for x in matrices) > 1:
        matrices = [x.T if row else x for x, row in zip(matrices, is_row, strict=True)]
    shape = np.broadcast_shapes(*[x.shape for x in matrices])
    return [
        x
        if x.shape in (shape, (1, 1))
        else cas.repmat(x, shape[0] // x.shape[0], shape[1] // x.shape[1])
        for x in matrices
    ]


def where(condition: Any, x: Any, y: Any) -> Any:
    if not _has_casadi([condition, x, y]):
        return np.where(condition, x, y)
    return cas.if_else(*_broadcast(condition, x, y))


def clip(x: Any, lower: Any = None, upper: Any = None) -> Any:
    if not _has_casadi([x, lower, upper]):
        return np.clip(x, lower, upper)
    x, *limits = _broadcast(x, *[limit for limit in (lower, upper) if limit is not None])
    # Each comparison is False for NaN, so NaN stays NaN
    if lower is not None:
        x = where(x < limits[0], limits[0], x)
    if upper is not None:
        x = where(x > limits[-1], limits[-1], x)
    return x


def _axis(shape: tuple[int, int], axis: int) -> int:
    """CasADi's axis of NumPy's one: a column's last axis is its first."""
    if axis == -1:
        return 0 if shape[1] == 1 else 1
    if axis == -2 and shape[1] != 1:
        return 0
    if axis in (0, 1):
        return axis
    raise ValueError(f"CasADi's matrices have two axes, so there is no axis {axis}.")


def sum(x: Any, axis: int | None = None) -> Any:
    if not _has_casadi(x):
        return np.sum(x, axis=axis)
    if axis is None:
        return sum(sum(x, axis=0), axis=0)
    return cas.sum1(x).T if _axis(x.shape, axis) == 0 else cas.sum2(x)


def concatenate(arrays: Sequence[Any], axis: int = 0) -> Any:
    if not _has_casadi(arrays):
        return np.concatenate(arrays, axis=axis)
    matrices = [_to_casadi(x) for x in arrays]
    if _axis((1, max(x.shape[1] for x in matrices)), axis) == 0:
        # An empty part of a one-element vector is 1 x 0, which vertcat() would count as a row
        return cas.vertcat(*[x for x in matrices if x.shape != (1, 0)])
    return cas.horzcat(*matrices)


def stack(arrays: Sequence[Any], axis: int = 0) -> Any:
    """Stack columns, or NumPy's vectors, as the columns of a matrix (axis -1) or its rows (0)."""
    if not _has_casadi(arrays):
        return np.stack(arrays, axis=axis)
    if any(x.shape[1] != 1 if isinstance(x, _CASADI_TYPES) else np.ndim(x) != 1 for x in arrays):
        raise ValueError("Only columns of CasADi and vectors of NumPy can be stacked.")
    if axis in (0, -2):
        return cas.horzcat(*arrays).T
    if axis in (1, -1):
        return cas.horzcat(*arrays)
    raise ValueError(f"CasADi's matrices have two axes, so there is no axis {axis}.")
