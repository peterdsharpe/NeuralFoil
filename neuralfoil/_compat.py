"""Names from NeuralFoil 0.3 that still work, each with a DeprecationWarning that gives the new one."""

import warnings
from collections.abc import Callable
from functools import cached_property
from typing import Any

import numpy as np

from neuralfoil import _spec
from neuralfoil._arrays import feature_item

# Each retired model size, with the current one that is both faster and more accurate.
_RETIRED_SIZES = {"xxsmall": "xsmall", "xxlarge": "large", "xxxlarge": "xlarge"}


def _flat_keys() -> dict[str, tuple[_spec.KeyPath, int | None, str]]:
    """Map each flat result key to its key path, its boundary-layer station, and its warning."""
    keys = {}
    for old, side in (("Top_Xtr", "upper"), ("Bot_Xtr", "lower")):
        message = f'The key "{old}" is from NeuralFoil 0.3: use ["transition"]["{side}"].'
        keys[old] = (("transition", side), None, message)
    for side in ("upper", "lower"):
        for old, new in (("theta", "theta"), ("H", "H"), ("ue/vinf", "ue_over_vinf")):
            # One text for all stations, so that a loop over them shows one warning.
            message = (
                f'The keys "{side}_bl_{old}_0", ... are from NeuralFoil 0.3: pass '
                f'include_boundary_layer=True, and use ["boundary_layer"]["{side}"]["{new}"], '
                f"with the {_spec.N_BL_POINTS} stations in the last dimension."
            )
            for station in range(_spec.N_BL_POINTS):
                keys[f"{side}_bl_{old}_{station}"] = (
                    ("boundary_layer", side, new),
                    station,
                    message,
                )
    return keys


_FLAT_KEYS = _flat_keys()


def _warn(message: str) -> None:
    """Warn at the line of user code that is two calls above the caller, where Python shows it."""
    warnings.warn(message, DeprecationWarning, stacklevel=4)


def current_model_size(model_size: str) -> str:
    """Translate a model size of NeuralFoil 0.3. Call this in the public functions themselves."""
    current = _RETIRED_SIZES.get(model_size, model_size)
    if current != model_size:
        _warn(
            f'NeuralFoil 0.4 has no "{model_size}" model: this uses "{current}", '
            "which is faster and more accurate."
        )
    return current


class _Number(np.float64):
    """A result for scalar inputs. NeuralFoil 0.3 gave an array of length 1, so [0] still works."""

    __iter__ = None  # Otherwise, __getitem__ would make this look like a sequence

    def __reduce__(self) -> tuple[type, tuple[float]]:
        return _Number, (float(self),)

    def __getitem__(self, index: Any) -> Any:
        warnings.warn(
            "For scalar inputs, NeuralFoil 0.4 gives numbers, not arrays of length 1: "
            "leave out the index.",
            DeprecationWarning,
            stacklevel=2,
        )
        return np.array([float(self)])[index]


def number_or_array(value: Any) -> Any:
    """Turn a real zero-dimensional NumPy result into a number, and leave other values alone."""
    is_number = isinstance(value, (np.generic, np.ndarray)) and value.ndim == 0
    return _Number(value) if is_number and value.dtype.kind == "f" else value


class AeroResult(dict):
    """
    The nested result dictionary, which also answers the flat keys of NeuralFoil 0.3.

    Iterating over it gives the current keys only.
    """

    def __init__(self, tree: dict[str, Any], evaluate_in_full: Callable[[], dict]):
        super().__init__(tree)
        self._evaluate_in_full = evaluate_in_full

    @cached_property
    def _full_result(self) -> dict[str, Any]:
        """NeuralFoil 0.3 always returned the boundary layer: compute it once if it is missing."""
        return self._evaluate_in_full()

    def _from_flat_key(self, key: str) -> Any:
        key_path, station, message = _FLAT_KEYS[key]
        _warn(message)
        if station is None:
            return _spec.get_key_path(self, key_path)
        source = self if "boundary_layer" in self else self._full_result
        profile = _spec.get_key_path(source, key_path)
        return number_or_array(feature_item(profile, station))

    def __missing__(self, key: Any) -> Any:
        if key in _FLAT_KEYS:
            return self._from_flat_key(key)
        hint = "; pass include_boundary_layer=True" if key == "boundary_layer" else ""
        raise KeyError(f"{key}{hint} (this result has {', '.join(map(str, self))})")

    def __contains__(self, key: Any) -> bool:
        return super().__contains__(key) or key in _FLAT_KEYS

    def get(self, key: Any, default: Any = None) -> Any:
        if key in _FLAT_KEYS and not super().__contains__(key):
            return self._from_flat_key(key)
        return super().get(key, default)
