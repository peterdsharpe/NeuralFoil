"""Translate canonical nested training records to NeuralFoil's latent tensors."""

from collections.abc import Sequence
from typing import Any

import numpy as np
import polars as pl

from neuralfoil import _core, _spec
from training.training_data.schema import nested_column


def extract_tree(
    frame: pl.DataFrame,
    root: str,
    fields: Sequence[_spec.Field],
) -> dict[str, Any]:
    """Materialize one canonical struct column as a nested tree of NumPy arrays."""

    def leaf(key_path: _spec.KeyPath) -> np.ndarray:
        return frame.select(nested_column(root, *key_path)).to_series().to_numpy()

    return _spec.tree_from_key_paths({field.key_path: leaf(field.key_path) for field in fields})


def encode_input_tree(inputs: dict[str, Any]) -> np.ndarray:
    kulfan = inputs["kulfan_parameters"]
    upper_weights = kulfan["upper_weights"]
    lower_weights = kulfan["lower_weights"]
    columns = _core.encode_inputs(
        kulfan_parameters={
            "upper_weights": [upper_weights[:, i] for i in range(_spec.N_WEIGHTS_PER_SIDE)],
            "lower_weights": [lower_weights[:, i] for i in range(_spec.N_WEIGHTS_PER_SIDE)],
            "leading_edge_weight": kulfan["leading_edge_weight"],
            "TE_thickness": kulfan["TE_thickness"],
        },
        alpha=inputs["alpha"],
        Re=inputs["Re"],
        mach=inputs["mach"],
        n_crit=inputs["n_crit"],
        xtr_upper=inputs["xtr_upper"],
        xtr_lower=inputs["xtr_lower"],
    )
    return np.stack(columns, axis=-1)


def encode_output_tree(outputs: dict[str, Any], Re: np.ndarray) -> np.ndarray:
    return np.stack(_core.encode_outputs(outputs=outputs, Re=Re), axis=-1)
