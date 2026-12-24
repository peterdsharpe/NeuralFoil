"""Load sharded Parquet training data into batches.

Rows are partitioned by case ID across train/test sets and training processes;
only the primary process materializes validation rows.
"""

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

from neuralfoil import _spec
from training.training_data.scaling import encode_input_tree, encode_output_tree, extract_tree
from training.training_data.schema import nested_column
from training.training_data.shards import scan_dataset


def nullify_unphysical(outputs: dict[str, Any]) -> dict[str, Any]:
    """Replace unavailable or unphysical targets independently with NaN."""
    cleaned = _spec.tree_from_key_paths(
        {
            field.key_path: np.array(
                _spec.get_key_path(outputs, field.key_path), dtype=float, copy=True
            )
            for field in _spec.SCHEMA.outputs
        }
    )

    def keep(key_path: _spec.KeyPath, valid: np.ndarray) -> None:
        values = _spec.get_key_path(cleaned, key_path)
        values[~valid] = np.nan

    confidence = cleaned["analysis_confidence"]
    keep(("analysis_confidence",), np.isfinite(confidence) & (confidence >= 0) & (confidence <= 1))
    keep(("CL",), np.isfinite(cleaned["CL"]))
    CD = cleaned["CD"]
    keep(("CD",), np.isfinite(CD) & (CD > 0))
    keep(("CM",), np.isfinite(cleaned["CM"]))
    for side in ("upper", "lower"):
        transition = cleaned["transition"][side]
        keep(
            ("transition", side),
            np.isfinite(transition) & (transition >= 0) & (transition <= 1),
        )
        boundary_layer = cleaned["boundary_layer"][side]
        theta = boundary_layer["theta"]
        H = boundary_layer["H"]
        ue_over_vinf = boundary_layer["ue_over_vinf"]
        keep(
            ("boundary_layer", side, "theta"),
            np.isfinite(theta) & (theta > 0),
        )
        keep(
            ("boundary_layer", side, "H"),
            np.isfinite(H) & (H >= 1),
        )
        keep(
            ("boundary_layer", side, "ue_over_vinf"),
            np.isfinite(ue_over_vinf) & (np.abs(ue_over_vinf) <= 20),
        )

    return cleaned


def _scaled_xy(frame: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    inputs = extract_tree(frame, "inputs", _spec.SCHEMA.inputs)
    outputs = nullify_unphysical(extract_tree(frame, "outputs", _spec.SCHEMA.outputs))
    return (
        encode_input_tree(inputs).astype(np.float32),
        encode_output_tree(outputs, Re=inputs["Re"]).astype(np.float32),
    )


def load_arrays(
    directory: Path,
    *,
    rank: int = 0,
    world_size: int = 1,
    max_rows: int | None = None,
    test_case_modulus: int = 20,
    seed: int = 0,
    distribution_sample_rows: int = 2_000_000,
) -> dict[str, np.ndarray]:
    """Load scaled arrays, partitioning cases consistently across processes."""
    lf = scan_dataset(directory).select("inputs", "outputs", "metadata")
    if max_rows is not None:
        lf = lf.limit(max_rows)

    case_id = nested_column("metadata", "case_id")
    is_test = case_id.hash(seed=seed) % test_case_modulus == 0

    rank_bucket = (case_id.hash(seed=seed + 1) % world_size) == rank
    x_train, y_train = _scaled_xy(lf.filter(~is_test & rank_bucket).collect())

    sample = lf.filter(~is_test).limit(distribution_sample_rows).collect()
    x_sample = encode_input_tree(extract_tree(sample, "inputs", _spec.SCHEMA.inputs)).astype(
        np.float32
    )
    varies = np.ptp(x_sample, axis=0) > 0
    if constant := [key for key, column in _spec.INPUT_SLICES.items() if not varies[column].all()]:
        raise ValueError(
            "Each input must vary in the training data, because the model measures how far a case is "
            f"from the data. Constant: {', '.join('.'.join(key) for key in constant)}."
        )
    # A float32 running sum over millions of rows would lose the low bits of the mean.
    mean_inputs = x_sample.mean(axis=0, dtype=np.float64)
    cov_inputs = np.cov(x_sample, rowvar=False)

    if rank == 0:
        x_test, y_test = _scaled_xy(lf.filter(is_test).collect())
    else:
        x_test = np.empty((0, x_train.shape[1]), dtype=np.float32)
        y_test = np.empty((0, y_train.shape[1]), dtype=np.float32)

    return {
        "x_train": x_train,
        "y_train": y_train,
        "x_test": x_test,
        "y_test": y_test,
        "mean_inputs": mean_inputs,
        "cov_inputs": cov_inputs,
    }


class DeviceBatches:
    """Yield deterministic shuffled batches from one data partition."""

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        batch_size: int,
        device: torch.device,
        n_batches: int,
        seed: int = 0,
    ):
        self.x = torch.from_numpy(x).to(device)
        self.y = torch.from_numpy(y).to(device)
        self.batch_size = batch_size
        self.n_batches = n_batches
        self.seed = seed

    def __len__(self) -> int:
        return self.n_batches

    def epoch(self, epoch_index: int, first_batch: int = 0):
        generator = torch.Generator(device="cpu").manual_seed(self.seed + epoch_index)
        order = torch.randperm(len(self.x), generator=generator).to(self.x.device)
        for b in range(first_batch, self.n_batches):
            idx = order[b * self.batch_size : (b + 1) * self.batch_size]
            yield self.x[idx], self.y[idx]
