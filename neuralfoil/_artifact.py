"""Load the small, framework-neutral artifacts shipped with NeuralFoil."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from neuralfoil import _spec

# Covers both the archive schema and the forward graph.
ARTIFACT_FORMAT_VERSION = 1

_METADATA_KEYS = {"format_version", "theta_denominator_floor"}


@dataclass  # Not frozen: some versions of PyTorch cannot compile code with a frozen constant
class ModelArtifact:
    """A validated release artifact plus its cached NumPy parameters."""

    layers: tuple[tuple[np.ndarray, np.ndarray], ...]
    distribution: dict[str, np.ndarray | float]
    theta_denominator_floor: float
    folded_layers: tuple[tuple[np.ndarray, np.ndarray], ...]
    paired_input: tuple[np.ndarray, np.ndarray]
    paired_output: tuple[np.ndarray, np.ndarray]
    paired_scalar_output: tuple[np.ndarray, np.ndarray]


def _add_fused_confidence_distribution(
    distribution: dict[str, np.ndarray],
) -> dict[str, np.ndarray | float]:
    """Precompute the symmetry-averaged confidence distance."""
    mean = distribution["mean_inputs_scaled"].astype(np.float64, copy=False)
    whitener = distribution["input_whitener_scaled"].astype(np.float64, copy=False)

    # The average over x and its flipped copy is |A x - b|^2 = |R (x - fused_mean)|^2 + offset. The QR
    # decomposition avoids A.T @ A, which would lose half of the digits.
    A = np.concatenate((whitener, whitener @ _spec.INPUT_FLIP_MATRIX.T)) / np.sqrt(2)
    b = np.tile(whitener @ mean, 2) / np.sqrt(2)
    Q, R = np.linalg.qr(A)
    fused_mean = np.linalg.solve(R, Q.T @ b)
    offset = np.sum((b - A @ fused_mean) ** 2)

    return {
        **distribution,
        "confidence_mean_inputs_scaled": fused_mean,
        "confidence_input_whitener_scaled": R,
        "confidence_distance_offset": float(offset),
    }


def _read_artifact(
    path: Path,
) -> tuple[
    list[tuple[np.ndarray, np.ndarray]],
    dict[str, np.ndarray | float],
    dict[str, np.ndarray],
]:
    with np.load(path, allow_pickle=False) as artifact:
        arrays = {key: artifact[key] for key in artifact.files}

    weight_indices = sorted(
        int(key.removeprefix("weight_")) for key in arrays if key.startswith("weight_")
    )
    if weight_indices != list(range(len(weight_indices))):
        raise ValueError(f"{path} has non-contiguous layer indices: {weight_indices}")
    try:
        layers = [(arrays.pop(f"weight_{i}"), arrays.pop(f"bias_{i}")) for i in weight_indices]
    except KeyError as error:
        raise ValueError(f"{path} is missing {error.args[0]!r}") from error

    distribution_keys = ("mean_inputs_scaled", "input_whitener_scaled")
    try:
        distribution = {key: arrays.pop(key) for key in distribution_keys}
    except KeyError as error:
        raise ValueError(f"{path} is missing {error.args[0]!r}") from error
    metadata = {key: arrays.pop(key) for key in _METADATA_KEYS if key in arrays}
    if arrays:
        raise ValueError(f"{path} has unexpected arrays: {sorted(arrays)}")
    if not layers:
        raise ValueError(f"{path} contains no network layers")
    return layers, _add_fused_confidence_distribution(distribution), metadata


def _scalar(path: Path, metadata: dict[str, np.ndarray], key: str):
    try:
        value = metadata[key]
    except KeyError as error:
        raise ValueError(f"{path} is missing artifact metadata {key!r}") from error
    if value.shape != ():
        raise ValueError(f"{path} metadata {key!r} must be scalar")
    return value.item()


def _fold_squareplus_factors(
    layers: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Fold 1/2 factors into weights that follow unhalved Squareplus kernels."""
    folded = list(layers)
    for block_index, first_index in enumerate(range(1, len(folded) - 1, 2)):
        if block_index:
            weight, bias = folded[first_index]
            folded[first_index] = (weight * np.asarray(0.5, dtype=weight.dtype), bias)
        second_index = first_index + 1
        weight, bias = folded[second_index]
        folded[second_index] = (weight * np.asarray(0.5, dtype=weight.dtype), bias)
    return tuple(folded)


def _paired_input_parameters(weight: np.ndarray, bias: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    signs = _spec.INPUT_FLIP.signs.astype(weight.dtype, copy=False)
    flipped_weight = weight[:, _spec.INPUT_FLIP.indices] * signs
    return np.concatenate((weight, flipped_weight)), np.concatenate((bias, bias))


def _paired_output_parameters(
    weight: np.ndarray,
    bias: np.ndarray,
    flip: _spec.LatentFlip,
) -> tuple[np.ndarray, np.ndarray]:
    signs = flip.signs
    paired_weight = np.concatenate((weight, signs[:, None] * weight[flip.indices]), axis=1)
    paired_bias = bias + signs * bias[flip.indices]
    return paired_weight / 2, paired_bias / 2


def load_model_artifact(path: Path) -> ModelArtifact:
    """Load and prepare a versioned release artifact for public inference."""
    layers, distribution, metadata = _read_artifact(path)
    if set(metadata) != _METADATA_KEYS:
        missing = sorted(_METADATA_KEYS - set(metadata))
        raise ValueError(f"{path} is missing release metadata: {missing}")
    if _scalar(path, metadata, "format_version") != ARTIFACT_FORMAT_VERSION:
        raise ValueError(f"{path} has an unsupported artifact format")

    theta_floor = float(_scalar(path, metadata, "theta_denominator_floor"))
    if not np.isfinite(theta_floor) or theta_floor <= 0:
        raise ValueError(f"{path} has an invalid theta denominator floor")

    folded_layers = _fold_squareplus_factors(layers)
    output_weight, output_bias = folded_layers[-1]
    return ModelArtifact(
        layers=tuple(layers),
        distribution=distribution,
        theta_denominator_floor=theta_floor,
        folded_layers=folded_layers,
        paired_input=_paired_input_parameters(*folded_layers[0]),
        paired_output=_paired_output_parameters(output_weight, output_bias, _spec.OUTPUT_FLIP),
        paired_scalar_output=_paired_output_parameters(
            output_weight[: _spec.N_SCALAR_OUTPUTS],
            output_bias[: _spec.N_SCALAR_OUTPUTS],
            _spec.SCALAR_OUTPUT_FLIP,
        ),
    )
