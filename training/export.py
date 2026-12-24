"""Export resumable Torch checkpoints as small NumPy inference artifacts."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import tyro

from neuralfoil import MODEL_SIZES
from neuralfoil._artifact import ARTIFACT_FORMAT_VERSION

PACKAGE_MODEL_DIR = Path(__file__).parent.parent / "neuralfoil" / "models"


def export_checkpoint(
    checkpoint_path: Path, output_path: Path, *, theta_denominator_floor: float
) -> None:
    if not 0 < theta_denominator_floor < np.inf:
        raise ValueError(f"The theta floor must be positive, got {theta_denominator_floor}.")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = checkpoint["model_state_dict"]
    layer_indices = sorted(int(key.split(".")[1]) for key in state if key.endswith(".weight"))
    if layer_indices != list(range(len(layer_indices))):
        raise ValueError(f"Checkpoint has non-contiguous layer indices: {layer_indices}")

    arrays = {
        **{f"weight_{i}": state[f"net.{i}.weight"].cpu().numpy() for i in layer_indices},
        **{f"bias_{i}": state[f"net.{i}.bias"].cpu().numpy() for i in layer_indices},
        "mean_inputs_scaled": checkpoint["mean_inputs_scaled"].cpu().numpy(),
        "input_whitener_scaled": checkpoint["input_whitener_scaled"].cpu().numpy(),
        "format_version": np.asarray(ARTIFACT_FORMAT_VERSION),
        "theta_denominator_floor": np.asarray(theta_denominator_floor),
    }
    if not all(np.isfinite(array).all() for array in arrays.values()):
        raise ValueError(
            f"{checkpoint_path} has values that are not finite: the training diverged."
        )
    np.savez(output_path, **arrays)


@dataclass
class Config:
    theta_denominator_floor: float
    """Regularizes the momentum thickness where the edge velocity crosses zero. The packaged
    models use 0.15 (xsmall, small), 0.05 (medium), and 0.03 (large, xlarge)."""

    checkpoints: tyro.conf.Positional[list[Path]] = field(default_factory=list)
    """Checkpoints to export; by default, every nn-*.pth beside this script."""

    install: bool = False
    """Export into the package. Each checkpoint must be named nn-<model size>.pth."""


def main(config: Config) -> None:
    checkpoints = config.checkpoints or sorted(Path(__file__).parent.glob("nn-*.pth"))
    if not checkpoints:
        raise SystemExit("No checkpoints given and no nn-*.pth files found here.")
    if config.install:
        installable = {f"nn-{size}" for size in MODEL_SIZES}
        if unknown := [path.name for path in checkpoints if path.stem not in installable]:
            raise SystemExit(f"--install needs names like nn-<size>.pth, not {unknown}.")
    for checkpoint_path in checkpoints:
        output_dir = PACKAGE_MODEL_DIR if config.install else checkpoint_path.parent
        output_path = output_dir / checkpoint_path.with_suffix(".npz").name
        export_checkpoint(
            checkpoint_path,
            output_path,
            theta_denominator_floor=config.theta_denominator_floor,
        )
        print(f"{checkpoint_path} -> {output_path}")


if __name__ == "__main__":
    main(tyro.cli(Config, description=__doc__))
