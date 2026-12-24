"""Generate synthetic rows that anchor the cylinder limit of thick airfoils."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aerosandbox as asb
import numpy as np
import tyro
from aerosandbox.library.aerodynamics.viscous import Cd_cylinder

from neuralfoil import _spec
from training.training_data.shards import DEFAULT_SHARDS_DIR, ShardWriter


def make_cylinder(rng: np.random.Generator, n_points: int = 320) -> asb.KulfanAirfoil:
    """Fit a randomized surface discretization of a unit cylinder with Kulfan weights."""
    s = np.sort(rng.random(n_points))
    s[0] = 0
    s[-1] = 1
    theta = 2 * np.pi * s
    return asb.Airfoil(
        name="Cylinder",
        coordinates=np.stack([0.5 + 0.5 * np.cos(theta), 0.5 * np.sin(theta)], axis=1),
    ).to_kulfan_airfoil(n_weights_per_side=_spec.N_WEIGHTS_PER_SIDE)


def make_row(rng: np.random.Generator) -> dict[str, Any]:
    airfoil = make_cylinder(rng)
    alpha = rng.uniform(-180, 180)
    Re = float(10 ** (5.5 + 1.5 * rng.standard_normal()))
    CD = Cd_cylinder(Re_D=Re, mach=0, include_mach_effects=False)
    outputs = _spec.empty_tree(_spec.SCHEMA.outputs)
    outputs.update(
        analysis_confidence=float("nan"),
        CL=0.0,
        CD=CD,
        # The drag acts at the center, a quarter chord behind the moment reference.
        CM=-0.25 * CD * np.sin(np.deg2rad(alpha)),
    )
    return {
        "inputs": {
            "kulfan_parameters": {
                "upper_weights": np.asarray(airfoil.upper_weights, dtype=float),
                "lower_weights": np.asarray(airfoil.lower_weights, dtype=float),
                "leading_edge_weight": float(airfoil.leading_edge_weight),
                "TE_thickness": float(airfoil.TE_thickness),
            },
            "alpha": alpha,
            "Re": Re,
            "mach": 0.0,
            "n_crit": rng.uniform(4, 14),
            "xtr_upper": 1.0,
            "xtr_lower": 1.0,
        },
        "outputs": outputs,
    }


@dataclass
class Config:
    output_dir: Path = DEFAULT_SHARDS_DIR
    n_cases: int = 100_000
    seed: int | None = None


def main(config: Config) -> None:
    rng = np.random.default_rng(None if config.seed is None else [config.seed, 0xC1])
    with ShardWriter(config.output_dir, prefix="data_cylinder") as writer:
        for i in range(config.n_cases):
            writer.append(
                {
                    **make_row(rng),
                    "metadata": {
                        "case_id": rng.bytes(16).hex(),
                        "stratum": "cylinder",
                    },
                }
            )
            if (i + 1) % 10_000 == 0:
                print(f"{i + 1} / {config.n_cases} cases", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Config, description=__doc__))
