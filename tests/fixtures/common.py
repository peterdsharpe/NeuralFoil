"""Shared deterministic inputs and generated-row fixtures."""

import inspect

import aerosandbox as asb
import numpy as np

from neuralfoil import _spec

CAMBERED_KULFAN = {
    "upper_weights": np.array([0.20, 0.25, 0.20, 0.27, 0.20, 0.25, 0.20, 0.20]),
    "lower_weights": np.array([-0.10, -0.05, -0.10, 0.00, 0.05, 0.05, 0.10, 0.10]),
    "leading_edge_weight": 0.15,
    "TE_thickness": 0.002,
}


# The suffix of AeroSandbox's arguments and keys that are angles in degrees: "_deg" from 5.0 on
DEG = (
    "_deg"
    if "alpha_deg" in inspect.signature(asb.Airfoil.get_aero_from_neuralfoil).parameters
    else ""
)

# An optimized airfoil whose lower side lies above the upper one from x/c 0.5 to 0.85, by up to
# 2.8% of the chord: no solver can analyze it
CROSSING_KULFAN = {
    "upper_weights": np.array([0.1518, 0.3294, -0.2472, 0.4964, -0.2469, 0.2826, -0.1394, 0.4847]),
    "lower_weights": np.array([-0.0271, 0.2600, -0.3761, 0.4851, -0.2461, 0.3181, 0.4988, -0.1359]),
    "leading_edge_weight": -0.3709,
    "TE_thickness": 0.00087,
}


def between_kulfan(fraction: float) -> dict:
    """Kulfan parameters from `CAMBERED_KULFAN` (0) to `CROSSING_KULFAN` (1). The sides start to
    cross at about 0.57."""
    return {
        key: CAMBERED_KULFAN[key] + fraction * (CROSSING_KULFAN[key] - CAMBERED_KULFAN[key])
        for key in CAMBERED_KULFAN
    }


def random_outputs(rng: np.random.Generator, n_cases: int) -> dict:
    """Generate random, physically plausible user-facing model outputs."""
    return {
        "analysis_confidence": rng.uniform(0, 1, n_cases),
        "CL": rng.uniform(-2, 3, n_cases),
        "CD": rng.uniform(1e-3, 0.5, n_cases),
        "CM": rng.uniform(-0.4, 0.2, n_cases),
        "transition": {
            "upper": rng.uniform(0, 1, n_cases),
            "lower": rng.uniform(0, 1, n_cases),
        },
        "boundary_layer": {
            side: {
                "theta": rng.uniform(1e-6, 1e-2, (n_cases, _spec.N_BL_POINTS)),
                "H": rng.uniform(1.0, 20.0, (n_cases, _spec.N_BL_POINTS)),
                "ue_over_vinf": rng.uniform(-2, 2, (n_cases, _spec.N_BL_POINTS)),
            }
            for side in ("upper", "lower")
        },
    }


def random_row(rng: np.random.Generator) -> dict:
    outputs = {
        "analysis_confidence": float(rng.integers(0, 2)),
        "CL": rng.uniform(-2, 3),
        "CD": rng.uniform(1e-3, 0.5),
        "CM": rng.uniform(-0.4, 0.2),
        "transition": {
            "upper": rng.uniform(0, 1),
            "lower": rng.uniform(0, 1),
        },
        "boundary_layer": {
            side: {
                "theta": rng.uniform(1e-6, 1e-2, _spec.N_BL_POINTS),
                "H": rng.uniform(1, 20, _spec.N_BL_POINTS),
                "ue_over_vinf": rng.uniform(-2, 2, _spec.N_BL_POINTS),
            }
            for side in ("upper", "lower")
        },
    }
    return {
        "inputs": {
            "kulfan_parameters": {
                "upper_weights": rng.uniform(0, 0.4, _spec.N_WEIGHTS_PER_SIDE),
                "lower_weights": rng.uniform(-0.4, 0.1, _spec.N_WEIGHTS_PER_SIDE),
                "leading_edge_weight": rng.uniform(-0.3, 0.3),
                "TE_thickness": rng.uniform(0, 0.01),
            },
            "alpha": rng.uniform(-20, 20),
            "Re": 10 ** rng.uniform(4, 8),
            "mach": rng.uniform(0, 0.7),
            "n_crit": rng.uniform(0, 18),
            "xtr_upper": rng.uniform(0, 1),
            "xtr_lower": rng.uniform(0, 1),
        },
        "outputs": outputs,
    }
