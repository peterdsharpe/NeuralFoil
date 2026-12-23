"""Generate the golden inference fixtures for every model size."""

from pathlib import Path

import numpy as np

import neuralfoil as nf
from neuralfoil import MODEL_SIZES, ModelSize, _spec

FIXTURE_PATH = Path(__file__).parent / "golden.npz"

# Each case: 8 upper weights, 8 lower weights, LE weight, TE thickness,
# alpha, Re, Mach, n_crit, xtr_upper, xtr_lower.
INPUT_COLUMNS = (
    [f"upper_{i}" for i in range(8)]
    + [f"lower_{i}" for i in range(8)]
    + [
        "leading_edge_weight",
        "TE_thickness",
        "alpha",
        "Re",
        "mach",
        "n_crit",
        "xtr_upper",
        "xtr_lower",
    ]
)

_cambered_upper = [0.20, 0.25, 0.20, 0.27, 0.20, 0.25, 0.20, 0.20]
_cambered_lower = [-0.10, -0.05, -0.10, 0.00, 0.05, 0.05, 0.10, 0.10]
_symmetric = [0.15, 0.20, 0.15, 0.20, 0.15, 0.20, 0.15, 0.15]

CASES = [
    # Cambered airfoil at typical conditions
    _cambered_upper + _cambered_lower + [0.15, 0.002, 5.0, 1e6, 0.3, 9.0, 1.0, 1.0],
    # Low Re, low n_crit, negative alpha
    _cambered_upper + _cambered_lower + [0.15, 0.002, -5.0, 5e4, 0.0, 4.0, 1.0, 1.0],
    # Symmetric airfoil at alpha=0
    _symmetric + [-w for w in _symmetric] + [0.0, 0.002, 0.0, 1e6, 0.5, 9.0, 1.0, 1.0],
    # Symmetric airfoil, high alpha, forced upper transition
    _symmetric + [-w for w in _symmetric] + [0.0, 0.002, 12.0, 1e7, 0.65, 9.0, 0.3, 1.0],
    # Thick, blunt airfoil
    [0.45] * 8 + [-0.40] * 8 + [0.40, 0.010, 2.0, 3e5, 0.2, 9.0, 1.0, 1.0],
    # Very thin airfoil, high n_crit, strongly negative alpha
    [0.05] * 8 + [-0.05] * 8 + [0.0, 0.001, -15.0, 2e6, 0.4, 14.0, 1.0, 1.0],
    # Reflexed camber line, transitional Re
    [
        *_cambered_upper,
        -0.10,
        -0.05,
        0.00,
        0.05,
        0.10,
        0.10,
        -0.05,
        -0.10,
        0.10,
        0.002,
        8.0,
        8e4,
        0.1,
        9.0,
        1.0,
        1.0,
    ],
    # Far out-of-distribution: post-stall
    _cambered_upper + _cambered_lower + [0.15, 0.002, 90.0, 1e6, 0.6, 9.0, 1.0, 1.0],
    # Far out-of-distribution: reversed flow and low Re
    _cambered_upper + _cambered_lower + [0.15, 0.002, -180.0, 1e3, 0.0, 9.0, 1.0, 1.0],
    # Very high Re, forced trips near LE on both surfaces
    _cambered_upper + _cambered_lower + [0.15, 0.002, 3.0, 1e9, 0.7, 9.0, 0.05, 0.05],
]


def evaluate_case(case: list, model_size: ModelSize) -> dict[str, np.ndarray]:
    """Run one battery case and return its canonical output leaves."""
    aero = nf.get_aero_from_kulfan_parameters(
        kulfan_parameters=dict(
            upper_weights=np.array(case[0:8]),
            lower_weights=np.array(case[8:16]),
            leading_edge_weight=case[16],
            TE_thickness=case[17],
        ),
        alpha=case[18],
        Re=case[19],
        mach=case[20],
        n_crit=case[21],
        xtr_upper=case[22],
        xtr_lower=case[23],
        model_size=model_size,
        include_boundary_layer=True,
    )
    return {
        ".".join(field.key_path): np.asarray(_spec.get_key_path(aero, field.key_path)[0])
        for field in _spec.SCHEMA.outputs
    }


if __name__ == "__main__":
    fixture = {
        "inputs": np.array(CASES, dtype=np.float64),
    }
    for model_size in MODEL_SIZES:
        cases = [evaluate_case(case, model_size) for case in CASES]
        for field in _spec.SCHEMA.outputs:
            key_path = ".".join(field.key_path)
            fixture[f"outputs/{model_size}/{key_path}"] = np.stack(
                [outputs[key_path] for outputs in cases]
            )
        print(f"{model_size}: {len(cases)} cases")

    np.savez_compressed(FIXTURE_PATH, **fixture)
    print(f"Wrote {FIXTURE_PATH}")
