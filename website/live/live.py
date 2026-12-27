"""Write what the live airfoil on the front page needs, from the installed NeuralFoil.

live.json        for the visitor: the network, its constants, and some airfoils
live-test.json   for test.mjs: random cases with NeuralFoil's results
"""

import base64
import json
from pathlib import Path

import numpy as np

import neuralfoil as nf
from neuralfoil import _core, _spec
from neuralfoil._geometry import fit_kulfan_parameters
from neuralfoil.main import _find_airfoil, _load_model

MODEL_SIZE = "medium"
AIRFOILS = {  # Name in NeuralFoil: name for the visitor
    "naca0012": "NACA 0012, symmetric",
    "naca4412": "NACA 4412, the classic",
    "clarky": "Clark Y, light airplanes",
    "e387": "Eppler 387, model gliders",
    "sd7037": "SD7037, model gliders",
    "ag24": "AG24, thin and light",
    "dae11": "DAE-11, human-powered",
    "fx63137": "FX 63-137, slow flight",
    "s1223": "S1223, high lift",
    "rae2822": "RAE 2822, transonic",
}
FOLDER = Path(__file__).parent


def encode(arrays, dtype):
    data = np.concatenate([np.ravel(array) for array in arrays]).astype(dtype)
    return base64.b64encode(data.tobytes()).decode()


def encode_layer(weight, bias):
    """Store the weights as 16-bit integers with one scale for each column: half the size of floats."""
    scale = np.abs(weight).max(axis=0) / 32767
    return {
        "weight": encode([np.round(weight / scale)], "<i2"),
        "scale": encode([scale], "<f4"),
        "bias": encode([bias], "<f4"),
    }


def write(name, content):
    (FOLDER / name).write_text(json.dumps(content, separators=(",", ":")))


def kulfan_list(kulfan):
    """All 18 numbers in one list: upper weights, lower weights, leading edge, trailing edge."""
    keys = ("upper_weights", "lower_weights", "leading_edge_weight", "TE_thickness")
    return np.concatenate([np.ravel(kulfan[key]) for key in keys])


def kulfan_parameters(numbers):
    return {
        "upper_weights": numbers[:8],
        "lower_weights": numbers[8:16],
        "leading_edge_weight": numbers[16],
        "TE_thickness": numbers[17],
    }


# The network
model = _load_model(MODEL_SIZE)
distribution = model.distribution
airfoils = {}
for name, title in AIRFOILS.items():
    kulfan, placement = fit_kulfan_parameters(_find_airfoil(name).coordinates)
    airfoils[name] = {
        "title": title,
        "kulfan": np.round(kulfan_list(kulfan), 5).tolist(),
        "tilt": round(float(placement.incidence), 3),  # Angle of the chord line for alpha = 0
    }
write(
    "live.json",
    {
        "version": nf.__version__,
        "modelSize": MODEL_SIZE,
        "layers": [encode_layer(weight, bias) for weight, bias in model.layers],
        "mean": encode([distribution["mean_inputs_scaled"]], "<f4"),
        "whitener": encode([distribution["input_whitener_scaled"]], "<f4"),
        "thetaFloor": model.theta_denominator_floor,
        "inputFlip": [_spec.INPUT_FLIP.indices.tolist(), _spec.INPUT_FLIP.signs.tolist()],
        "outputFlip": [_spec.OUTPUT_FLIP.indices.tolist(), _spec.OUTPUT_FLIP.signs.tolist()],
        "spec": {key: value for key, value in vars(_spec).items() if isinstance(value, float)}
        | {
            key: getattr(_core, key)
            for key in ("LIMIT_WIDTH", "CROSSING_TOLERANCE", "CROSSING_ONSET", "CROSSING_SCALE")
        }
        | {"CROSSING_X_POINTS": _core.CROSSING_X_POINTS.tolist()},
        "airfoils": airfoils,
    },
)

# The test cases: airfoils of the page, some of them deformed, in all conditions it can show and more
random = np.random.default_rng(0)
n = 200
shapes = np.array([airfoil["kulfan"] for airfoil in airfoils.values()])
kulfan = shapes[random.integers(len(shapes), size=n)] * random.uniform(0.7, 1.3, (n, 18))
kulfan[:20] = np.resize(shapes, (20, 18))
kulfan[20:30] = shapes  # With sides that cross only at the nose, in front of the boundary layer
kulfan[20:30, 0], kulfan[20:30, 1] = shapes[:, 8] - 0.1, shapes[:, 1] + 0.6
conditions = {
    "alpha": random.uniform(-10, 20, n),
    "Re": 10 ** random.uniform(4, 7, n),
    "mach": np.where(random.random(n) < 0.5, 0, random.uniform(0, 0.9, n)),
    "n_crit": np.where(random.random(n) < 0.5, 9, random.uniform(4, 14, n)),
    "xtr_upper": np.where(random.random(n) < 0.5, 1, random.random(n)),
    "xtr_lower": np.where(random.random(n) < 0.5, 1, random.random(n)),
}
aero = nf.get_aero_from_kulfan_parameters(
    kulfan_parameters(kulfan.T), **conditions, model_size=MODEL_SIZE, include_boundary_layer=True
)
results = {
    "confidence": aero["analysis_confidence"],
    "CL": aero["CL"],
    "CD": aero["CD"],
    "CM": aero["CM"],
    "transition": np.stack([aero["transition"][side] for side in ("upper", "lower")], -1),
    **{
        key: np.stack([aero["boundary_layer"][side][key] for side in ("upper", "lower")], 1)
        for key in ("theta", "H", "ue_over_vinf")
    },
}
by_name = [
    nf.get_aero_from_airfoil(name, alpha=5, Re=1e6, model_size=MODEL_SIZE) for name in AIRFOILS
]
write(
    "live-test.json",
    {
        "kulfan": kulfan.tolist(),
        "conditions": {key: values.tolist() for key, values in conditions.items()},
        "results": {key: np.asarray(values).tolist() for key, values in results.items()},
        "byName": {n: [a["CL"], a["CD"]] for n, a in zip(AIRFOILS, by_name, strict=True)},
    },
)
