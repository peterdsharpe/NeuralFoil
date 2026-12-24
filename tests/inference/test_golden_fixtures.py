"""Compare every model size and output against the golden fixture."""

from pathlib import Path

import numpy as np
import pytest

from neuralfoil import _spec
from tests.fixtures.generate import MODEL_SIZES, evaluate_case

FIXTURE_PATH = Path(__file__).parents[1] / "fixtures" / "golden.npz"


@pytest.fixture(scope="module")
def fixture():
    return dict(np.load(FIXTURE_PATH))


@pytest.mark.parametrize("model_size", MODEL_SIZES)
def test_against_golden_fixture(fixture, model_size):
    inputs = fixture["inputs"]

    for i, case in enumerate(inputs):
        actual = evaluate_case(list(case), model_size)
        for field in _spec.SCHEMA.outputs:
            key_path = ".".join(field.key_path)
            np.testing.assert_allclose(
                actual[key_path],
                fixture[f"outputs/{model_size}/{key_path}"][i],
                rtol=1e-6,
                atol=1e-12,
                err_msg=f"{model_size}, case {i}, output {key_path}",
            )
