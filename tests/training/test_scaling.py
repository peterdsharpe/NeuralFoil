"""Tests for canonical physical-tree to latent-tensor scaling."""

import numpy as np
import polars as pl

from neuralfoil import _core, _spec
from tests.fixtures.common import random_row
from training.training_data import scaling
from training.training_data.schema import MODEL_INPUT_SCHEMA, MODEL_OUTPUT_SCHEMA


def _frame(rng: np.random.Generator, n_rows: int) -> pl.DataFrame:
    return pl.from_dicts(
        [random_row(rng) for _ in range(n_rows)],
        schema={"inputs": MODEL_INPUT_SCHEMA, "outputs": MODEL_OUTPUT_SCHEMA},
    )


def _scale_inputs(frame: pl.DataFrame) -> np.ndarray:
    return scaling.encode_input_tree(scaling.extract_tree(frame, "inputs", _spec.SCHEMA.inputs))


def test_scale_inputs_follows_the_model_spec():
    frame = _frame(np.random.default_rng(0), 5)
    scaled = _scale_inputs(frame)
    mach = frame["inputs"].struct.field("mach").to_numpy()

    assert scaled.shape == (len(frame), _spec.N_INPUTS)
    np.testing.assert_array_equal(scaled[:, _spec.INPUT_SLICES[("mach",)].start], mach)


def test_polars_scaling_matches_numpy_core():
    """Training extraction and inference transforms produce identical latent values."""
    frame = _frame(np.random.default_rng(1), 13)
    inputs = scaling.extract_tree(frame, "inputs", _spec.SCHEMA.inputs)
    outputs = scaling.extract_tree(frame, "outputs", _spec.SCHEMA.outputs)
    kulfan = inputs["kulfan_parameters"]

    expected_inputs = np.stack(
        _core.encode_inputs(
            kulfan_parameters={
                "upper_weights": [
                    kulfan["upper_weights"][:, i] for i in range(_spec.N_WEIGHTS_PER_SIDE)
                ],
                "lower_weights": [
                    kulfan["lower_weights"][:, i] for i in range(_spec.N_WEIGHTS_PER_SIDE)
                ],
                "leading_edge_weight": kulfan["leading_edge_weight"],
                "TE_thickness": kulfan["TE_thickness"],
            },
            alpha=inputs["alpha"],
            Re=inputs["Re"],
            mach=inputs["mach"],
            n_crit=inputs["n_crit"],
            xtr_upper=inputs["xtr_upper"],
            xtr_lower=inputs["xtr_lower"],
        ),
        axis=-1,
    )
    np.testing.assert_allclose(_scale_inputs(frame), expected_inputs, rtol=1e-12)

    expected_outputs = np.stack(
        _core.encode_outputs(outputs, Re=inputs["Re"]),
        axis=-1,
    )
    np.testing.assert_allclose(
        scaling.encode_output_tree(outputs, Re=inputs["Re"]), expected_outputs, rtol=1e-12
    )
