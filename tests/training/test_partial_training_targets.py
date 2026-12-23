"""Tests for independently supervised, nullable training targets."""

import numpy as np
import polars as pl
import torch

from neuralfoil import _spec
from training import dataset, train
from training.training_data import generate_cylinder_data as cylinder
from training.training_data import scaling
from training.training_data.schema import MODEL_INPUT_SCHEMA, MODEL_OUTPUT_SCHEMA

MODEL_SCHEMA = {"inputs": MODEL_INPUT_SCHEMA, "outputs": MODEL_OUTPUT_SCHEMA}


def _frame(row: dict) -> pl.DataFrame:
    return pl.from_dicts([row], schema=MODEL_SCHEMA)


def _cleaned(row: dict) -> dict:
    frame = _frame(row)
    return dataset.nullify_unphysical(scaling.extract_tree(frame, "outputs", _spec.SCHEMA.outputs))


def test_cylinder_keeps_available_coefficients_only():
    row = cylinder.make_row(np.random.default_rng(0))
    actual = _cleaned(row)

    assert np.isnan(actual["analysis_confidence"][0])
    assert actual["CL"][0] == 0
    assert actual["CD"][0] > 0
    # The moment about the quarter chord of a drag that acts at the center.
    np.testing.assert_allclose(
        actual["CM"][0],
        -0.25 * actual["CD"][0] * np.sin(np.deg2rad(row["inputs"]["alpha"])),
        rtol=1e-5,
    )
    assert np.isnan(actual["transition"]["upper"][0])
    assert np.isnan(actual["transition"]["lower"][0])
    for side in ("upper", "lower"):
        for quantity in ("theta", "H", "ue_over_vinf"):
            assert np.isnan(actual["boundary_layer"][side][quantity]).all()

    Re = scaling.extract_tree(_frame(row), "inputs", _spec.SCHEMA.inputs)["Re"]
    targets = scaling.encode_output_tree(actual, Re=Re)[0]
    confidence = _spec.OUTPUT_SLICES[("analysis_confidence",)].start
    coefficient_slice = slice(_spec.OUTPUT_SLICES[("CL",)].start, _spec.OUTPUT_SLICES[("CM",)].stop)
    transition_start = _spec.OUTPUT_SLICES[("transition", "upper")].start
    assert np.isnan(targets[confidence])
    assert np.isfinite(targets[coefficient_slice]).all()
    assert np.isnan(targets[transition_start:]).all()


def test_invalid_targets_are_nullified_independently():
    rng = np.random.default_rng(1)
    row = cylinder.make_row(rng)
    outputs = row["outputs"]
    outputs["analysis_confidence"] = 1.0
    outputs["transition"].update(upper=0.4, lower=0.6)
    for side in ("upper", "lower"):
        outputs["boundary_layer"][side].update(
            theta=np.full(_spec.N_BL_POINTS, 1e-3),
            H=np.full(_spec.N_BL_POINTS, 2.0),
            ue_over_vinf=np.ones(_spec.N_BL_POINTS),
        )

    outputs["boundary_layer"]["upper"]["H"][0] = 0.9
    cleaned = _cleaned(row)
    assert cleaned["analysis_confidence"][0] == 1.0
    assert np.isnan(cleaned["boundary_layer"]["upper"]["H"][0, 0])
    assert np.isfinite(cleaned["boundary_layer"]["upper"]["H"][0, 1:]).all()
    for field in _spec.SCHEMA.outputs:
        if field.key_path != ("boundary_layer", "upper", "H"):
            assert np.isfinite(_spec.get_key_path(cleaned, field.key_path)).all()


def test_missing_confidence_has_zero_loss_and_gradient():
    predictions = torch.zeros((3, _spec.N_OUTPUTS), requires_grad=True)
    targets = torch.full_like(predictions, torch.nan)
    confidence = _spec.OUTPUT_SLICES[("analysis_confidence",)].start
    targets[0, confidence] = 1.0
    targets[2, confidence] = 0.0
    weights = torch.zeros(_spec.N_OUTPUTS)
    weights[confidence] = 1.0

    loss = train.loss_function(predictions, targets, weights)
    expected = torch.nn.functional.binary_cross_entropy_with_logits(
        predictions[[0, 2], confidence], targets[[0, 2], confidence]
    )
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert predictions.grad[1, confidence] == 0
    assert predictions.grad[0, confidence] != 0
    assert predictions.grad[2, confidence] != 0
    predictions.grad[:, confidence] = 0
    assert torch.count_nonzero(predictions.grad) == 0


def test_all_missing_targets_produce_zero_loss_and_gradient():
    predictions = torch.randn((2, _spec.N_OUTPUTS), requires_grad=True)
    targets = torch.full_like(predictions, torch.nan)
    loss = train.loss_function(predictions, targets, torch.ones(_spec.N_OUTPUTS))
    torch.testing.assert_close(loss, torch.zeros_like(loss))
    loss.backward()
    assert torch.count_nonzero(predictions.grad) == 0
