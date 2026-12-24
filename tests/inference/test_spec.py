"""Structural tests for the latent-space contract."""

import numpy as np
import pytest

from neuralfoil import _core, _spec


def test_column_counts_and_uniqueness():
    assert _spec.N_INPUTS == 26
    assert _spec.N_OUTPUTS == 6 + 6 * _spec.N_BL_POINTS
    for fields in (_spec.SCHEMA.inputs, _spec.SCHEMA.outputs):
        key_paths = [field.key_path for field in fields]
        assert len(key_paths) == len(set(key_paths))
        assert all(field.flip_key_path in key_paths for field in fields)
        assert all(sign in (-1, 1) for field in fields for sign in field.flip_signs)
    assert ("mach",) in {field.key_path for field in _spec.SCHEMA.inputs}
    assert not any(
        key_path[-1].rsplit("_", 1)[-1].isdigit()
        for fields in (_spec.SCHEMA.inputs, _spec.SCHEMA.outputs)
        for key_path in (field.key_path for field in fields)
    )


def test_tree_from_key_paths_nests_leaves_without_exploding_arrays():
    profile = np.arange(_spec.N_BL_POINTS)
    tree = _spec.tree_from_key_paths(
        {
            ("boundary_layer", "upper", "theta"): profile,
            ("boundary_layer", "lower", "theta"): profile + 1,
        }
    )
    assert set(tree["boundary_layer"]) == {"upper", "lower"}
    np.testing.assert_array_equal(tree["boundary_layer"]["upper"]["theta"], profile)


@pytest.mark.parametrize(
    "values",
    [
        {("a",): 1, ("a", "b"): 2},  # a leaf shadowed by a branch of the same name
        {("a", "b"): 1, ("a", "b", "c"): 2},  # the same, one level down
    ],
    ids=["leaf-then-branch", "nested-leaf-then-branch"],
)
def test_tree_from_key_paths_rejects_prefix_collisions(values):
    with pytest.raises(ValueError, match="collision"):
        _spec.tree_from_key_paths(values)


@pytest.mark.parametrize(
    "matrix", [_spec.INPUT_FLIP_MATRIX, _spec.OUTPUT_FLIP_MATRIX], ids=["input", "output"]
)
def test_flip_is_a_signed_permutation_involution(matrix):
    np.testing.assert_array_equal(matrix @ matrix, np.eye(len(matrix)))
    assert np.all(np.sum(np.abs(matrix), axis=0) == 1)
    assert np.all(np.sum(np.abs(matrix), axis=1) == 1)


def test_mach_is_even_under_airfoil_flip():
    i = _spec.INPUT_SLICES[("mach",)].start
    assert _spec.INPUT_FLIP_MATRIX[i, i] == 1


def test_fused_evaluation_clips_each_transition(monkeypatch):
    upper = _spec.OUTPUT_SLICES[("transition", "upper")].start
    lower = _spec.OUTPUT_SLICES[("transition", "lower")].start
    cd = _spec.OUTPUT_SLICES[("CD",)].start

    # The output layer is the identity, so these activations are the outputs of the two branches.
    branch_outputs = np.zeros((1, 2, _spec.N_OUTPUTS))
    branch_outputs[0, 0, [upper, lower, cd]] = [2.0, -1.0, 2.0]
    branch_outputs[0, 1, [upper, lower, cd]] = [-1.0, 2.0, 2.0]
    monkeypatch.setattr(_core, "hidden_layers", lambda *args, **kwargs: branch_outputs)

    actual = _core.evaluate_fused(
        np.zeros((1, _spec.N_INPUTS)),
        layer_weights_and_biases=[(np.eye(_spec.N_OUTPUTS), np.zeros(_spec.N_OUTPUTS))],
        input_distribution={
            "mean_inputs_scaled": np.zeros(_spec.N_INPUTS),
            "input_whitener_scaled": np.eye(_spec.N_INPUTS),
        },
    )

    np.testing.assert_array_equal(actual[0, [upper, lower, cd]], [1.0, 0.0, 2.0])
