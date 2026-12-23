"""
Tests of the physics invariants that NeuralFoil's architecture structurally
guarantees, plus the basic output contract.

The alpha-flip symmetry embedding (evaluating the network on both the airfoil
and its flipped image, then fusing) makes certain identities hold to machine
precision by construction, not just approximately. These tests would catch any
regression in the flip bookkeeping in _spec.py and _artifact.py.
"""

import numpy as np
import pytest

import neuralfoil as nf
from neuralfoil import _backend_numpy, _spec
from tests.fixtures.common import CAMBERED_KULFAN


def mirror_kulfan(kulfan: dict) -> dict:
    """Returns the Kulfan parameters of the airfoil mirrored about the chordline."""
    return dict(
        upper_weights=-kulfan["lower_weights"],
        lower_weights=-kulfan["upper_weights"],
        leading_edge_weight=-kulfan["leading_edge_weight"],
        TE_thickness=kulfan["TE_thickness"],
    )


def test_symmetric_airfoil_at_zero_alpha_is_exactly_zero():
    """A symmetric airfoil at alpha=0 must give exactly CL = CM = 0."""
    w = np.array([0.15, 0.20, 0.15, 0.20, 0.15, 0.20, 0.15, 0.15])
    symmetric_kulfan = dict(
        upper_weights=w,
        lower_weights=-w,
        leading_edge_weight=0.0,
        TE_thickness=0.002,
    )
    for model_size in ["medium", "xlarge"]:
        aero = nf.get_aero_from_kulfan_parameters(
            symmetric_kulfan, alpha=0.0, Re=1e6, model_size=model_size
        )
        assert abs(float(aero["CL"][0])) < 1e-14
        assert abs(float(aero["CM"][0])) < 1e-14
        assert float(aero["transition"]["upper"][0]) == pytest.approx(
            float(aero["transition"]["lower"][0]), abs=1e-14
        )


def test_mirror_identity():
    """
    Evaluating the mirrored airfoil at -alpha must be exactly equal-and-opposite:
    odd outputs (CL, CM) flip sign, even outputs (CD, confidence) are unchanged,
    and upper/lower-surface quantities swap.
    """
    alpha = np.linspace(-8, 12, 5)
    kwargs = dict(Re=5e5, mach=0.3, n_crit=8.0, model_size="large", include_boundary_layer=True)

    aero = nf.get_aero_from_kulfan_parameters(
        CAMBERED_KULFAN, alpha=alpha, xtr_upper=0.7, xtr_lower=0.4, **kwargs
    )
    aero_mirror = nf.get_aero_from_kulfan_parameters(
        mirror_kulfan(CAMBERED_KULFAN), alpha=-alpha, xtr_upper=0.4, xtr_lower=0.7, **kwargs
    )

    tol = dict(rtol=0, atol=1e-12)
    np.testing.assert_allclose(aero_mirror["CL"], -aero["CL"], **tol)
    np.testing.assert_allclose(aero_mirror["CM"], -aero["CM"], **tol)
    np.testing.assert_allclose(aero_mirror["CD"], aero["CD"], **tol)
    np.testing.assert_allclose(
        aero_mirror["analysis_confidence"], aero["analysis_confidence"], **tol
    )
    np.testing.assert_allclose(
        aero_mirror["transition"]["upper"], aero["transition"]["lower"], **tol
    )
    np.testing.assert_allclose(
        aero_mirror["transition"]["lower"], aero["transition"]["upper"], **tol
    )

    for quantity in ("theta", "H"):
        np.testing.assert_allclose(
            aero_mirror["boundary_layer"]["upper"][quantity],
            aero["boundary_layer"]["lower"][quantity],
            **tol,
        )
    np.testing.assert_allclose(
        aero_mirror["boundary_layer"]["upper"]["ue_over_vinf"],
        -aero["boundary_layer"]["lower"]["ue_over_vinf"],
        **tol,
    )


def test_output_contract():
    """All advertised keys present, with values in their guaranteed ranges."""
    aero = nf.get_aero_from_kulfan_parameters(
        CAMBERED_KULFAN, alpha=3.0, Re=1e6, model_size="large", include_boundary_layer=True
    )

    assert set(aero) == {
        "analysis_confidence",
        "CL",
        "CD",
        "CM",
        "transition",
        "boundary_layer",
    }
    assert set(aero["transition"]) == {"upper", "lower"}
    assert set(aero["boundary_layer"]) == {"upper", "lower"}
    for side in ("upper", "lower"):
        assert set(aero["boundary_layer"][side]) == {"theta", "H", "ue_over_vinf"}

    for field in _spec.SCHEMA.outputs:
        value = _spec.get_key_path(aero, field.key_path)
        assert np.all(np.isfinite(value)), field.key_path
        assert value.shape == ((1, *field.shape) if field.shape else (1,))
    assert 0 <= float(aero["analysis_confidence"][0]) <= 1
    assert float(aero["CD"][0]) > 0
    assert 0 <= float(aero["transition"]["upper"][0]) <= 1
    assert 0 <= float(aero["transition"]["lower"][0]) <= 1
    for side in ("upper", "lower"):
        assert np.all(aero["boundary_layer"][side]["theta"] > 0)
        assert np.all(aero["boundary_layer"][side]["H"] > 1)


def test_vectorized_matches_scalar_loop():
    """A vectorized batch must give the same answers as running cases one at a time."""
    alphas = np.array([-10.0, -2.0, 3.0, 8.0, 15.0])
    Res = np.array([5e4, 2e5, 1e6, 5e6, 2e7])
    machs = np.linspace(0, 0.6, len(alphas))

    aero_batch = nf.get_aero_from_kulfan_parameters(
        CAMBERED_KULFAN,
        alpha=alphas,
        Re=Res,
        mach=machs,
        model_size="medium",
        include_boundary_layer=True,
    )
    for i, (alpha, Re, mach) in enumerate(zip(alphas, Res, machs, strict=True)):
        aero_single = nf.get_aero_from_kulfan_parameters(
            CAMBERED_KULFAN,
            alpha=alpha,
            Re=Re,
            mach=mach,
            model_size="medium",
            include_boundary_layer=True,
        )
        for field in _spec.SCHEMA.outputs:
            np.testing.assert_allclose(
                _spec.get_key_path(aero_batch, field.key_path)[i],
                _spec.get_key_path(aero_single, field.key_path)[0],
                rtol=1e-9,
                atol=1e-12,
            )


def test_blocked_evaluation_matches_separate_calls():
    """Large batches are evaluated in blocks; the split must not show in the results."""
    n_cases = 2 * _backend_numpy._BLOCK_SIZE + 1
    alpha = np.linspace(-10, 15, n_cases)
    kwargs = dict(Re=1e6, model_size="xsmall", include_boundary_layer=True)
    batch = nf.get_aero_from_kulfan_parameters(CAMBERED_KULFAN, alpha=alpha, **kwargs)
    parts = [
        nf.get_aero_from_kulfan_parameters(CAMBERED_KULFAN, alpha=part, **kwargs)
        for part in np.array_split(alpha, 7)
    ]
    for field in _spec.SCHEMA.outputs:
        np.testing.assert_allclose(
            _spec.get_key_path(batch, field.key_path),
            np.concatenate([_spec.get_key_path(part, field.key_path) for part in parts]),
            rtol=1e-12,
            atol=1e-14,
        )


def test_empty_batch():
    aero = nf.get_aero_from_kulfan_parameters(
        CAMBERED_KULFAN, alpha=np.array([]), Re=1e6, model_size="xsmall"
    )
    assert aero["CL"].shape == (0,)


def test_bl_x_points_contract():
    """The exported BL sensor locations: N points, strictly increasing, within (0, 1)."""
    x = nf.bl_x_points
    assert len(x) == _spec.N_BL_POINTS
    assert np.all(np.diff(x) > 0)
    assert np.all((x > 0) & (x < 1))
