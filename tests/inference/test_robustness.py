"""Test out-of-distribution behavior and malformed inputs."""

import casadi as ca
import numpy as np
import pytest

import neuralfoil as nf
from neuralfoil import _spec
from tests.fixtures.common import CAMBERED_KULFAN as KULFAN


@pytest.mark.parametrize("alpha", [-180.0, -90.0, 90.0, 180.0])
@pytest.mark.parametrize("Re", [1e2, 1e10])
def test_always_returns_an_answer(alpha, Re):
    aero = nf.get_aero_from_kulfan_parameters(
        KULFAN, alpha=alpha, Re=Re, mach=1.2, model_size="large", include_boundary_layer=True
    )
    for field in _spec.SCHEMA.outputs:
        assert np.all(np.isfinite(_spec.get_key_path(aero, field.key_path))), field.key_path
    assert 0 <= aero["analysis_confidence"] <= 1
    assert aero["CD"] > 0


def test_mx_reverse_derivatives_are_finite_outside_training_distribution():
    """A saturated confidence sigmoid must not contaminate MX reverse mode."""
    alpha = ca.MX.sym("alpha", 8)
    alpha_values = np.array([0.0, 4.0, 10.0, 15.0, -10.0, -60.0, -120.0, -153.564])
    cd = nf.get_aero_from_kulfan_parameters(KULFAN, alpha=alpha, Re=1.4e6, model_size="medium")[
        "CD"
    ]
    value = ca.Function("value", [alpha], [cd])(alpha_values)
    reverse = ca.Function("reverse", [alpha], [ca.jacobian(ca.sum1(cd), alpha)])(alpha_values)

    assert np.all(np.isfinite(np.asarray(value)))
    assert np.all(np.isfinite(np.asarray(reverse)))


def test_invalid_model_size_raises():
    with pytest.raises(ValueError, match="model_size"):
        nf.get_aero_from_kulfan_parameters(KULFAN, alpha=5.0, Re=1e6, model_size="gigantic")


@pytest.mark.parametrize("model_size", nf.MODEL_SIZES)
@pytest.mark.parametrize(
    "key, value, limit",
    [
        ("TE_thickness", -0.001, 0.0),
        ("n_crit", -5.0, 0.0),
        ("xtr_upper", 2.0, 1.0),
        ("xtr_lower", -0.5, 0.0),
    ],
)
def test_values_beyond_physical_limits_count_as_the_limit(model_size, key, value, limit):
    """A forced transition behind the trailing edge is none, for example."""

    def drag(x):
        conditions = {"alpha": 3.0, "Re": 1e6, "model_size": model_size}
        kulfan_parameters = KULFAN
        if key in KULFAN:
            kulfan_parameters = KULFAN | {key: x}
        else:
            conditions[key] = x
        return nf.get_aero_from_kulfan_parameters(kulfan_parameters, **conditions)["CD"]

    assert drag(value) == drag(limit)
    # At the limit itself, the derivative is that toward the valid side.
    inside = limit + (1e-9 if limit == 0 else -1e-9)
    slope = np.imag(drag(np.array(limit + 1e-30j))) / 1e-30
    np.testing.assert_allclose(slope, (drag(inside) - drag(limit)) / (inside - limit), rtol=1e-2)


@pytest.mark.parametrize("model_size", nf.MODEL_SIZES)
def test_confidence_falls_beyond_the_mach_numbers_of_the_training_data(model_size):
    mach, alpha = np.array([0.0, 0.7, 1.2, 2.0, 3.0]), np.linspace(-10, 10, 11)[:, None, None]
    aero = nf.get_aero_from_airfoil(
        ["naca2412", "atr72sm", "e387"], alpha, Re=1e5, mach=mach[:, None], model_size=model_size
    )
    assert np.all(aero["analysis_confidence"][5, 0] > 0.8)
    assert np.all(aero["analysis_confidence"][:, 2:] < 0.02)


def test_mismatched_vector_lengths_raise():
    with pytest.raises(ValueError, match="broadcast"):
        nf.get_aero_from_kulfan_parameters(KULFAN, alpha=np.linspace(0, 5, 3), Re=np.full(4, 1e6))


@pytest.mark.parametrize("n_weights", [7, 12])
def test_wrong_kulfan_weight_count_raises(n_weights):
    bad_kulfan = dict(
        upper_weights=np.full(n_weights, 0.2),
        lower_weights=np.full(n_weights, -0.1),
        leading_edge_weight=0.15,
        TE_thickness=0.002,
    )
    with pytest.raises(ValueError, match=f"{_spec.N_WEIGHTS_PER_SIDE} CST weights per side"):
        nf.get_aero_from_kulfan_parameters(bad_kulfan, alpha=5.0, Re=1e6)


def test_inputs_broadcast():
    """Each entry of a table of angles and Reynolds numbers equals the result for its case."""
    alpha, Re = np.array([[-5.0], [3.0], [12.0]]), np.array([1e5, 1e6])
    options = {"mach": 0.2, "include_boundary_layer": True}
    table = nf.get_aero_from_airfoil("e387", alpha=alpha, Re=Re, **options)
    for i, j in np.ndindex(3, 2):
        case = nf.get_aero_from_airfoil("e387", alpha=alpha[i, 0], Re=Re[j], **options)
        np.testing.assert_allclose(table["CM"][i, j], case["CM"], rtol=1e-9)
        profiles, profile = (x["boundary_layer"]["lower"]["theta"] for x in (table, case))
        np.testing.assert_allclose(profiles[i, j], profile, rtol=1e-9)


@pytest.mark.parametrize(
    "alpha",
    [ca.MX.sym("x", 2, 3), [ca.MX.sym("x", 3)] * 2, [[ca.MX.sym("x")]]],
    ids=["symbolic matrix", "list of symbolic vectors", "nested list"],
)
def test_symbolic_inputs_with_two_dimensions_raise(alpha):
    with pytest.raises(ValueError, match="one value per case"):
        nf.get_aero_from_kulfan_parameters(KULFAN, alpha=alpha, Re=1e6)
