"""Test CasADi values and derivatives against the NumPy path."""

import casadi
import numpy as np
import pytest

import neuralfoil as nf
from neuralfoil import _spec
from tests.fixtures.common import CAMBERED_KULFAN as KULFAN

MODEL_SIZE = "medium"
RE = 1e6
ALPHAS = np.linspace(-30.0, 30.0, 13)


def _aero(alpha, *, include_boundary_layer=True):
    return nf.get_aero_from_kulfan_parameters(
        KULFAN,
        alpha=alpha,
        Re=RE,
        model_size=MODEL_SIZE,
        include_boundary_layer=include_boundary_layer,
    )


@pytest.mark.parametrize("include_boundary_layer", [True, False])
def test_symbolic_evaluation_matches_numpy(include_boundary_layer):
    alpha = casadi.MX.sym("alpha", len(ALPHAS))
    symbolic = _aero(alpha, include_boundary_layer=include_boundary_layer)
    fields = _spec.SCHEMA.outputs if include_boundary_layer else _spec.SCALAR_OUTPUT_FIELDS
    key_paths = [field.key_path for field in fields]
    graph = casadi.Function(
        "aero", [alpha], [_spec.get_key_path(symbolic, path) for path in key_paths]
    )

    numeric = _aero(ALPHAS, include_boundary_layer=include_boundary_layer)
    for key_path, value in zip(key_paths, graph(casadi.DM(ALPHAS)), strict=True):
        np.testing.assert_allclose(
            np.asarray(value).reshape(len(ALPHAS), -1),
            np.reshape(_spec.get_key_path(numeric, key_path), (len(ALPHAS), -1)),
            rtol=1e-10,
            atol=1e-12,
            err_msg=".".join(key_path),
        )


def test_boundary_layer_costs_nothing_until_it_is_read():
    """AeroSandbox asks for the boundary layer, and then uses a third of it at most."""
    alpha = casadi.MX.sym("alpha", len(ALPHAS))
    with_layer, without_layer = (
        casadi.Function("CD", [alpha], [_aero(alpha, include_boundary_layer=include)["CD"]])
        for include in (True, False)
    )
    assert with_layer.n_instructions() == without_layer.n_instructions()
    assert with_layer.sz_w() == without_layer.sz_w()


@pytest.mark.parametrize("symbol", [casadi.MX, casadi.SX], ids=["MX", "SX"])
def test_symbolic_weights_of_several_airfoils_match_numpy(symbol):
    """CasADi indexes matrices linearly, so ``weights[i]`` is an element and not a row."""
    scales = np.array([1.0, 0.8, 1.2])
    upper, lower = (np.outer(KULFAN[key], scales) for key in ("upper_weights", "lower_weights"))
    conditions = dict(alpha=3.0, Re=RE, mach=0.3, model_size="xsmall")
    upper_symbol, lower_symbol = symbol.sym("upper", 8, 3), symbol.sym("lower", 8, 3)
    graph = casadi.Function(
        "CL",
        [upper_symbol, lower_symbol],
        [
            nf.get_aero_from_kulfan_parameters(
                KULFAN | dict(upper_weights=upper_symbol, lower_weights=lower_symbol),
                **conditions,
            )["CL"]
        ],
    )
    numeric = nf.get_aero_from_kulfan_parameters(
        KULFAN | dict(upper_weights=upper, lower_weights=lower), **conditions
    )
    np.testing.assert_allclose(
        np.asarray(graph(upper, lower)).reshape(-1), numeric["CL"], rtol=1e-10
    )


@pytest.mark.parametrize(
    "arrange", [lambda w: [w[i] for i in range(8)], lambda w: w.T], ids=["list", "row"]
)
def test_symbolic_weights_of_one_airfoil_match_numpy(arrange):
    weights = casadi.MX.sym("weights", 8)
    symbolic = nf.get_aero_from_kulfan_parameters(
        KULFAN | dict(upper_weights=arrange(weights)),
        alpha=3.0,
        Re=RE,
        model_size="xsmall",
    )
    numeric = nf.get_aero_from_kulfan_parameters(KULFAN, alpha=3.0, Re=RE, model_size="xsmall")
    CL = casadi.Function("CL", [weights], [symbolic["CL"]])(KULFAN["upper_weights"])
    np.testing.assert_allclose(float(CL), numeric["CL"], rtol=1e-10)


@pytest.mark.parametrize("key_path", [("CL",), ("CD",), ("CM",)], ids=lambda p: p[0])
@pytest.mark.parametrize("alpha_0", [-5.0, 2.0, 8.0])
def test_symbolic_gradients_match_finite_differences(key_path, alpha_0):
    alpha = casadi.MX.sym("alpha")
    value = _spec.get_key_path(_aero(alpha), key_path)
    derivative = casadi.Function("d", [alpha], [casadi.jacobian(value, alpha)])

    step = 1e-5
    forward = _spec.get_key_path(_aero(alpha_0 + step), key_path)
    backward = _spec.get_key_path(_aero(alpha_0 - step), key_path)
    finite_difference = (forward - backward) / (2 * step)

    np.testing.assert_allclose(float(derivative(alpha_0)), finite_difference, rtol=1e-4, atol=1e-9)
