"""Test CasADi values and derivatives against the NumPy path."""

import aerosandbox as asb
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


def test_as_many_cases_as_stations_match_numpy():
    """
    With as many cases as the boundary layer has stations, columns of cases and rows of stations
    could broadcast against each other. CasADi's matrices stay CasADi's, from any AeroSandbox.
    """
    alphas, Res = (
        np.linspace(-5.0, 15.0, _spec.N_BL_POINTS),
        np.geomspace(1e5, 1e7, _spec.N_BL_POINTS),
    )
    alpha, Re = casadi.MX.sym("alpha", len(alphas)), casadi.MX.sym("Re", len(Res))
    symbolic = nf.get_aero_from_kulfan_parameters(
        KULFAN, alpha=alpha, Re=Re, model_size=MODEL_SIZE, include_boundary_layer=True
    )
    numeric = nf.get_aero_from_kulfan_parameters(
        KULFAN, alpha=alphas, Re=Res, model_size=MODEL_SIZE, include_boundary_layer=True
    )
    for field in _spec.SCHEMA.outputs:
        value = _spec.get_key_path(symbolic, field.key_path)
        assert isinstance(value, casadi.MX), field.key_path
        graph = casadi.Function("f", [alpha, Re], [value])
        np.testing.assert_allclose(
            np.asarray(graph(alphas, Res)).reshape(len(alphas), -1),
            np.reshape(_spec.get_key_path(numeric, field.key_path), (len(alphas), -1)),
            rtol=1e-10,
            atol=1e-12,
            err_msg=".".join(field.key_path),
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


CONDITIONS = {
    "alpha": [-4.0, 2.0, 9.0],
    "Re": [2e5, 1e6, 5e6],
    "mach": [0.0, 0.2, 0.4],
    "n_crit": [5.0, 9.0, 11.0],
    "xtr_upper": [0.3, 0.6, 1.0],
    "xtr_lower": [0.2, 1.0, 0.7],
}


@pytest.mark.parametrize(
    "arrange",
    [
        lambda x: x,
        lambda x: x.T,
        casadi.vertsplit,
        lambda x: tuple(casadi.vertsplit(x)),
        lambda x: np.array(casadi.vertsplit(x), dtype=object),
    ],
    ids=["column", "row", "list", "tuple", "object array"],
)
@pytest.mark.parametrize("name", CONDITIONS)
def test_symbolic_conditions_match_numpy(name, arrange):
    """Doubling a list repeats it, so ``2 * alpha`` must not see a list of symbols."""
    conditions = {"alpha": 2.0, "Re": RE} | {name: CONDITIONS[name]}
    numeric = nf.get_aero_from_kulfan_parameters(KULFAN, **conditions, model_size=MODEL_SIZE)

    x = casadi.MX.sym("x", 3)
    symbolic = nf.get_aero_from_kulfan_parameters(
        KULFAN, **conditions | {name: arrange(x)}, model_size=MODEL_SIZE
    )
    for key in ("CL", "CD", "CM"):
        value = casadi.Function("value", [x], [symbolic[key]])(CONDITIONS[name])
        np.testing.assert_allclose(np.ravel(value), numeric[key], rtol=1e-10)


@pytest.mark.parametrize("name", CONDITIONS)
def test_numeric_casadi_values_match_numpy(name):
    for value in (CONDITIONS[name][1], CONDITIONS[name]):
        conditions = {"alpha": 2.0, "Re": RE} | {name: value}
        expected = nf.get_aero_from_kulfan_parameters(KULFAN, **conditions, model_size=MODEL_SIZE)
        aero = nf.get_aero_from_kulfan_parameters(
            KULFAN, **conditions | {name: casadi.DM(value)}, model_size=MODEL_SIZE
        )
        for key in ("CL", "CD", "CM"):
            np.testing.assert_array_equal(aero[key], expected[key])


def test_numeric_casadi_coordinates_match_numpy():
    coordinates = asb.Airfoil("naca4412").coordinates
    expected = nf.get_aero_from_coordinates(coordinates, alpha=2.0, Re=RE, model_size=MODEL_SIZE)
    for value in (casadi.DM(coordinates), casadi.DM(coordinates.T), [casadi.DM(coordinates)] * 2):
        aero = nf.get_aero_from_coordinates(value, alpha=2.0, Re=RE, model_size=MODEL_SIZE)
        for key in ("CL", "CD", "CM"):
            np.testing.assert_allclose(aero[key], expected[key], rtol=1e-12)


def test_kulfan_airfoil_with_symbolic_weights():
    weights = casadi.MX.sym("weights", 8)
    airfoil = asb.KulfanAirfoil(**KULFAN | {"upper_weights": weights})
    CL = nf.get_aero_from_airfoil(airfoil, alpha=2.0, Re=RE, model_size=MODEL_SIZE)["CL"]
    numeric = nf.get_aero_from_kulfan_parameters(KULFAN, alpha=2.0, Re=RE, model_size=MODEL_SIZE)
    value = casadi.Function("CL", [weights], [CL])(KULFAN["upper_weights"])
    np.testing.assert_allclose(float(value), numeric["CL"], rtol=1e-10)


def test_symbolic_shape_gradient_matches_finite_differences():
    def drag(upper_weights):
        return nf.get_aero_from_kulfan_parameters(
            KULFAN | {"upper_weights": upper_weights}, alpha=2.0, Re=RE, model_size=MODEL_SIZE
        )["CD"]

    weights = casadi.MX.sym("weights", 8)
    gradient = casadi.Function("gradient", [weights], [casadi.jacobian(drag(weights), weights)])

    # One case per weight, each with a step in that weight.
    step = 1e-5
    steps = step * np.eye(8)
    forward = drag((KULFAN["upper_weights"] + steps).T)
    backward = drag((KULFAN["upper_weights"] - steps).T)
    finite_difference = (forward - backward) / (2 * step)

    np.testing.assert_allclose(
        np.ravel(gradient(KULFAN["upper_weights"])), finite_difference, rtol=1e-4
    )
