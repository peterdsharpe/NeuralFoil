"""Test out-of-distribution behavior and malformed inputs."""

import casadi as ca
import numpy as np
import pytest
import scipy.optimize

import neuralfoil as nf
from neuralfoil import _core, _spec
from neuralfoil._core import LIMIT_WIDTH
from tests.fixtures.common import CAMBERED_KULFAN as KULFAN
from tests.fixtures.common import CROSSING_KULFAN, between_kulfan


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


def _slope(function, x):
    """The derivative of a NumPy function, by the complex-step method."""
    return np.imag(function(np.array(x + 1e-30j))) / 1e-30


@pytest.mark.parametrize("model_size", nf.MODEL_SIZES)
@pytest.mark.parametrize(
    "key, value, limit, width",
    [
        ("TE_thickness", -0.001, 0.0, -LIMIT_WIDTH / _spec.TE_THICKNESS_SCALE),
        ("n_crit", -5.0, 0.0, -LIMIT_WIDTH * _spec.N_CRIT_SCALE),
        ("xtr_upper", 2.0, 1.0, LIMIT_WIDTH),
        ("xtr_lower", -0.5, 0.0, -LIMIT_WIDTH),
    ],
)
def test_values_beyond_physical_limits_count_as_the_limit(model_size, key, value, limit, width):
    """
    A forced transition behind the trailing edge is none, for example. Beyond the limit, a blend
    over `width` keeps the slope continuous, at the limit and where the blend ends.
    """

    def drag(x):
        conditions = {"alpha": 3.0, "Re": 1e6, "model_size": model_size}
        kulfan_parameters = KULFAN
        if key in KULFAN:
            kulfan_parameters = KULFAN | {key: x}
        else:
            conditions[key] = x
        return nf.get_aero_from_kulfan_parameters(kulfan_parameters, **conditions)["CD"]

    end = limit + width
    assert drag(value) == drag(end) == drag(limit)
    step = 1e-10 * width  # Toward the outside
    slope_at_the_limit = _slope(drag, limit - step)
    assert slope_at_the_limit != 0
    for x in (limit, end):
        np.testing.assert_allclose(
            _slope(drag, x + step), _slope(drag, x - step), atol=1e-5 * abs(slope_at_the_limit)
        )


@pytest.mark.parametrize("within_limits", [False, True])
def test_inputs_at_the_limits_are_unchanged(within_limits):
    columns = _core.encode_inputs(
        KULFAN | {"TE_thickness": np.array([0.0, 0.002])},
        alpha=0.0,
        Re=1e6,
        mach=0.0,
        n_crit=np.array([0.0, 9.0]),
        xtr_upper=np.array([0.0, 1.0]),
        xtr_lower=np.array([1.0, 0.0]),
        within_limits=within_limits,
    )
    slices = _spec.INPUT_SLICES
    for key_path, expected in {
        ("kulfan_parameters", "TE_thickness"): [0.0, 0.002 * _spec.TE_THICKNESS_SCALE],
        ("n_crit",): [-_spec.N_CRIT_CENTER / _spec.N_CRIT_SCALE, 0.0],
        ("xtr_upper",): [0.0, 1.0],
        ("xtr_lower",): [1.0, 0.0],
    }.items():
        np.testing.assert_array_equal(columns[slices[key_path].start], expected)


def test_smooth_limits():
    """
    The limits are continuously differentiable. For inputs, the limit is outside: valid values
    and those farther than `LIMIT_WIDTH` beyond stay as with a clip, and those between dip by at
    most 4/27 of it beyond the limit. For the transition outputs, it is inside: they stay within
    [0, 1], as with a clip except within `LIMIT_WIDTH` inside an end, where they change by at most
    4/27 of it.
    """
    w = LIMIT_WIDTH
    x = np.linspace(-1, 2, 300_001)
    clipped = np.clip(x, 0, 1)
    transitions = _core.limit_transitions(x)
    is_far = (x <= 0) | (x >= 1) | ((x >= w) & (x <= 1 - w))
    np.testing.assert_array_equal(transitions[is_far], clipped[is_far])
    assert np.max(np.abs(transitions - clipped)) == pytest.approx(4 / 27 * w, rel=1e-6)
    assert np.all(np.diff(transitions) >= 0)

    inputs = _core.limit(x, *_core.XTR_LIMITS)
    is_far = (x >= 0) & (x <= 1) | (x <= -w) | (x >= 1 + w)
    np.testing.assert_array_equal(inputs[is_far], clipped[is_far])
    assert np.max(np.abs(inputs - clipped)) == pytest.approx(4 / 27 * w, rel=1e-6)

    step = 1e-9
    for function, switches in (
        (_core.limit_transitions, (0, w, 1 - w, 1)),
        (lambda x: _core.limit(x, *_core.XTR_LIMITS), (-w, 0, 1, 1 + w)),
    ):
        for switch in switches:
            inside, outside = (_slope(function, switch + s) for s in (step, -step))
            np.testing.assert_allclose(inside, outside, atol=1e-6)


@pytest.mark.parametrize("model_size", nf.MODEL_SIZES)
def test_confidence_falls_where_the_sides_cross(model_size):
    """Also in the mirror image, which the network sees, too. The factor of the crossing alone is
    0.023 here, and the confidence of every size at most 0.022."""
    mirror = CROSSING_KULFAN | {
        "upper_weights": -CROSSING_KULFAN["lower_weights"],
        "lower_weights": -CROSSING_KULFAN["upper_weights"],
        "leading_edge_weight": -CROSSING_KULFAN["leading_edge_weight"],
    }
    for kulfan_parameters in (CROSSING_KULFAN, mirror):
        aero = nf.get_aero_from_kulfan_parameters(
            kulfan_parameters, alpha=np.array([2.0, 3.4, 5.0]), Re=3e4, model_size=model_size
        )
        assert np.all(aero["analysis_confidence"] < 0.03)


def _crossing_inputs(fraction):
    """The network's inputs for `between_kulfan(fraction)`."""
    kulfan_parameters = between_kulfan(fraction)
    return np.stack(_core.encode_inputs(kulfan_parameters, 0.0, 1e6, 0.0, 9.0, 1.0, 1.0), -1)


def _crossing_onset():
    """The fraction of `between_kulfan()` where the sides first cross by `CROSSING_TOLERANCE`."""
    return scipy.optimize.brentq(
        lambda s: np.min(_crossing_inputs(s) @ _core.THICKNESS_MATRIX) + _core.CROSSING_TOLERANCE,
        0.4,
        1.0,
        xtol=1e-15,
    )


def test_crossing_factor_is_smooth():
    """It is exactly 1 until the sides cross by `CROSSING_TOLERANCE`, and C1 there."""

    def factor(fraction):
        return _core.crossing_factor(_crossing_inputs(fraction))

    onset = _crossing_onset()
    assert factor(onset - 1e-6) == 1
    assert 0 < factor(onset + 0.05) < 1
    step = 1e-12
    np.testing.assert_allclose(
        _slope(factor, onset + step), _slope(factor, onset - step), atol=1e-6
    )
    assert _slope(factor, onset + 0.02) < -1


def test_crossing_factor_is_smooth_to_higher_orders():
    """Its second and third derivatives are 0 on both sides of the onset, not only its first, and
    no derivative is NaN where the crossings are 0 or tiny."""
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    onset = _crossing_onset()
    x, change = _crossing_inputs(onset), _crossing_inputs(1.0) - _crossing_inputs(0.0)
    np.testing.assert_allclose(_crossing_inputs(onset + 0.1), x + 0.1 * change, atol=1e-14)

    def factor(step):
        return _core.crossing_factor(jax.numpy.asarray(x) + step * jax.numpy.asarray(change))

    derivatives = [jax.grad(factor)]
    for _ in range(2):
        derivatives.append(jax.grad(derivatives[-1]))
    steps = np.r_[-1e-3, -1e-9, 0.0, 1e-9, 1e-6, np.linspace(-0.01, 0.05, 61)]
    for derivative in derivatives:
        at = np.asarray(jax.jit(jax.vmap(derivative))(steps))
        np.testing.assert_array_equal(at[:5], 0.0)
        assert np.all(np.isfinite(at)) and np.any(at != 0)  # It does change, further in


def test_crossing_factor_keeps_its_slope():
    """Where the sides cross by 1.45% of the chord, beyond the 1.15% that halves the factor, its
    logarithm still falls by about 2 / depth, so that a constraint on the confidence leads back to
    shapes that don't cross."""
    shape = between_kulfan(0.8)
    x = np.stack(_core.encode_inputs(shape, 0.0, 1e6, 0.0, 9.0, 1.0, 1.0), -1)
    depths = -(x @ _core.THICKNESS_MATRIX + _core.CROSSING_TOLERANCE)
    crossing = depths > 0
    assert 6 <= np.sum(crossing) <= 8 and 0.012 < depths.max() < 0.015
    # A change of the upper side that deepens each crossing by its own size
    upper = _spec.INPUT_SLICES["kulfan_parameters", "upper_weights"]
    change = np.zeros_like(x)
    change[upper] = np.linalg.lstsq(
        _core.THICKNESS_MATRIX[upper, crossing].T, -np.ones(np.sum(crossing))
    )[0]

    def log_factor(depth):
        return np.log(_core.crossing_factor(x + depth * change))

    a, u = _core.CROSSING_ONSET, depths[crossing]
    terms, slopes = u**2 * np.exp(-a / u), (2 * u + a) * np.exp(-a / u)
    expected = -np.sum(slopes) / (_core.CROSSING_SCALE**2 + np.sum(terms))
    np.testing.assert_allclose(_slope(log_factor, 0.0), expected, rtol=0.1)
    assert expected < -1 / depths.max()
    assert _slope(lambda depth: np.exp(log_factor(depth)), 0.0) < -10  # The factor's own slope


def test_crossing_factor_sees_the_leading_edge():
    """Sides that cross only in front of the first station of the boundary layer, x/c = 1/64, by up
    to 0.45% of the chord, still lower the factor (to 0.80), which rises as the first weights move
    apart."""
    shape = KULFAN | {"upper_weights": KULFAN["upper_weights"] + np.r_[-0.4, 0.6, np.zeros(6)]}
    x = np.stack(_core.encode_inputs(shape, 0.0, 1e6, 0.0, 9.0, 1.0, 1.0), -1)
    thickness = x @ _core.THICKNESS_MATRIX
    is_station = np.isin(_core.CROSSING_X_POINTS, _spec.BL_X_POINTS)
    assert np.min(thickness[is_station]) > 0 and np.min(thickness) < -0.004
    assert _core.crossing_factor(x) < 0.9
    change = np.zeros_like(x)  # Of the upper side's first weight, and so of u0 - l0
    change[_spec.INPUT_SLICES["kulfan_parameters", "upper_weights"].start] = 1.0
    assert _slope(lambda step: _core.crossing_factor(x + step * change), 0.0) > 1


def test_optimization_from_a_crossing_shape():
    """
    An optimization of the confidence that starts where the sides cross finds a shape where they
    cross by little more than `CROSSING_TOLERANCE`, for any network: there, the factor's slope
    is many times the network's own. Not exactly within the tolerance, since the factor is flat at
    its onset, so that any slope of the network toward crossing moves the optimum a little beyond.
    """
    start, free = between_kulfan(0.8), [2, 3, 4, 5, 6]  # It crosses by 1.5% at 8 stations
    opti = ca.Opti()
    weights = {}
    for side in ("upper_weights", "lower_weights"):
        variable = opti.variable(len(free))
        opti.set_initial(variable, start[side][free])
        opti.subject_to(opti.bounded(start[side][free] - 0.2, variable, start[side][free] + 0.2))
        weights[side] = ca.vertcat(
            *[variable[free.index(i)] if i in free else start[side][i] for i in range(8)]
        )
    aero = nf.get_aero_from_kulfan_parameters(
        start | weights, alpha=3.0, Re=1e6, model_size="xsmall"
    )
    opti.minimize(-aero["analysis_confidence"])
    opti.solver(
        "ipopt",
        {"print_time": False, "error_on_fail": False},
        {"print_level": 0, "sb": "yes", "max_iter": 50},
    )
    sol = opti.solve()
    result = start | {side: sol.value(value) for side, value in weights.items()}
    x = np.stack(_core.encode_inputs(result, 0.0, 1e6, 0.0, 9.0, 1.0, 1.0), -1)
    assert np.min(x @ _core.THICKNESS_MATRIX) > -_core.CROSSING_TOLERANCE - 0.001


@pytest.mark.parametrize("model_size", nf.MODEL_SIZES)
def test_confidence_falls_beyond_the_mach_numbers_of_the_training_data(model_size):
    alpha, mach = np.linspace(-10, 10, 11)[:, None, None], np.array([1.2, 2.0, 3.0])[:, None]
    airfoils = ["naca2412", "atr72sm", "e387"]
    aero = nf.get_aero_from_airfoil(airfoils, alpha, Re=1e5, mach=mach, model_size=model_size)
    assert np.all(aero["analysis_confidence"] < 0.02)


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
