"""
Test NeuralFoil as one block in CasADi optimizations against NeuralFoil's own graph of CasADi.

The tests compare the two, never fixed values, so that they hold for any trained network.
"""

from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import casadi as cas
import numpy as np
import pytest

import neuralfoil as nf
from neuralfoil import _casadi_block, _core, _spec
from tests.fixtures.common import CAMBERED_KULFAN as KULFAN
from tests.fixtures.common import between_kulfan

NAMES = _casadi_block.INPUT_NAMES
SHAPE = np.r_[
    KULFAN["upper_weights"],
    KULFAN["lower_weights"],
    KULFAN["leading_edge_weight"],
    KULFAN["TE_thickness"],
]


def operating_points(n: int, seed: int = 0) -> np.ndarray:
    """Inputs [input, point] in the order of `INPUT_NAMES`, partly beyond the physical limits."""
    rng = np.random.default_rng(seed)
    return np.vstack(
        [
            SHAPE[:, None] + rng.normal(0, 0.002, (len(SHAPE), n)),
            rng.uniform(-10, 15, n),
            10 ** rng.uniform(4.5, 7, n),
            rng.uniform(0, 0.9, n),
            rng.uniform(-1, 12, n),
            rng.uniform(-0.1, 1.1, n),
            rng.uniform(0, 1.1, n),
        ]
    )


def aero(columns: list, model_size: str, include_boundary_layer: bool) -> cas.MX:
    """The outputs [point, output] of NeuralFoil for one column (or number) per input."""
    results = nf.get_aero_from_kulfan_parameters(
        {
            "upper_weights": columns[:8],
            "lower_weights": columns[8:16],
            "leading_edge_weight": columns[16],
            "TE_thickness": columns[17],
        },
        **dict(zip(NAMES[18:], columns[18:], strict=True)),
        model_size=model_size,
        include_boundary_layer=include_boundary_layer,
    )
    fields = _spec.SCHEMA.outputs if include_boundary_layer else _spec.SCALAR_OUTPUT_FIELDS
    return cas.horzcat(*[_spec.get_key_path(results, field.key_path) for field in fields])


def uses_block(function: cas.Function) -> bool:
    return any("neuralfoil" in f.name() for f in function.find_functions())


def symbols(opti: bool):
    """Return a function that makes n variables of a new Opti, or n plain symbols."""
    return cas.Opti().variable if opti else lambda n: cas.MX.sym("x", n)


def differentiate(X, symbolic, model_size="xsmall", include_boundary_layer=True, opti=True):
    """
    Return, for the inputs X [input, point] of which the `symbolic` ones are variables of an Opti
    (or plain symbols), the outputs, their Jacobian, their changes along a direction (forward), the
    gradient of a weighted sum of them (reverse), and its Hessian.
    """
    n = X.shape[1]
    variable = symbols(opti)(len(symbolic) * n)
    columns = [X[i] if n > 1 else X[i, 0] for i in range(len(NAMES))]
    for j, i in enumerate(symbolic):
        columns[i] = variable[j * n : (j + 1) * n]
    outputs = cas.vec(aero(columns, model_size, include_boundary_layer))
    rng = np.random.default_rng(1)
    weights, direction = rng.normal(size=outputs.numel()), rng.normal(size=variable.numel())
    expressions = [
        outputs,
        cas.jacobian(outputs, variable),
        cas.jtimes(outputs, variable, direction),
        cas.jtimes(outputs, variable, weights, True),
        cas.hessian(cas.dot(weights, outputs), variable)[0],
    ]
    function = cas.Function("f", [variable], [cas.densify(e) for e in expressions])
    return [np.array(y) for y in function(X[list(symbolic)].ravel())], function


def compare(X, symbolic=None, **options):
    """
    Compare the block with the graph: values to 1e-12, derivatives to 1e-9, relative to the
    largest one of each output, or of each row of a matrix. Return the block's results.
    """
    symbolic = range(len(NAMES)) if symbolic is None else symbolic
    results, function = differentiate(X, symbolic, **options)
    expected_results, graph = differentiate(X, symbolic, **options, opti=False)
    assert uses_block(function) and not uses_block(graph)
    n = X.shape[1]
    names = ["values", "Jacobian", "forward", "reverse", "Hessian"]
    for name, result, expected in zip(names, results, expected_results, strict=True):
        if name in ("values", "forward"):  # One row for each output, of all points
            result, expected = result.reshape(-1, n), expected.reshape(-1, n)
        elif name == "reverse":
            result, expected = result.reshape(1, -1), expected.reshape(1, -1)
        scale = np.nanmax(np.abs(expected), axis=1, initial=1e-300, keepdims=True)
        np.testing.assert_allclose(
            result / scale,
            expected / scale,
            rtol=0,
            atol=1e-12 if name == "values" else 1e-9,
            err_msg=name,
        )
    return results


@pytest.mark.parametrize("include_boundary_layer", [False, True], ids=["scalars", "with BL"])
@pytest.mark.parametrize("n", [1, 7])
@pytest.mark.parametrize("model_size", nf.MODEL_SIZES)
def test_equals_graph(model_size, n, include_boundary_layer):
    """All inputs are variables."""
    results = compare(
        operating_points(n), model_size=model_size, include_boundary_layer=include_boundary_layer
    )
    assert all(np.all(np.isfinite(result)) for result in results)


@pytest.mark.parametrize("name", NAMES)
def test_each_input_alone(name):
    compare(operating_points(7), [NAMES.index(name)])


@pytest.mark.parametrize("model_size", ["xsmall", "medium"])
def test_at_and_beyond_the_limits(model_size):
    """
    The trailing-edge thickness and n_crit at or below 0, the transitions at or beyond 0 and 1, and
    Mach numbers beyond the training data: the slopes at the limits are those of the graph.
    """
    X = operating_points(9)
    for name, values in {
        "TE_thickness": [-0.001, -0.0001, 0.0],  # The blend is from -0.0002 to 0
        "n_crit": [-1.0, -0.02, 0.0],  # From -0.045 to 0
        "xtr_upper": [-0.1, -0.005, 0.0],
        "xtr_lower": [1.0, 1.005, 1.2],
        "mach": [0.69, 0.75, 1.2],
    }.items():
        X[NAMES.index(name)] = np.tile(values, 3)
    compare(X, model_size=model_size)


@pytest.mark.parametrize("include_boundary_layer", [False, True], ids=["scalars", "with BL"])
def test_usual_inputs(include_boundary_layer):
    """
    Within the limits of the inputs, at Mach numbers below 0.7 and for sides that don't cross, the
    limits are the inputs themselves, and the factors of the confidence 1, at every point. The
    block takes shortcuts there: its derivatives are still those of the graph, also along these.
    """
    X = operating_points(7)
    X[NAMES.index("mach")] = np.linspace(0, 0.69, 7)
    X[NAMES.index("TE_thickness")] = np.linspace(0, 0.01, 7)
    X[NAMES.index("n_crit")] = np.linspace(0, 12, 7)
    X[NAMES.index("xtr_upper")] = np.linspace(0, 1, 7)
    X[NAMES.index("xtr_lower")] = 1.0
    compare(X, include_boundary_layer=include_boundary_layer)


def encode(X):
    """The network's inputs for the inputs X [input, point] in the block, with all derivatives."""
    n_inputs, n = X.shape
    s = _casadi_block._Sweep()
    x = _casadi_block.encode_inputs(
        s, s.input(X.T, np.broadcast_to(np.eye(n_inputs), (n, n_inputs, n_inputs)))
    )
    return x.value, x.slopes, s.hessian(np.ones_like(x.value))


def test_encoding_within_the_limits():
    """
    Where all points are within the limits of the inputs, and at them, the block leaves the limits
    out. This gives the same bits as with one more point beyond them, for which it takes them.
    """
    X = operating_points(5)
    X[NAMES.index("TE_thickness")] = 0.0, -0.0, 1e-300, 0.002, 0.01
    X[NAMES.index("n_crit")] = 0.0, -0.0, 1e-16, 9.0, 12.0
    X[NAMES.index("xtr_upper")] = 0.0, -0.0, 1e-300, 0.5, 1.0
    X[NAMES.index("xtr_lower")] = 1.0, 1 - 1e-16, 0.995, 0.005, 0.0
    for name, value in [("n_crit", -0.02), ("xtr_upper", 1.005), ("TE_thickness", np.inf)]:
        beyond = X[:, -1:].copy()
        beyond[NAMES.index(name)] = value
        with np.errstate(invalid="ignore"):
            together = encode(np.hstack([X, beyond]))
        for result, expected in zip(encode(X), together, strict=True):
            np.testing.assert_array_equal(result, expected[:-1])
    kulfan = {
        "upper_weights": X[:8],
        "lower_weights": X[8:16],
        "leading_edge_weight": X[16],
        "TE_thickness": X[17],
    }
    np.testing.assert_array_equal(
        encode(X)[0], np.stack(_core.encode_inputs(kulfan, *X[18:]), axis=-1)
    )


@pytest.mark.parametrize("inside", [False, True], ids=["outside", "inside"])
def test_derivatives_of_the_limits(inside):
    """The block's derivatives of the smooth limits are those of CasADi's graph, at each switch."""
    w = _core.LIMIT_WIDTH
    x = np.array([-2 * w, -w, -w / 3, 0, w / 3, w, 0.5, 1 - w, 1 - w / 2, 1, 1 + w / 2, 1 + w])
    z = cas.MX.sym("z")
    derivatives = [_core.limit(z, 0.0, 1.0, inside=inside)]
    for _ in range(3):
        derivatives.append(cas.jacobian(derivatives[-1], z))
    f = cas.Function("f", [z], derivatives)
    expected = np.array([[float(d) for d in f(value)] for value in x]).T
    value, *derivatives = _casadi_block._limit(x, 0.0, 1.0, inside)
    np.testing.assert_array_equal(value, expected[0])
    np.testing.assert_array_equal(value, _core.limit(x, 0.0, 1.0, inside=inside))
    for result, expected_result in zip(derivatives, expected[1:], strict=True):
        np.testing.assert_allclose(result, expected_result, rtol=1e-14, atol=1e-10)
    # The same where no point is in a blend, at once
    beyond = (x < 0) | (x > 1) if inside else (x < -w) | (x > 1 + w)
    outside = beyond | ((x >= w) & (x <= 1 - w) if inside else (x >= 0) & (x <= 1))
    assert _core.limit_off_blends(x, 0.0, 1.0, inside) is None
    assert _core.limit_off_blends(x[outside], 0.0, 1.0, inside) is not None
    for result, expected_result in zip(
        _casadi_block._limit(x[outside], 0.0, 1.0, inside), expected[:, outside], strict=True
    ):
        np.testing.assert_array_equal(result, expected_result)


@pytest.mark.parametrize("fraction", [0.6, 0.65, 1.0])
def test_where_the_sides_cross(fraction):
    """The confidence falls where the sides of the airfoil cross, see `_core.crossing_factor()`."""
    X = operating_points(5)
    shape = between_kulfan(fraction)
    X[:18] = np.r_[[*shape["upper_weights"], *shape["lower_weights"]], 0, 0][:, None]
    X[16], X[17] = shape["leading_edge_weight"], shape["TE_thickness"]
    compare(X)


def test_more_points_than_a_block():
    X = operating_points(_casadi_block.N_POINTS + 2)
    results = compare(X, [NAMES.index("alpha"), NAMES.index("Re")], include_boundary_layer=False)
    assert all(np.all(np.isfinite(result)) for result in results)


def test_chunks_stay_in_the_cache():
    """Points go into blocks whose largest arrays fit in `CHUNK_BYTES`."""
    runs = _casadi_block.newest_runs.results
    _casadi_block.forget_runs()
    compare(operating_points(100))
    assert len(runs) > 1
    assert all(outputs.slopes.nbytes <= _casadi_block.CHUNK_BYTES for outputs, _ in runs.values())


def test_derivatives_in_the_model():
    """If a constraint contains a derivative, the optimizer needs third derivatives."""
    X = operating_points(3)
    alpha, Re = NAMES.index("alpha"), NAMES.index("Re")

    def model(opti):
        variable = symbols(opti)(2)
        columns = list(X)
        columns[alpha] = variable[0] * np.ones(3)
        columns[Re] = 1e6 * variable[1]
        outputs = aero(columns, "xsmall", include_boundary_layer=False)
        expressions = cas.vertcat(
            cas.jtimes(outputs[:, 1], variable, np.array([1.0, 0.0])),
            cas.gradient(cas.sum1(outputs[:, 3]), variable),
        )
        hessian = cas.hessian(cas.sum1(expressions), variable)[0]
        f = cas.Function(
            "f", [variable], [expressions, cas.jacobian(expressions, variable), hessian]
        )
        return [np.array(y) for y in f([3.0, 0.5])], f

    (results, function), (expected, graph) = model(opti=True), model(opti=False)
    assert uses_block(function) and not uses_block(graph)
    for result, expected_result in zip(results, expected, strict=True):
        np.testing.assert_allclose(result, expected_result, rtol=1e-9, atol=1e-12)


def test_nan():
    """
    The optimizer may try bad inputs, such as NaN and Reynolds numbers of zero or less. Their
    points give NaN, and the other points stay good.
    """
    X = operating_points(4)
    X[NAMES.index("alpha"), 0] = np.nan
    X[NAMES.index("Re"), 1:3] = 0.0, -1.0
    symbolic = [NAMES.index("alpha"), NAMES.index("Re")]
    values, _ = differentiate(X, symbolic, include_boundary_layer=False)
    expected, _ = differentiate(X, symbolic, include_boundary_layer=False, opti=False)
    for result, expected_result in zip(values, expected, strict=True):
        np.testing.assert_array_equal(np.isnan(result), np.isnan(expected_result))
    is_good = np.isfinite(values[0].reshape(-1, 4))
    np.testing.assert_array_equal(is_good[_spec.OUTPUT_SLICES["CD",].start], [0, 0, 0, 1])


@pytest.mark.parametrize("include_boundary_layer", [False, True], ids=["scalars", "with BL"])
def test_outputs_that_overflow(include_boundary_layer):
    """
    At extreme Kulfan weights, CD overflows to inf, and so do momentum thicknesses and shape
    factors, with slopes of inf. If nobody reads them, the derivatives of the other outputs stay
    those of the graph, where an output that nobody reads adds nothing (not 0 * inf = NaN).
    """
    results = []
    for opti in (True, False):
        z = symbols(opti)(2)
        kulfan = {"upper_weights": np.full(8, 1e4), "lower_weights": np.full(8, -1e4)}
        outputs = nf.get_aero_from_kulfan_parameters(
            {**kulfan, "leading_edge_weight": z[1], "TE_thickness": 0.0},
            alpha=z[0],
            Re=1e6,
            model_size="xsmall",
            include_boundary_layer=include_boundary_layer,
        )
        objective = outputs["CL"] + outputs["analysis_confidence"]
        derivatives = [objective, cas.gradient(objective, z), cas.hessian(objective, z)[0]]
        fields = _spec.SCHEMA.outputs if include_boundary_layer else []
        unread = [
            _spec.get_key_path(outputs, f.key_path)
            for f in fields
            if f.key_path[-1] != "ue_over_vinf"
        ]
        function = cas.Function("f", [z], [outputs["CD"], cas.veccat(0, *unread), *derivatives])
        assert uses_block(function) == opti
        results.append([np.array(y) for y in function([3.0, 0.1])])
    (CD, boundary_layer, *block), (_, _, *graph) = results
    assert np.isinf(CD) and (not include_boundary_layer or np.any(np.isinf(boundary_layer)))
    for result, expected in zip(block, graph, strict=True):
        assert np.all(np.isfinite(expected))
        np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-12)


def test_many_points(monkeypatch):
    """
    Many points go into several blocks, and their Hessians also work after the memory for them was
    freed.
    """
    monkeypatch.setattr(_casadi_block, "N_POINTS", 5)
    X = operating_points(12)
    expected = compare(X)
    runs = _casadi_block.newest_runs.results
    _casadi_block.forget_runs()
    _, function = differentiate(X, range(len(NAMES)))
    assert [n for _, n, *_ in runs] == [5, 5, 2]
    for key in list(runs):
        _casadi_block.newest_runs.drop_sweep(*key)
    for result, expected_result in zip(function(X.ravel()), expected, strict=True):
        np.testing.assert_array_equal(result, expected_result)


def test_threads():
    X = operating_points(5)
    _, function = differentiate(X, range(len(NAMES)))
    points = [X.ravel() * (1 + 0.01 * i) for i in range(40)]
    with ThreadPoolExecutor(4) as executor:
        results = list(executor.map(function, points))
    for result, point in zip(results, points, strict=True):
        np.testing.assert_array_equal(result[-1], function(point)[-1])


def make_problem(model_size="xsmall"):
    """Minimize the drag over the upper weights at a fixed lift."""
    opti = cas.Opti()
    weights = opti.variable(8)
    alpha = opti.variable()
    opti.set_initial(weights, KULFAN["upper_weights"])
    opti.set_initial(alpha, 3.0)
    Re = opti.parameter()
    opti.set_value(Re, 1e6)
    result = nf.get_aero_from_kulfan_parameters(
        KULFAN | {"upper_weights": weights}, alpha=alpha, Re=Re, model_size=model_size
    )
    opti.minimize(result["CD"])
    opti.subject_to(result["CL"] == 0.8)
    opti.subject_to(opti.bounded(-5, alpha, 10))
    opti.subject_to(opti.bounded(0.05, weights, 0.5))
    return opti, weights, alpha, result


def test_optimization(monkeypatch):
    """The block reaches the optimum of the graph, in the same iterations."""

    def solve(**options):
        opti, weights, alpha, _ = make_problem()
        opti.solver("ipopt", {"print_time": False, **options}, {"print_level": 0})
        sol = opti.solve()
        return opti, sol.value(cas.vertcat(weights, alpha)), sol.stats()["iter_count"]

    monkeypatch.setattr(_casadi_block, "is_in_optimization", lambda inputs: False)
    opti, expected, expected_iterations = solve()
    assert not uses_block(cas.Function("f", [opti.x, opti.p], [opti.f]))
    monkeypatch.undo()
    for options in ({}, {"expand": True}):
        opti, x, iterations = solve(**options)
        assert uses_block(cas.Function("f", [opti.x, opti.p], [opti.f]))
        np.testing.assert_allclose(x, expected, rtol=1e-7)
        assert iterations == expected_iterations


def test_blocks_are_shared():
    for i in range(3):
        opti, *_ = make_problem()
        opti.solver("ipopt", {"print_time": False}, {"print_level": 0})
        opti.solve()
        if i == 0:
            n_blocks = len(_casadi_block._blocks)
    assert len(_casadi_block._blocks) == n_blocks


def test_memory(monkeypatch):
    """
    The newest runs of a thread take at most `MAX_BYTES` in all, and are at most `MAX_RUNS`: older
    runs lose their sweeps first, and then whole runs go. A run frees its sweep after its Hessian, and `forget_runs()`
    frees them all.
    """
    runs = _casadi_block.newest_runs.results
    _casadi_block.forget_runs()
    monkeypatch.setattr(_casadi_block, "CHUNK_BYTES", 2**40)  # Runs of `N_POINTS` points
    n = _casadi_block.N_POINTS
    variable = cas.Opti().variable(len(NAMES) * n)
    columns = [variable[i * n : (i + 1) * n] for i in range(len(NAMES))]
    values = cas.Function("values", [variable], [aero(columns, "xsmall", True)])
    X, n_calls = operating_points(n), 8
    for i in range(n_calls):
        values(X.ravel() * (1 + 1e-3 * i))  # Each run of 300 points takes about 200 MB
    assert len(runs) == n_calls
    assert sum(map(_casadi_block._nbytes, runs.values())) <= _casadi_block.MAX_BYTES
    sweeps = [sweep for _, sweep in runs.values()]
    assert sweeps[0] is None and sweeps[-1] is not None

    without, *_, with_sweep = map(_casadi_block._nbytes, runs.values())
    monkeypatch.setattr(_casadi_block, "MAX_BYTES", with_sweep + 2.5 * without)
    values(X.ravel() * 2)
    assert len(runs) == 3
    assert sum(map(_casadi_block._nbytes, runs.values())) <= _casadi_block.MAX_BYTES

    monkeypatch.setattr(_casadi_block, "MAX_RUNS", 2)
    values(X.ravel() * 3)
    assert len(runs) == 2

    differentiate(operating_points(3), range(len(NAMES)))
    assert all(sweep is None for _, sweep in list(runs.values())[-1:])  # Freed after the Hessian
    _casadi_block.forget_runs()
    assert not runs


def test_memory_total(monkeypatch):
    """The newest runs keep the total of their memory as runs come, go, and lose their sweeps."""
    runs, model = _casadi_block._NewestRuns(), _casadi_block._NeuralFoil("xsmall", False)
    inputs = [operating_points(n, seed=n).tobytes() for n in (2, 3, 4, 5, 6)]

    def get(i, needs_sweep=False):
        runs.get(inputs[i], i + 2, model, (18, 19), needs_sweep)
        total = sum(len(X) + _casadi_block._nbytes(run) for (X, *_), run in runs.results.items())
        assert runs.nbytes == total
        assert list(runs.sweeps) == [key for key, (_, sweep) in runs.results.items() if sweep]

    for i in range(3):
        get(i)
    get(0)  # Reused
    runs.drop_sweep(inputs[1], 3, model, (18, 19))
    get(1)
    get(1, needs_sweep=True)  # Run again
    monkeypatch.setattr(_casadi_block, "MAX_RUNS", 3)
    get(3)  # Evicts the oldest run
    assert len(runs.results) == 3
    monkeypatch.setattr(_casadi_block, "MAX_BYTES", 1)
    get(4)  # Frees the sweeps, then the runs, except the newest
    assert len(runs.results) == 1
    runs.clear()
    assert runs.nbytes == 0 and not runs.sweeps


def test_functions_of_users():
    """Outside of an optimization, graphs stay graphs, so CasADi can expand them to SX."""
    alpha = cas.MX.sym("alpha")
    CL = nf.get_aero_from_kulfan_parameters(KULFAN, alpha=alpha, Re=1e6, model_size="xsmall")["CL"]
    function = cas.Function("CL", [alpha], [CL])
    copies = [function.expand(), cas.Function("CL", [x := cas.SX.sym("x")], [function(x)])]
    for copy in copies:
        assert float(copy(3)) == pytest.approx(float(function(3)), rel=1e-12)


def test_plain_symbols_keep_the_graph():
    """
    A function of plain symbols has no block, so it saves and loads. A function with the block
    saves, but cannot be loaded.
    """
    for opti in (False, True):
        alpha = symbols(opti)(1)
        result = nf.get_aero_from_kulfan_parameters(
            KULFAN, alpha=alpha, Re=1e6, model_size="xsmall"
        )
        function = cas.Function("CL", [alpha], [result["CL"]])
        assert uses_block(function) == opti
        saved = function.serialize()
        if opti:
            with pytest.raises(RuntimeError):
                cas.Function.deserialize(saved)
        else:
            assert float(cas.Function.deserialize(saved)(3)) == float(function(3))


class _Jet(NamedTuple):
    """A value with its first three derivatives along one input."""

    value: np.ndarray
    d1: np.ndarray
    d2: np.ndarray
    d3: np.ndarray


class _JetRecorder:
    """A recorder of the derivatives up to the third order along one input, as AeroSandbox has."""

    def input(self, value, slopes):
        return _Jet(value, slopes[:, 0], 0 * value, 0 * value)

    def linear(self, x, W, b=0.0):  # Applies W to each part of x, see `_multiply()`
        products = [_casadi_block._multiply(d, W) for d in x]
        return _Jet(products[0] + b, *products[1:])

    def elementwise(self, x, y, dy, ddy, dddy):
        _, d1, d2, d3 = x
        return _Jet(y, dy * d1, ddy * d1**2 + dy * d2, dddy * d1**3 + 3 * ddy * d1 * d2 + dy * d3)

    def square(self, x):
        return self.elementwise(x, x.value**2, 2 * x.value, 2.0, 0.0)

    def squareplus(self, x):
        r = np.sqrt(x.value**2 + 1)
        y = 0.5 * (x.value + r)
        return self.elementwise(x, y, y / r, 0.5 / r**3, -1.5 * x.value / r**5)

    def multiply(self, x, y):
        (a, a1, a2, a3), (b, b1, b2, b3) = x, y
        return _Jet(
            a * b,
            a1 * b + a * b1,
            a2 * b + 2 * a1 * b1 + a * b2,
            a3 * b + 3 * a2 * b1 + 3 * a1 * b2 + a * b3,
        )

    def add(self, *terms):
        return _Jet(*(sum(parts) for parts in zip(*terms, strict=True)))


@pytest.mark.parametrize("name", NAMES)
def test_steps_give_third_derivatives(name):
    """
    The steps of NeuralFoil give other recorders the third derivatives of each elementwise step,
    and the edge velocities, which AeroSandbox needs.
    """
    X = operating_points(5)
    i = NAMES.index(name)
    s = _JetRecorder()
    inputs = s.input(X.T, np.eye(len(NAMES))[None, [i]].repeat(5, axis=0))
    x = _casadi_block.encode_inputs(s, inputs)
    latent = _casadi_block.network(
        s, x, "xsmall", include_boundary_layer=True, include_ue_over_vinf=True
    )
    outputs, ue_over_vinf = _casadi_block.decode_outputs(s, latent, inputs, "xsmall")

    z = cas.MX.sym("z", 5)
    columns = list(X)
    columns[i] = z
    Y = _casadi_block.graph(columns, "xsmall", include_boundary_layer=True)
    derivatives = [Y]
    for _ in range(3):  # The points do not depend on each other
        derivatives.append(cas.jtimes(derivatives[-1], z, np.ones(5)))
    expected = cas.Function("f", [z], derivatives)(X[i])
    for result, expected_result in zip(outputs, expected, strict=True):
        expected_result = np.array(expected_result)
        scale = np.max(np.abs(expected_result), axis=0, initial=1e-300)
        np.testing.assert_allclose(result / scale, expected_result / scale, rtol=0, atol=1e-9)
    for result, expected_result in zip(ue_over_vinf, outputs, strict=True):
        expected_result = expected_result[:, _casadi_block._UE]
        scale = np.max(np.abs(expected_result), axis=0, initial=1e-300)
        np.testing.assert_allclose(result / scale, expected_result / scale, rtol=0, atol=1e-12)


class _SecondOrderRecorder(_JetRecorder):
    """A recorder without third derivatives, which keeps what the steps pass for them."""

    has_third_derivatives = False

    def __init__(self):
        self.passed = []

    def elementwise(self, x, y, dy, ddy, dddy):
        self.passed.append(dddy)
        return super().elementwise(x, y, dy, ddy, 0.0)

    def square(self, x):  # Its own steps, which pass no third derivatives either
        return super().elementwise(x, x.value**2, 2 * x.value, 2.0, 0.0)

    def squareplus(self, x):
        r = np.sqrt(x.value**2 + 1)
        y = 0.5 * (x.value + r)
        return super().elementwise(x, y, y / r, 0.5 / r**3, 0.0)


def test_steps_leave_out_third_derivatives():
    """
    The steps pass None for the third derivatives to a recorder with `has_third_derivatives =
    False`, and the same values and first and second derivatives.
    """
    X = operating_points(5)
    X[NAMES.index("mach")] = [0.5, 0.69, 0.7, 0.75, 1.2]
    results = []
    for s in (_JetRecorder(), _SecondOrderRecorder()):
        inputs = s.input(X.T, np.eye(len(NAMES))[None, [0]].repeat(5, axis=0))
        latent = _casadi_block.network(
            s, _casadi_block.encode_inputs(s, inputs), "xsmall", include_boundary_layer=True
        )
        results.append(_casadi_block.decode_outputs(s, latent, inputs, "xsmall").outputs)
    assert s.passed and all(dddy is None for dddy in s.passed)
    for expected, result in zip(results[0][:3], results[1][:3], strict=True):
        np.testing.assert_array_equal(result, expected)


def test_aerosandbox_block_agrees():
    """
    AeroSandbox 4.5 to 4.6 use their own NeuralFoil block only if it gives NeuralFoil's results,
    also beyond the physical limits of the inputs.
    """
    block = pytest.importorskip("aerosandbox.geometry.airfoil._neuralfoil_block")
    if not hasattr(block, "agrees_with_neuralfoil"):
        pytest.skip(
            "This AeroSandbox runs NeuralFoil's own block steps, so it has no copy to check"
        )
    block.agrees_with_neuralfoil.cache_clear()
    assert all(block.agrees_with_neuralfoil(size) for size in nf.MODEL_SIZES)
