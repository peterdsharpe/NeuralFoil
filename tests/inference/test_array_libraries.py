"""NeuralFoil computes in the array library of its inputs, so JAX and PyTorch can differentiate it.

NumPy's results are the reference for values, and its complex-step derivatives for gradients: these
have no truncation error.
"""

import math
import subprocess
import sys
import warnings
from types import SimpleNamespace
from typing import ClassVar

import aerosandbox as asb
import casadi as ca
import numpy as np
import pytest

import neuralfoil as nf
from neuralfoil import _arrays, _casadi_block, _core, _spec, main
from tests.fixtures.common import between_kulfan

KULFAN_PARAMETERS = asb.KulfanAirfoil("naca2412").kulfan_parameters
CONDITIONS = {"mach": 0.2, "n_crit": 7.0, "xtr_upper": 0.8, "xtr_lower": 0.9}
COORDINATES = asb.Airfoil("e387").repanel(50).coordinates
OUTPUTS = ("analysis_confidence", "CL", "CD", "CM")


def _imaginary_part(function, x, direction):
    """The derivative of a NumPy function in one direction, by the complex-step method."""
    return np.imag(function(x + 1e-30j * direction)) / 1e-30


class Jax:
    def __init__(self):
        self.jax = pytest.importorskip("jax")
        self.jax.config.update("jax_enable_x64", True)
        self.Array = self.jax.Array

    def array(self, x, dtype="float64"):
        return self.jax.numpy.asarray(x, dtype=dtype)

    def grad(self, function):
        return self.jax.grad(function)

    def gradient(self, function, x):
        return np.asarray(self.jax.grad(function)(self.array(x)))

    def vmap(self, function, x):
        return self.jax.vmap(function)(self.array(x))


class Torch:
    def __init__(self):
        self.torch = pytest.importorskip("torch")
        self.Array = self.torch.Tensor

    def array(self, x, dtype="float64"):
        return self.torch.tensor(np.asarray(x), dtype=getattr(self.torch, dtype))

    def grad(self, function):
        return self.torch.func.grad(function)

    def gradient(self, function, x):
        x = self.array(x).requires_grad_()
        return self.torch.autograd.grad(function(x), x)[0].numpy()

    def vmap(self, function, x):
        return self.torch.func.vmap(function)(self.array(x))


@pytest.fixture(params=[Jax, Torch], ids=["jax", "torch"], scope="module")
def library(request):
    return request.param()


def _leaves(tree):
    """The arrays of a result in the order of their keys, which JAX sorts."""
    for key in sorted(tree):
        yield from _leaves(tree[key]) if isinstance(tree[key], dict) else [tree[key]]


@pytest.mark.parametrize("dtype, tolerance", [("float64", 1e-10), ("float32", 1e-3)])
@pytest.mark.parametrize("alpha", [3.0, [-5.0, 3.0, 12.0]], ids=["one case", "three cases"])
def test_results_match_numpy(library, dtype, tolerance, alpha):
    options = CONDITIONS | {"Re": 1e6, "include_boundary_layer": True}
    actual = nf.get_aero_from_airfoil("naca2412", alpha=library.array(alpha, dtype), **options)
    expected = nf.get_aero_from_airfoil("naca2412", alpha=alpha, **options)

    for x, reference in zip(_leaves(actual), _leaves(expected), strict=True):
        assert isinstance(x, library.Array)
        assert dtype in str(x.dtype)
        assert x.shape == np.shape(reference)
        np.testing.assert_allclose(np.asarray(x), reference, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("output", OUTPUTS)
@pytest.mark.parametrize("name", ["alpha", "Re", "mach", "n_crit", "xtr_upper", "upper_weights"])
def test_gradients_match_the_complex_step(library, name, output):
    values = CONDITIONS | {"alpha": 3.0, "Re": 1e6}
    values["upper_weights"] = KULFAN_PARAMETERS["upper_weights"]

    def function(x):
        inputs = values | {name: x}
        kulfan_parameters = KULFAN_PARAMETERS | {"upper_weights": inputs.pop("upper_weights")}
        return nf.get_aero_from_kulfan_parameters(kulfan_parameters, **inputs)[output]

    x = np.asarray(values[name])
    actual = np.ravel(library.gradient(function, x))
    directions = np.eye(x.size).reshape(x.size, *x.shape)
    expected = [_imaginary_part(function, x, direction) for direction in directions]
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-15)


@pytest.mark.parametrize(
    "name, value",
    [("TE_thickness", -0.0001), ("n_crit", -0.02), ("xtr_upper", 1.005), ("xtr_lower", -0.005)],
)
def test_gradients_in_the_smooth_limits(library, name, value):
    """Just beyond the physical limits of the inputs, and near the ends of the transitions."""

    def function(x):
        if name == "TE_thickness":
            return nf.get_aero_from_kulfan_parameters(
                KULFAN_PARAMETERS | {name: x}, alpha=3.0, Re=1e6
            )["CD"]
        return nf.get_aero_from_kulfan_parameters(
            KULFAN_PARAMETERS, alpha=3.0, Re=1e6, **{name: x}
        )["CD"]

    expected = _imaginary_part(function, np.asarray(value), 1.0)
    assert expected != 0
    np.testing.assert_allclose(library.gradient(function, value), expected, rtol=1e-9)

    w = _core.LIMIT_WIDTH
    x = np.array([-w, w / 3, w / 2, 0.5, 1 - w / 2, 1 - w / 3, 1 + w])
    transitions = _imaginary_part(_core.limit_transitions, x, np.ones_like(x))
    np.testing.assert_allclose(
        library.gradient(lambda x: _core.limit_transitions(x).sum(), x), transitions, rtol=1e-12
    )


def test_gradient_where_the_sides_cross(library):
    """The confidence falls for airfoils whose sides cross, see `_core.crossing_factor()`."""
    shape = between_kulfan(0.7)

    def function(x):
        kulfan_parameters = shape | {"upper_weights": x}
        return nf.get_aero_from_kulfan_parameters(kulfan_parameters, alpha=3.0, Re=1e6)[
            "analysis_confidence"
        ]

    x = shape["upper_weights"]
    expected = [_imaginary_part(function, x, direction) for direction in np.eye(8)]
    actual = library.gradient(function, x)
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-15)
    assert 0 < function(x) < 0.5 * function(between_kulfan(0.5)["upper_weights"])


@pytest.mark.parametrize("output", ["CL", "CD", "CM"])
@pytest.mark.parametrize("order", [1, -1], ids=["upper side first", "lower side first"])
def test_gradient_for_coordinates(library, output, order):
    coordinates = COORDINATES[::order].copy()
    # A smooth change of the shape that keeps both edges
    bump = np.zeros_like(coordinates)
    bump[:, 1] = np.sin(np.pi * np.clip(coordinates[:, 0], 0, 1)) * (1 + coordinates[:, 0])

    def function(x):
        return nf.get_aero_from_coordinates(x, alpha=3.0, Re=1e6)[output]

    gradient = library.gradient(function, coordinates)
    difference = function(coordinates + 1e-6 * bump) - function(coordinates - 1e-6 * bump)
    np.testing.assert_allclose(np.sum(gradient * bump), difference / 2e-6, rtol=1e-4)


def test_several_airfoils_at_once(library):
    """A batch of airfoils, each with its own angle, or all of them at each angle of a column."""
    names = ("naca2412", "e387", "s1223")
    airfoils = np.stack([asb.Airfoil(name).repanel(50).coordinates for name in names])
    alpha, options = np.array([-2.0, 3.0, 8.0]), {"Re": 1e6, "include_boundary_layer": True}
    table = nf.get_aero_from_coordinates(library.array(airfoils), alpha=alpha[:, None], **options)
    actual = nf.get_aero_from_coordinates(library.array(airfoils), alpha=alpha, **options)
    for i, airfoil in enumerate(airfoils):
        expected = nf.get_aero_from_coordinates(airfoil, alpha=alpha, **options)
        for in_table, x, reference in zip(
            _leaves(table), _leaves(actual), _leaves(expected), strict=True
        ):
            np.testing.assert_allclose(np.asarray(in_table)[:, i], reference, rtol=1e-9)
            np.testing.assert_allclose(np.asarray(x)[i], reference[i], rtol=1e-9)


@pytest.mark.parametrize("n_points", [5, 9, 13, 21])
def test_few_points_in_single_precision(library, n_points):
    """They leave some Kulfan weights open, which must not make the equations singular."""
    points = np.linspace(0, len(COORDINATES) - 1, n_points).round().astype(int)
    coordinates = COORDINATES[points]
    actual = nf.get_aero_from_coordinates(library.array(coordinates, "float32"), 3.0, 1e6)
    expected = nf.get_aero_from_coordinates(coordinates, 3.0, 1e6)
    np.testing.assert_allclose(actual["CL"], expected["CL"], atol=1e-3)
    np.testing.assert_allclose(actual["CD"], expected["CD"], rtol=1e-2)


def test_an_airfoil_that_cannot_be_fitted_does_not_affect_the_others(library):
    """In particular, PyTorch raises an error if it cannot factorize one matrix of a batch."""
    with_nan = COORDINATES.copy()
    with_nan[5, 1] = np.nan
    far_behind = COORDINATES.copy()
    far_behind[0, 0] = 10
    upper_side = COORDINATES[: len(COORDINATES) // 2 + 1]
    upper_side = upper_side[np.linspace(0, len(upper_side) - 1, len(COORDINATES)).astype(int)]
    airfoils = np.stack([with_nan, far_behind, upper_side, COORDINATES])
    actual = nf.get_aero_from_coordinates(library.array(airfoils, "float32"), 3.0, 1e6)
    alone = nf.get_aero_from_coordinates(library.array(COORDINATES, "float32"), 3.0, 1e6)
    np.testing.assert_allclose(np.asarray(actual["CL"])[-1], alone["CL"], atol=1e-4)
    np.testing.assert_allclose(np.asarray(actual["CD"])[-1], alone["CD"], rtol=1e-3)


def test_vmap_over_airfoils(library):
    airfoils = [asb.Airfoil(name).repanel(50).coordinates for name in ("naca2412", "e387", "s1223")]

    def function(coordinates):
        return nf.get_aero_from_coordinates(coordinates, alpha=3.0, Re=1e6)["CD"]

    actual = library.vmap(function, np.stack(airfoils))
    np.testing.assert_allclose(actual, list(map(function, airfoils)), rtol=1e-9)
    gradients = library.vmap(library.grad(function), np.stack(airfoils))
    expected = [library.gradient(function, coordinates) for coordinates in airfoils]
    np.testing.assert_allclose(gradients, expected, rtol=1e-6, atol=1e-12)


def test_lists_integers_and_shapes(library):
    def CL(alpha):
        return nf.get_aero_from_airfoil("naca4412", alpha=alpha, Re=1e6)["CL"]

    expected = CL([1.0, 2.0, 3.0])
    in_list = CL([library.array(1.0), 2, library.array(3.0)])
    in_object_array = np.empty(3, dtype=object)
    in_object_array[:] = [library.array(1.0), 2, library.array(3.0)]
    integers = CL(library.array([1, 2, 3], "int32"))
    np.testing.assert_allclose(in_list, expected, rtol=1e-12)
    np.testing.assert_allclose(CL(in_object_array), expected, rtol=1e-12)
    np.testing.assert_allclose(integers, expected, rtol=1e-3)
    assert integers.dtype == (1.0 * library.array([1, 2, 3], "int32")).dtype
    # NumPy arrays whose memory PyTorch cannot read: reversed ones, and those of another machine
    Re = library.array(1e6)
    for alpha in (np.array([3.0, 2.0, 1.0])[::-1], np.array([1.0, 2.0, 3.0], dtype=">f8")):
        actual = nf.get_aero_from_airfoil("naca4412", alpha=alpha, Re=Re)["CL"]
        np.testing.assert_allclose(actual, in_list, rtol=1e-12)

    points = [[library.array(x), library.array(y)] for x, y in COORDINATES]
    actual = nf.get_aero_from_coordinates(points, alpha=3.0, Re=1e6)["CL"]
    expected = nf.get_aero_from_coordinates(COORDINATES, alpha=3.0, Re=1e6)["CL"]
    np.testing.assert_allclose(actual, expected, rtol=1e-9)


def test_inputs_broadcast(library):
    """A column of angles and a row of Reynolds numbers give a table."""
    alpha, Re = np.array([[-5.0], [3.0], [12.0]]), np.array([1e5, 1e6])
    options = {"mach": 0.2, "include_boundary_layer": True}
    actual = nf.get_aero_from_airfoil("e387", alpha=library.array(alpha), Re=Re, **options)
    expected = nf.get_aero_from_airfoil("e387", alpha=alpha, Re=Re, **options)
    for x, reference in zip(_leaves(actual), _leaves(expected), strict=True):
        assert x.shape == reference.shape
        np.testing.assert_allclose(np.asarray(x), reference, rtol=1e-9)


def test_jax_traces_the_whole_result():
    jax = Jax().jax
    options = {"alpha": 3.0, "Re": 1e6, "include_boundary_layer": True}

    @jax.jit
    def function(coordinates):
        return nf.get_aero_from_coordinates(coordinates, **options)

    expected = nf.get_aero_from_coordinates(COORDINATES, **options)
    for x, reference in zip(_leaves(function(COORDINATES)), _leaves(expected), strict=True):
        np.testing.assert_allclose(x, reference, rtol=1e-9)


def test_torch_compile_makes_one_graph():
    """``fullgraph=True`` raises an error if any part cannot be traced."""
    torch = Torch().torch
    weights, alpha = KULFAN_PARAMETERS["upper_weights"], torch.tensor([1.0, 3.0]).double()
    airfoil, kulfan_airfoil = asb.Airfoil("e387"), asb.KulfanAirfoil("e387")
    options = {"Re": 1e6, "mach": 0.2}
    functions = {
        "NumPy weights": lambda x: nf.get_aero_from_kulfan_parameters(
            KULFAN_PARAMETERS, alpha=x, **options
        ),
        "tensor weights": lambda x: nf.get_aero_from_kulfan_parameters(
            KULFAN_PARAMETERS | {"upper_weights": torch.as_tensor(weights) * x[0]},
            alpha=x,
            **options,
        ),
        "name": lambda x: nf.get_aero_from_airfoil("naca4412", alpha=x, **options),
        "Airfoil": lambda x: nf.get_aero_from_airfoil(airfoil, alpha=x, **options),
        "KulfanAirfoil": lambda x: nf.get_aero_from_airfoil(kulfan_airfoil, alpha=x, **options),
        "tensor coordinates": lambda x: nf.get_aero_from_coordinates(
            torch.as_tensor(COORDINATES) * x[0], alpha=x, **options
        ),
    }
    for function in functions.values():
        compiled = torch.compile(function, fullgraph=True, backend="eager")
        torch.testing.assert_close(compiled(alpha)["CM"], function(alpha)["CM"])

    # NumPy coordinates are inputs, not constants: other ones must give other results.
    def function(x, coordinates):
        return nf.get_aero_from_coordinates(coordinates, alpha=x, **options)["CL"]

    compiled = torch.compile(function, fullgraph=True, backend="eager")
    for thickness in (1.0, 0.5):
        coordinates = COORDINATES * [1.0, thickness]
        actual, expected = compiled(alpha, coordinates), function(alpha, coordinates)
        torch.testing.assert_close(actual, expected)


def test_export_for_any_number_of_airfoils():
    """Without Python, and with a number of airfoils that is not known in advance."""
    torch, jax = Torch().torch, Jax().jax
    airfoils = np.stack([COORDINATES * [1.0, thickness] for thickness in (0.8, 1.0, 1.2, 0.9)])

    class Model(torch.nn.Module):
        def forward(self, coordinates):
            return nf.get_aero_from_coordinates(coordinates, alpha=3.0, Re=1e6)["CD"]

    batch = ({0: torch.export.Dim("n_airfoils", min=2)},)
    exported = torch.export.export(Model(), (torch.tensor(airfoils[:3]),), dynamic_shapes=batch)
    expected = nf.get_aero_from_coordinates(airfoils, alpha=3.0, Re=1e6)["CD"]
    np.testing.assert_allclose(exported.module()(torch.tensor(airfoils)), expected, rtol=1e-9)

    shape = jax.export.symbolic_shape(f"n, {len(COORDINATES)}, 2")
    exported = jax.export.export(jax.jit(Model().forward))(jax.ShapeDtypeStruct(shape, float))
    np.testing.assert_allclose(exported.call(airfoils), expected, rtol=1e-9)


@pytest.mark.filterwarnings("ignore:.*torch.jit.script:FutureWarning")  # From PyTorch itself
def test_torch_forward_mode_in_single_precision():
    """PyTorch gives a 0-d tensor times a number a derivative in double precision."""
    torch = Torch().torch
    coordinates = torch.tensor(COORDINATES)

    def function(x):
        shape = coordinates.to(x.dtype) * torch.stack([torch.ones_like(x), x])
        return nf.get_aero_from_coordinates(shape, alpha=3 * x, Re=1e6)["CD"]

    actual, expected = (
        torch.func.hessian(function)(torch.tensor(1.0, dtype=dtype))
        for dtype in (torch.float32, torch.float64)
    )
    torch.testing.assert_close(actual.double(), expected, rtol=1e-3, atol=0)


def test_torch_mixed_precision_changes_nothing():
    """Sixteen bits have too few digits, as inputs and in PyTorch's automatic mixed precision."""
    torch = Torch().torch
    coordinates = torch.tensor(COORDINATES, dtype=torch.float32)
    expected = nf.get_aero_from_coordinates(coordinates, alpha=3.0, Re=1e6)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = nf.get_aero_from_coordinates(coordinates, alpha=3.0, Re=1e6)
    assert all(torch.equal(actual[output], expected[output]) for output in OUTPUTS)

    alpha = torch.tensor(3.0, dtype=torch.bfloat16)
    aero = nf.get_aero_from_coordinates(coordinates, alpha=alpha, Re=1e6)
    assert all(torch.equal(aero[output], expected[output]) for output in OUTPUTS)


def test_cuda_tensors_without_numbers():
    """PyTorch traces functions with such tensors, also on a computer without a GPU."""
    torch = Torch().torch
    if not torch.backends.cuda.is_built():
        pytest.skip("needs a version of PyTorch for GPUs")
    from torch._subclasses import FakeTensorMode

    kept = dict(_arrays._on_gpu)
    with FakeTensorMode():
        alpha = torch.zeros(3, device="cuda")
        for aero in (
            nf.get_aero_from_kulfan_parameters(KULFAN_PARAMETERS, alpha, Re=1e6),
            nf.get_aero_from_coordinates(torch.zeros(50, 2, device="cuda"), alpha, Re=1e6),
        ):
            assert aero["CL"].device.type == "cuda" and aero["CL"].shape == (3,)
    assert _arrays._on_gpu == kept  # Later calls need tensors with numbers


@pytest.fixture
def cuda(monkeypatch):
    """
    PyTorch, where NeuralFoil has not used the GPU yet. GitHub's tests have no GPU, so run these
    tests on one before a release: ``pytest tests/inference -k cuda``.
    """
    torch = Torch().torch
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    monkeypatch.setattr(_arrays, "_on_gpu", {})
    return torch


def test_cuda_results_match_numpy(cuda):
    options = {"alpha": 3.0, "Re": 1e6, "include_boundary_layer": True}
    actual = nf.get_aero_from_coordinates(cuda.tensor(COORDINATES, device="cuda"), **options)
    expected = nf.get_aero_from_coordinates(COORDINATES, **options)
    for x, reference in zip(_leaves(actual), _leaves(expected), strict=True):
        assert x.device.type == "cuda"
        np.testing.assert_allclose(x.cpu(), reference, rtol=1e-9)


def _drag_and_gradient(torch, x, coordinates):
    """Of three airfoils that are `x` times as thick, at three angles that are `x` times as large."""
    x = x.detach().clone().requires_grad_()
    # Inputs of each kind: tensors, arrays of NumPy, and numbers
    weights = {key: np.stack([value] * 3, -1) for key, value in KULFAN_PARAMETERS.items()}
    alpha, mach = 3.0 * x, np.array([0.0, 0.1, 0.2])
    coordinates = coordinates * torch.stack([x**0, x], -1)[:, None]
    CD = (
        nf.get_aero_from_kulfan_parameters(weights, alpha, Re=1e6, mach=mach)["CD"]
        + nf.get_aero_from_coordinates(coordinates, alpha, Re=1e6, mach=mach)["CD"]
    )
    return CD.detach(), torch.autograd.grad(CD.sum(), x)[0]


@pytest.mark.parametrize("are_weights_there", [True, False])
def test_cuda_graph(cuda, are_weights_there):
    """A graph repeats the work on the GPU without Python, so nothing may wait for the GPU."""
    torch = cuda
    x = torch.tensor([0.7, 1.0, 1.3], device="cuda", dtype=torch.float64)
    coordinates = torch.tensor(COORDINATES, device="cuda")

    def function():
        return _drag_and_gradient(torch, x, coordinates)

    function()  # PyTorch itself cannot capture the first call of some functions
    if not are_weights_there:
        _arrays._on_gpu.clear()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = function()
    # Other data takes the memory that is free now: none that the graph still needs
    others = [torch.full((3,), math.nan, dtype=x.dtype).pin_memory() for _ in range(100)]
    x *= 1.1
    for _ in range(2):
        graph.replay()
        torch.testing.assert_close(outputs, function())
    del others


@pytest.mark.parametrize("mode", ["inference_mode", "func.grad", "func.vmap", "FakeTensorMode"])
def test_cuda_first_call_in_a_mode(cuda, mode):
    """What PyTorch does to the tensors of the first call must not stay with NeuralFoil's weights."""
    torch = cuda
    from torch._subclasses import FakeTensorMode

    x = torch.tensor([0.7, 1.0, 1.3], device="cuda", dtype=torch.float64)

    def CD(x):
        return nf.get_aero_from_kulfan_parameters(KULFAN_PARAMETERS, 3.0 * x, Re=1e6)["CD"]

    if mode == "inference_mode":
        with torch.inference_mode():
            CD(x)
    elif mode == "func.grad":
        torch.func.grad(lambda x: CD(x).sum())(x)
    elif mode == "func.vmap":
        torch.func.vmap(CD)(x)
    else:
        with FakeTensorMode() as fake:
            CD(fake.from_tensor(x))
    coordinates = torch.tensor(COORDINATES, device="cuda")
    actual = _drag_and_gradient(torch, x, coordinates)
    _arrays._on_gpu.clear()
    torch.testing.assert_close(actual, _drag_and_gradient(torch, x, coordinates))


@pytest.mark.parametrize("xtr_upper", [1e99, -1e99, 10**99, math.inf, np.array(0.7, dtype=object)])
def test_cuda_takes_the_same_numbers_as_the_cpu(cuda, xtr_upper):
    """Also numbers beyond single precision's range, which count as the limit."""
    on_gpu, on_cpu = (
        nf.get_aero_from_kulfan_parameters(
            KULFAN_PARAMETERS, cuda.tensor(3.0, device=device), Re=1e6, xtr_upper=xtr_upper
        )["CD"].item()
        for device in ("cuda", "cpu")
    )
    assert on_gpu == pytest.approx(on_cpu, rel=1e-5)


def test_cuda_first_call_after_the_main_thread(cuda):
    """A script's own threads can outlive its main thread. Then Python starts no thread pools."""
    script = """
import threading, torch, neuralfoil as nf, aerosandbox as asb
shape = asb.KulfanAirfoil("naca2412").kulfan_parameters
def work():
    threading.main_thread().join()
    print(nf.get_aero_from_kulfan_parameters(shape, torch.tensor(3.0, device="cuda"), 1e6)["CD"])
threading.Thread(target=work).start()
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert "cuda" in result.stdout, result.stderr


def test_cuda_keeps_only_constants(cuda):
    """
    NeuralFoil's own arrays stay on the GPU for later calls, and nobody can write to them. Other
    inputs take no more memory.
    """
    torch = cuda
    options = {"Re": 1e6, "include_boundary_layer": True}

    def results(scale):
        alpha = torch.tensor([1.0, 3.0], device="cuda")
        weights = {key: np.multiply(value, scale) for key, value in KULFAN_PARAMETERS.items()}
        coordinates = COORDINATES * [1.0, scale]
        yield from _leaves(nf.get_aero_from_kulfan_parameters(weights, alpha, **options))
        yield from _leaves(nf.get_aero_from_coordinates(coordinates, alpha, **options))
        alpha = alpha[:, None].expand(-1, 3)
        coordinates = torch.tensor(np.stack([coordinates] * 3), device="cuda")
        yield from _leaves(nf.get_aero_from_coordinates(coordinates, alpha, **options))

    expected = [x.clone() for x in results(1.0)]
    kept = dict(_arrays._on_gpu)
    assert kept
    for x in results(1.1):
        x.fill_(7.0)
    assert len(_arrays._on_gpu) == len(kept)
    assert all(_arrays._on_gpu[key] is value for key, value in kept.items())
    assert all(map(torch.equal, results(1.0), expected))


@pytest.mark.parametrize("output", OUTPUTS)
def test_complex_step_matches_casadi(output):
    symbol = ca.MX.sym("alpha")

    def function(alpha):
        return nf.get_aero_from_kulfan_parameters(KULFAN_PARAMETERS, alpha=alpha, Re=1e6)[output]

    gradient = ca.Function("gradient", [symbol], [ca.gradient(function(symbol), symbol)])
    with warnings.catch_warnings(action="error"):
        actual = _imaginary_part(function, np.array([-5.0, 3.0]), 1.0)
    np.testing.assert_allclose(actual, [float(gradient(-5.0)), float(gradient(3.0))], rtol=1e-9)


# The inputs and outputs of `__neuralfoil__()`, as `get_aero_from_kulfan_parameters()` says
SPECIFIED_INPUTS = (
    *(f"upper_weights_{i}" for i in range(8)),
    *(f"lower_weights_{i}" for i in range(8)),
    *("leading_edge_weight", "TE_thickness", "alpha", "Re", "mach"),
    *("n_crit", "xtr_upper", "xtr_lower"),
)
SPECIFIED_OUTPUTS = [
    *(((key,), 1) for key in ("analysis_confidence", "CL", "CD", "CM")),
    *((("transition", side), 1) for side in ("upper", "lower")),
    *(
        (("boundary_layer", side, key), 32)
        for side in ("upper", "lower")
        for key in ("theta", "H", "ue_over_vinf")
    ),
]


class Asks:
    """
    An array of another library whose type computes NeuralFoil in one step, as AeroSandbox's
    unknowns of an optimization do, in a block: here with NumPy, from NeuralFoil's public function,
    with the inputs and outputs as specified.
    """

    calls: ClassVar[list] = []

    def __init__(self, value):
        self.value = np.asarray(value, dtype=float)
        self.dtype = self.value.dtype

    def __array_namespace__(self, api_version=None):
        return ASKS_NAMESPACE

    def __getitem__(self, i):
        return Asks(self.value[i])

    def __neuralfoil__(self, inputs, model_size, include_boundary_layer, **options):
        Asks.calls.append((inputs, options))
        values = [v.value if isinstance(v, Asks) else v for v in inputs]
        x = dict(zip(SPECIFIED_INPUTS, values, strict=True))
        shape = {
            "upper_weights": [x[f"upper_weights_{i}"] for i in range(8)],
            "lower_weights": [x[f"lower_weights_{i}"] for i in range(8)],
            "leading_edge_weight": x["leading_edge_weight"],
            "TE_thickness": x["TE_thickness"],
        }
        conditions = {
            key: x[key] for key in ("alpha", "Re", "mach", "n_crit", "xtr_upper", "xtr_lower")
        }
        aero = nf.get_aero_from_kulfan_parameters(
            shape,
            **conditions,
            model_size=model_size,
            include_boundary_layer=include_boundary_layer,
        )
        outputs = SPECIFIED_OUTPUTS if include_boundary_layer else SPECIFIED_OUTPUTS[:6]
        columns = [_spec.get_key_path(aero, path) for path, _ in outputs]
        cases = np.shape(columns[0])
        return Asks(np.concatenate([np.reshape(c, (*cases, -1)) for c in columns], axis=-1))


ASKS_NAMESPACE = SimpleNamespace(
    asarray=lambda x, dtype=None: x if isinstance(x, Asks) else np.asarray(x, dtype=dtype),
    promote_types=np.promote_types,
    float32=np.float32,
)


@pytest.mark.parametrize("include_boundary_layer", [False, True])
@pytest.mark.parametrize("alpha", [3.0, [-5.0, 3.0, 12.0]], ids=["one case", "three cases"])
def test_a_type_that_computes_neuralfoil(include_boundary_layer, alpha):
    """
    A type with `__neuralfoil__()` gets the inputs, and gives the outputs, that
    `get_aero_from_kulfan_parameters()` specifies: the results have the keys and shapes of NumPy's.
    """
    Asks.calls.clear()
    options = dict(CONDITIONS, model_size="xsmall")
    options["include_boundary_layer"] = include_boundary_layer
    shape = dict(KULFAN_PARAMETERS, upper_weights=Asks(KULFAN_PARAMETERS["upper_weights"]))
    results = nf.get_aero_from_kulfan_parameters(shape, alpha=Asks(alpha), Re=1e6, **options)
    expected = nf.get_aero_from_kulfan_parameters(KULFAN_PARAMETERS, alpha=alpha, Re=1e6, **options)
    [(inputs, passed)] = Asks.calls
    assert _casadi_block.INPUT_NAMES == SPECIFIED_INPUTS and passed == {}
    assert [(f.key_path, math.prod(f.shape)) for f in _spec.SCHEMA.outputs] == SPECIFIED_OUTPUTS
    assert all(isinstance(x, Asks) for x in inputs[:8]) and not isinstance(inputs[8], Asks)
    np.testing.assert_array_equal(inputs[SPECIFIED_INPUTS.index("alpha")].value, alpha)
    leaves, expected_leaves = list(_leaves(results)), list(_leaves(expected))
    assert sorted(_keys(results)) == sorted(_keys(expected))
    for leaf, expected_leaf in zip(leaves, expected_leaves, strict=True):
        assert isinstance(leaf, Asks) and leaf.value.shape == np.shape(expected_leaf)
        np.testing.assert_allclose(leaf.value, expected_leaf, rtol=1e-12, atol=1e-15)


def test_a_type_that_declines_to_compute_neuralfoil(monkeypatch):
    """With `NotImplemented` from `__neuralfoil__()`, NeuralFoil computes in the inputs' library."""
    monkeypatch.setattr(Asks, "__neuralfoil__", lambda *args: NotImplemented)
    monkeypatch.setattr(main, "_evaluate_graph", lambda *args: "the steps")
    results = nf.get_aero_from_kulfan_parameters(KULFAN_PARAMETERS, alpha=Asks(3.0), Re=1e6)
    assert results == "the steps"


def _keys(tree, path=()):
    for key, value in tree.items():
        yield from _keys(value, (*path, key)) if isinstance(value, dict) else [(*path, key)]


@pytest.mark.parametrize("first", [True, False], ids=["double_first", "single_first"])
def test_jax_precision_changes_between_calls(first):
    """One function traced in both precisions: JAX 0.12 fails here for constant 64-bit indices."""
    jax = pytest.importorskip("jax")
    before = jax.config.jax_enable_x64

    def CL(alpha):
        return nf.get_aero_from_kulfan_parameters(
            KULFAN_PARAMETERS, alpha=alpha, Re=1e6, model_size="xsmall"
        )["CL"]

    alpha = np.arange(3.0)
    try:
        for double, transform in ((first, jax.jit), (not first, jax.vmap)):
            jax.config.update("jax_enable_x64", double)
            np.testing.assert_allclose(
                transform(CL)(jax.numpy.asarray(alpha)), CL(alpha), rtol=1e-4
            )
    finally:
        jax.config.update("jax_enable_x64", before)
