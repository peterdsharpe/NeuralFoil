"""NeuralFoil as one block in a CasADi optimization, as in AeroSandbox's NeuralFoil block.

CasADi evaluates large matrix products slowly, and builds and evaluates their Hessians more slowly
still. So for inputs that depend on the variables or parameters of a ``casadi.Opti``,
``get_aero_from_kulfan_parameters()`` adds NeuralFoil to the graph as a single node: a
``casadi.Callback``, which computes values, Jacobians and Hessians with NumPy. Other graphs of CasADi
keep NeuralFoil's own graph, so that users can still expand their functions to SX, generate C code,
and save them, which CasADi cannot do with a Callback.

So in an Opti, CasADi cannot compile a problem with NeuralFoil: ``jit=True`` and the C code of
``opti.to_function(...).generate()`` fail when they are compiled, and a function from
``serialize()`` cannot be loaded. AeroSandbox 4.4 and later turn ``jit`` off by themselves. For
NeuralFoil's graph instead, build it from plain ``casadi.MX`` symbols in place of the Opti's
variables, as a ``casadi.Function``, and call that function with the variables.

The computation is written as steps on a recorder ``s``, which computes each variable with its
slopes along the active inputs, and records the steps for the Hessian (``_Sweep``). The steps use
only the recorder's primitives: ``s.input``, ``s.linear``, ``s.elementwise`` (with the first, second
and third derivatives), ``s.square``, ``s.squareplus``, ``s.multiply`` and ``s.add``. AeroSandbox
calls the same steps with its own recorders, and adds its own outputs on the same sweep:

- ``INPUT_NAMES``: the inputs, one column each, in this order;
- ``encode_inputs(s, inputs) -> x``: the inputs of the network;
- ``network(s, x, model_size, ...) -> Latent``: its outputs, fused with their mirror image;
- ``decode_outputs(s, latent, inputs, model_size) -> Outputs``: the physical outputs;
- ``graph(columns, model_size, ...)``: the same outputs as NeuralFoil's own graph of CasADi.

AeroSandbox 5.0 calls these steps while NeuralFoil's version is below 0.5, and NeuralFoil's public
functions from 0.5 on. So keep the recorder's primitives and the steps' signatures through all of
0.4.x, and change them only in 0.5.

Everything comes from NeuralFoil's loaded network, so it holds for each size and for any trained
network. The tests hold values and derivatives equal to those of CasADi's own graph.
"""

import functools
import re
import threading
from collections.abc import Iterable, Sequence
from typing import Any, Generic, NamedTuple, Protocol, TypeVar

import casadi as cas
import numpy as np

from neuralfoil import _core, _spec


def _input_names() -> tuple[str, ...]:
    names = []
    for field in _spec.SCHEMA.inputs:
        name = field.key_path[-1]
        names += [f"{name}_{i}" for i in range(field.shape[0])] if field.shape else [name]
    return tuple(names)


INPUT_NAMES: tuple[str, ...] = _input_names()
"""The inputs, in their order: 8 upper and 8 lower weights, "leading_edge_weight", "TE_thickness",
"alpha" (degrees), "Re", "mach", "n_crit", "xtr_upper", "xtr_lower"."""
N_INPUTS = len(INPUT_NAMES)
OUTPUT_FIELDS: tuple[_spec.Field, ...] = _spec.SCHEMA.outputs
"""The fields of the outputs, in their order. Without the boundary layer, only the first six."""
_UE = np.r_[
    _spec.OUTPUT_SLICES["boundary_layer", "upper", "ue_over_vinf"],
    _spec.OUTPUT_SLICES["boundary_layer", "lower", "ue_over_vinf"],
]
_THETA = np.r_[
    _spec.OUTPUT_SLICES["boundary_layer", "upper", "theta"],
    _spec.OUTPUT_SLICES["boundary_layer", "lower", "theta"],
]
_H = np.r_[
    _spec.OUTPUT_SLICES["boundary_layer", "upper", "H"],
    _spec.OUTPUT_SLICES["boundary_layer", "lower", "H"],
]
# The most points in one block. With more, arrays can exceed 32 MB. Then, Linux provides new memory
# for each of them, which takes longer than the computation.
N_POINTS = 300
# and the most memory of the largest arrays of a run, [point, 1 + active input, width]: with fewer
# points, they stay in the cache of a core, so each point costs less
CHUNK_BYTES = 2**21


class Variable(Protocol):
    """A variable of a recorder: its value [point, entry], and its derivatives."""

    @property
    def value(self) -> np.ndarray: ...


V = TypeVar("V", bound=Variable)


class Recorder(Protocol):
    """
    The primitives of a recorder, such as `_Sweep`, that the steps of NeuralFoil use. Each takes and
    returns variables of the recorder's own kind.

    A recorder can also have `has_third_derivatives = False`: then the steps pass None for the
    dddy of `elementwise()`, and save the time to compute them. Without it, they pass them.
    """

    def input(self, value: np.ndarray, slopes: np.ndarray) -> Any: ...

    def linear(self, x: Any, W: np.ndarray, b: Any = 0.0) -> Any:
        """Return x @ W + b, or this for each part of x, if it is several times as long as W."""
        ...

    def elementwise(self, x: Any, y: np.ndarray, dy: np.ndarray, ddy: Any, dddy: Any) -> Any: ...

    def square(self, x: Any) -> Any: ...

    def squareplus(self, x: Any) -> Any: ...

    def multiply(self, x: Any, y: Any) -> Any: ...

    def add(self, *terms: Any) -> Any: ...


def _multiply(x: np.ndarray, W: np.ndarray) -> np.ndarray:
    """
    Return x @ W along the last axis of x. If this is several times as long as W, multiply each part
    of it with W.

    This takes small blocks of rows and columns, for which OpenBLAS does not start threads (up to
    2^18 multiplications). In these short products, threads would mostly wait for each other.
    """
    n_in, n_out = W.shape
    rows = x.reshape(-1, n_in)
    result = np.empty((len(rows), n_out))
    n_columns = 64
    n_rows = max(1, 2**18 // (n_in * n_columns))
    n = len(rows) // n_rows * n_rows  # The rows in full blocks
    for i in range(0, n_out, n_columns):
        columns = slice(i, i + n_columns)
        if n > 0:
            np.matmul(
                rows[:n].reshape(-1, n_rows, n_in),
                W[:, columns],
                out=result[:n].reshape(-1, n_rows, n_out)[:, :, columns],
            )
        if n < len(rows):
            np.matmul(rows[n:], W[:, columns], out=result[n:, columns])
    return result.reshape(*x.shape[:-1], x.shape[-1] // n_in * n_out)


def _times(g, a):
    """
    Return g * a, but 0 where the sensitivity g is 0, as in CasADi's graph, where an output that
    nobody reads adds nothing. So, an output that overflows to inf, such as CD, does not make NaN
    of the derivatives of the others.
    """
    return np.where(g == 0, 0.0, g * a)


class _Variable(NamedTuple):
    """Values [point, entry] in a `_Sweep`, with their slopes [point, input, entry]."""

    value: np.ndarray
    slopes: np.ndarray
    index: int


class _Sweep:
    """
    A computation in NumPy that is recorded, to get its second derivatives.

    Each method takes variables and returns a new one, with its value and slopes. Then `hessian()`
    goes backwards through these steps and sums up their curvatures.
    """

    has_third_derivatives = False  # Whether `elementwise()` takes dddy, see `Recorder`

    def __init__(self):
        self.steps = []
        self.nbytes = 0

    def _add(self, value, slopes, pull_back, curvatures=(), kept=()) -> _Variable:
        """
        Record a step. `pull_back` turns sensitivities to its value into those to earlier variables,
        as pairs (index, sensitivity), with a function `times` for their products. Each curvature (c, dx, dy) stands for a term c * dx * dy of
        the second-order change of its value. `kept` are other arrays that these hold.
        """
        self.steps.append((pull_back, curvatures))
        self.nbytes += sum(np.asarray(a).nbytes for a in (value, slopes, *kept))
        return _Variable(value, slopes, len(self.steps) - 1)

    def input(self, value: np.ndarray, slopes: np.ndarray) -> _Variable:
        return self._add(value, slopes, lambda g, times: [])

    def linear(self, x: _Variable, W: np.ndarray, b: Any = 0.0) -> _Variable:
        """Return x @ W + b, or this for each part of x, see `_multiply()`."""
        i = x.index
        return self._add(
            _multiply(x.value, W) + b,
            _multiply(x.slopes, W),
            lambda g, times: [(i, _multiply(g, W.T))],
        )

    def elementwise(self, x: _Variable, y, dy, ddy, dddy=None) -> _Variable:
        """Return y, an elementwise function of x with the derivatives dy and ddy (and dddy)."""
        i = x.index
        return self._add(
            y,
            x.slopes * dy[:, None],
            lambda g, times: [(i, times(g, dy))],
            [(ddy, x.slopes, x.slopes)],
            kept=(dy, ddy),
        )

    def square(self, x: _Variable) -> _Variable:
        return self.elementwise(x, x.value**2, 2 * x.value, 2.0, 0.0)

    def squareplus(self, x: _Variable) -> _Variable:
        """Return NeuralFoil's activation function, (x + sqrt(x^2 + 1)) / 2, as `_core` does."""
        r = np.sqrt(x.value * x.value + 1)
        y = _core.squareplus(x.value)
        r3 = r * r * r
        return self.elementwise(x, y, y / r, 0.5 / r3)  # The Hessian needs no third derivatives

    def multiply(self, x: _Variable, y: _Variable) -> _Variable:
        return self._add(
            x.value * y.value,
            x.slopes * y.value[:, None] + y.slopes * x.value[:, None],
            lambda g, times: [(x.index, times(g, y.value)), (y.index, times(g, x.value))],
            [(1.0, x.slopes, y.slopes), (1.0, y.slopes, x.slopes)],
        )

    def add(self, *terms: _Variable) -> _Variable:
        indices = [x.index for x in terms]
        return self._add(
            sum(x.value for x in terms),
            sum(x.slopes for x in terms),
            lambda g, times: [(i, g) for i in indices],
        )

    def hessian(self, g: np.ndarray) -> np.ndarray:
        """Return the Hessian [point, input, input] of the sum of g times the last variable."""
        H = self._hessian(g, safe=False)
        if not np.all(np.isfinite(H)):  # Rare: then the outputs that nobody reads add nothing
            H = self._hessian(g, safe=True)
        return H

    def _hessian(self, g: np.ndarray, safe: bool) -> np.ndarray:
        """`hessian()`, in which products with sensitivities of 0 are 0 if `safe`, see `_times()`."""
        times = _times if safe else np.multiply
        sensitivities: list[Any] = [0.0] * (len(self.steps) - 1) + [g]
        H: Any = 0.0
        for pull_back, curvatures in reversed(self.steps):
            g = sensitivities.pop()
            for i, g_i in pull_back(g, times):
                sensitivities[i] = sensitivities[i] + g_i
            for c, dx, dy in curvatures:
                w = times(g, c)[:, None]
                if safe:
                    dy = np.where(w == 0, 0.0, dy)  # So that w * dx * dy is 0 where w is 0
                H = H + np.vecdot(times(w, dx)[:, :, None], dy[:, None])
        return H


class _Matrices(NamedTuple):
    """The weights of a network for `_Sweep.linear()`, of the inputs [point, entry] from the left."""

    first: tuple[np.ndarray, np.ndarray]  # To the first layer of both halves, see `network()`
    blocks: list[
        tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
    ]  # Of each half
    output: tuple[np.ndarray, np.ndarray]  # From both halves, to the fused outputs
    whitener: tuple[np.ndarray, np.ndarray]  # To the whitened distance from the training data
    distance: np.ndarray  # From the squares of that to the outputs
    theta_denominator_floor: float


@functools.cache
def _matrices(model_size: str) -> _Matrices:
    from neuralfoil.main import _load_model

    model = _load_model(model_size)
    layers = [(W.T.astype(float), b.astype(float)) for W, b in model.layers]
    (W, b), *_, (W_out, b_out) = layers
    flip = _spec.OUTPUT_FLIP.matrix
    W_out, b_out = np.vstack([W_out, W_out @ flip]) / 2, (b_out + b_out @ flip) / 2

    # The confidence is lower by (|whitener @ (x - mean)|^2 + offset) / (2 * N_INPUTS)
    distribution, confidence = model.distribution, _spec.OUTPUT_SLICES["analysis_confidence",]
    whitener = distribution["confidence_input_whitener_scaled"].T
    mean = distribution["confidence_mean_inputs_scaled"]
    distance = np.zeros((_spec.N_INPUTS, _spec.N_OUTPUTS))
    distance[:, confidence] = -1 / (2 * _spec.N_INPUTS)
    b_out[confidence] -= distribution["confidence_distance_offset"] / (2 * _spec.N_INPUTS)
    return _Matrices(
        first=(np.hstack([W, _spec.INPUT_FLIP.matrix @ W]), np.tile(b, 2)),
        blocks=list(_core.residual_blocks([(W, np.tile(b, 2)) for W, b in layers])),
        output=(W_out, b_out),
        whitener=(whitener, -mean @ whitener),
        distance=distance,
        theta_denominator_floor=model.theta_denominator_floor,
    )


def _select(pairs: Iterable[tuple[int, int]], n_in: int, n_out: int) -> np.ndarray:
    """Return the matrix that copies the input column i to the output column j, for each (i, j)."""
    W = np.zeros((n_in, n_out))
    for i, j in pairs:
        W[i, j] = 1
    return W


def _input_column(name: str) -> int:
    return INPUT_NAMES.index(name)


def _encoder() -> np.ndarray:
    """The matrix from the inputs to the columns of the network's inputs, which then take functions."""
    pairs, i = [], 0
    for field in _spec.SCHEMA.inputs:
        latent = range(
            _spec.INPUT_SLICES[field.key_path].start, _spec.INPUT_SLICES[field.key_path].stop
        )
        if field.shape:
            pairs += zip(range(i, i + field.shape[0]), latent, strict=True)
        else:
            pairs += [(i, j) for j in latent]  # The functions of alpha
        i += field.shape[0] if field.shape else 1
    return _select(pairs, N_INPUTS, _spec.N_INPUTS)


_ENCODER = _encoder()
# The columns that `_core.encode_inputs()` limits, the trailing-edge thickness, n_crit and the
# forced transitions, with the scale and the shift before the limit, and the limits (none above, inf)
_LIMITED = [
    _spec.INPUT_SLICES[key_path].start
    for key_path in [
        ("kulfan_parameters", "TE_thickness"),
        ("n_crit",),
        ("xtr_upper",),
        ("xtr_lower",),
    ]
]
_LIMITS = np.array(
    [
        [_spec.TE_THICKNESS_SCALE, 1 / _spec.N_CRIT_SCALE, 1.0, 1.0],
        [0.0, -_spec.N_CRIT_CENTER / _spec.N_CRIT_SCALE, 0.0, 0.0],
        [0.0, _core.N_CRIT_LIMIT, _core.XTR_LIMITS[0], _core.XTR_LIMITS[0]],
        [np.inf, np.inf, _core.XTR_LIMITS[1], _core.XTR_LIMITS[1]],
    ]
)
# The same limits of the inputs themselves. No limit above is a large number here, so that inf, whose
# derivatives are NaN, is not within them.
_WITHIN_LIMITS = np.array([[0.0, 0.0, 0.0, 0.0], [1e9, 1e9, 1.0, 1.0]])


def encode_inputs(s: Recorder, inputs: V) -> V:
    """
    Return the inputs of the network [point, 26] for the `inputs` [point, 24], as
    `neuralfoil._core.encode_inputs()` does, also beyond the physical limits.
    """
    u = s.linear(inputs, _ENCODER)
    v = np.asarray(u.value)
    slices = _spec.INPUT_SLICES

    def column(*key_path: str) -> np.ndarray:
        return v[:, slices[key_path].start]

    alpha, Re = column("alpha"), column("Re")
    # As usual, every point is within the limits, which then return the inputs, with a slope of 1
    limited, (lowest, highest) = v[:, _LIMITED], _WITHIN_LIMITS
    within_limits = bool(((limited >= lowest) & (limited <= highest)).all())
    y = np.array(  # With `.T`, this takes less time than `np.stack(..., axis=-1)`
        _core.encode_inputs(
            {
                "upper_weights": v.T[slices["kulfan_parameters", "upper_weights"]],
                "lower_weights": v.T[slices["kulfan_parameters", "lower_weights"]],
                "leading_edge_weight": column("kulfan_parameters", "leading_edge_weight"),
                "TE_thickness": column("kulfan_parameters", "TE_thickness"),
            },
            alpha=alpha,
            Re=Re,
            mach=column("mach"),
            n_crit=column("n_crit"),
            xtr_upper=column("xtr_upper"),
            xtr_lower=column("xtr_lower"),
            within_limits=within_limits,
        )
    ).T.copy()  # Contiguous for each point, for the matrix products
    third = getattr(s, "has_third_derivatives", True)
    dy, ddy, dddy = np.ones_like(y), np.zeros_like(y), np.zeros_like(y) if third else None

    # The derivatives of `_core.limit(scale * x + shift, lower, upper)`, of all columns at once
    scale, shift, lower, upper = _LIMITS
    if within_limits:
        dy[:, _LIMITED] = scale
    else:
        derivatives = _limit_derivatives(scale * limited + shift, lower, upper, third=third)
        for d, d_limit, order in zip((dy, ddy, dddy), derivatives, (1, 2, 3), strict=True):
            if d is not None:
                d[:, _LIMITED] = scale**order * d_limit

    # sin(2a), cos(a) and 1 - cos(a)^2, of a in degrees
    k = np.pi / 180
    sin, cos = np.sin(k * alpha), np.cos(k * alpha)
    sin_2a, cos_2a = np.sin(2 * k * alpha), np.cos(2 * k * alpha)
    a = slices["alpha",].start
    dy[:, a : a + 3] = np.array([2 * k * cos_2a, -k * sin, k * sin_2a]).T
    ddy[:, a : a + 3] = np.array([-4 * k**2 * sin_2a, -(k**2) * cos, 2 * k**2 * cos_2a]).T
    if third:
        dddy[:, a : a + 3] = np.array([-8 * k**3 * cos_2a, k**3 * sin, -4 * k**3 * sin_2a]).T

    column = slices["Re",].start
    dy[:, column] = 1 / (_spec.LN_RE_SCALE * Re)
    ddy[:, column] = -1 / (_spec.LN_RE_SCALE * Re**2)
    if third:
        dddy[:, column] = 2 / (_spec.LN_RE_SCALE * Re**3)
    return s.elementwise(u, y, dy, ddy, dddy)


def _at_least_derivatives(x: np.ndarray, lower: float, inside: bool, third=True) -> tuple:
    """
    The derivatives of `_core._at_least()`, as CasADi's graph of it has them at the switches. The
    third is None unless `third`.
    """
    w, u = _core.LIMIT_WIDTH, x - lower
    if inside:
        is_blend = ~(u < 0) & ~(u >= w)  # NaN counts as in the blend, as in the graph
        d1 = np.where(u >= w, 1.0, np.where(is_blend, 4 * u / w - 3 * u**2 / w**2, 0.0))
        d2, d3 = (4 / w - 6 * u / w**2), -6 / w**2
    else:
        is_blend = ~(u < -w) & ~(u >= 0)
        d1 = np.where(u >= 0, 1.0, np.where(is_blend, (u + w) * (3 * u + w) / w**2, 0.0))
        d2, d3 = (6 * u + 4 * w) / w**2, 6 / w**2
    return d1, np.where(is_blend, d2, 0.0), np.where(is_blend, d3, 0.0) if third else None


def _limit_derivatives(x: np.ndarray, lower=None, upper=None, inside=False, third=True) -> tuple:
    """The first three derivatives of `_core.limit()`, the third None unless `third`."""
    d1, d2, d3 = np.ones_like(x), np.zeros_like(x), np.zeros_like(x) if third else None
    if lower is not None and upper is not None:
        # As usual, no point in a blend, where `_at_least()` has u in [-w, 0), or [0, w) inside:
        # then the slope is 1 within the limits and 0 beyond, and the higher derivatives 0
        # upper - x stands for upper - limit(x): they differ only for x below lower, and give the same
        # answer there for limits at least LIMIT_WIDTH apart, as all of NeuralFoil's are
        w, u, u_upper = _core.LIMIT_WIDTH, x - lower, upper - x
        start, stop = (0.0, w) if inside else (-w, 0.0)
        if np.all(((u < start) | (u >= stop)) & ((u_upper < start) | (u_upper >= stop))):
            return np.where((u >= stop) & (u_upper >= stop), 1.0, 0.0), d2, d3
    if lower is not None:
        d1, d2, d3 = _at_least_derivatives(x, lower, inside, third)
    if upper is not None:
        mirror = -_core.limit(x, lower, inside=inside)
        e1, e2, e3 = _at_least_derivatives(mirror, -upper, inside, third)
        e2 = -e2  # Of the mirror image, -_at_least(-x)
        if third:
            d3 = e3 * d1**3 + 3 * e2 * d1 * d2 + e1 * d3
        d1, d2 = e1 * d1, e2 * d1**2 + e1 * d2
    return d1, d2, d3


class Latent(NamedTuple, Generic[V]):
    """The outputs of the network, fused with their mirror image."""

    outputs: V
    """[point, 6 or 198]: the network's outputs for `OUTPUT_FIELDS`, with the confidence lowered for
    the distance to the training data. Unlike `neuralfoil._core.evaluate_fused()`, this leaves the
    limit of the transitions to `decode_outputs()`."""
    ue_over_vinf: V | None
    """[point, 64]: the edge velocities at the stations of the upper side and then of the lower one,
    if asked for. As decoded, too."""
    x: V
    """[point, 26]: the inputs of the network, from which `decode_outputs()` finds where the sides
    of the airfoil cross."""


def network(
    s: Recorder,
    x: V,
    model_size: str,
    *,
    include_boundary_layer: bool = False,
    include_ue_over_vinf: bool = False,
) -> Latent[V]:
    """
    Evaluate the network for the inputs `x` of `encode_inputs()`, as `neuralfoil._core` does. Its
    first half takes the airfoil, and its second half the same airfoil upside down, in the same
    matrix products.
    """
    m = _matrices(model_size)
    h = branch = s.squareplus(s.linear(x, *m.first))
    for i, (first, second) in enumerate(m.blocks):
        if i > 0:
            branch = s.squareplus(h)
        branch = s.squareplus(s.linear(branch, *first))
        h = s.add(h, s.linear(branch, *second))

    columns = slice(None) if include_boundary_layer else slice(_spec.N_SCALAR_OUTPUTS)
    (W, b), distance = m.output, m.distance[:, columns]
    outputs = s.add(
        s.linear(h, W[:, columns], b[columns]),
        s.linear(s.square(s.linear(x, *m.whitener)), distance),
    )
    ue_over_vinf = s.linear(h, W[:, _UE], b[_UE]) if include_ue_over_vinf else None
    return Latent(outputs, ue_over_vinf, x)


class Outputs(NamedTuple, Generic[V]):
    """The physical outputs of NeuralFoil."""

    outputs: V
    """[point, 6 or 198]: the outputs in the order of `OUTPUT_FIELDS`, as
    `neuralfoil._core.decode_outputs()` gives them."""
    ue_over_vinf: V | None
    """[point, 64]: the edge velocities at the stations of the upper side and then of the lower one,
    if `network()` gave them."""


class _Decoder(NamedTuple):
    """The constant matrices of `decode_outputs()` for `linear()`, of the inputs from the left."""

    mach: np.ndarray  # From the inputs to the Mach number
    total: np.ndarray  # The sum of the terms of the crossings
    to_confidence: np.ndarray  # From the factor of the confidence to its column of Q
    constant: np.ndarray  # The other factors in Q
    # With the boundary layer:
    ue: np.ndarray | None  # From the outputs to the edge velocities
    Re: np.ndarray | None  # From the inputs to the Reynolds number, at each station
    to_theta: (
        np.ndarray | None
    )  # From the factors of the momentum thicknesses to their columns of Q


@functools.cache
def _decoder(n_outputs: int) -> _Decoder:
    confidence = _spec.OUTPUT_SLICES["analysis_confidence",].start
    constant = np.ones(n_outputs)
    constant[confidence] = 0
    ue = Re = to_theta = None
    if n_outputs > _spec.N_SCALAR_OUTPUTS:  # With the boundary layer
        constant[_THETA] = 0
        n = len(_UE)  # The stations of both sides
        ue = _select(zip(_UE, range(n), strict=True), n_outputs, n)
        Re = _select([(_input_column("Re"), j) for j in range(n)], N_INPUTS, n)
        to_theta = _select(enumerate(_THETA), n, n_outputs)
    return _Decoder(
        mach=_select([(_input_column("mach"), 0)], N_INPUTS, 1),
        total=np.ones((len(_core.CROSSING_X_POINTS), 1)),
        to_confidence=_select([(0, confidence)], 1, n_outputs),
        constant=constant,
        ue=ue,
        Re=Re,
        to_theta=to_theta,
    )


def decode_outputs(s: Recorder, latent: Latent[V], inputs: V, model_size: str) -> Outputs[V]:
    """
    Return the physical outputs of the network's `latent` ones, for the `inputs` of
    `encode_inputs()`, as `neuralfoil._core.evaluate_fused()` and `decode_outputs()` do. Each output
    is a function of its own latent one, P, times a factor Q, which the Mach number and the Reynolds
    number give: the confidence and the momentum thicknesses.
    """
    y = np.asarray(latent.outputs.value)
    n_outputs = y.shape[1]
    include_boundary_layer = n_outputs > _spec.N_SCALAR_OUTPUTS
    slices = _spec.OUTPUT_SLICES
    P = np.empty_like(y)
    for key_path, value in _core.decode_fields(y, include_boundary_layer).items():
        P[:, slices[key_path]] = np.reshape(value, (len(y), -1))
    third = getattr(s, "has_third_derivatives", True)
    dP, ddP, dddP = np.ones_like(y), np.zeros_like(y), np.zeros_like(y) if third else None

    confidence = slices["analysis_confidence",].start
    t = np.tanh(y[:, confidence] / 2)  # The sigmoid is (1 + t) / 2
    dP[:, confidence] = (1 - t**2) / 4
    ddP[:, confidence] = -t * (1 - t**2) / 4
    if third:
        dddP[:, confidence] = -(1 - t**2) * (1 - 3 * t**2) / 8
    CL, CD, CM = slices["CL",].start, slices["CD",].start, slices["CM",].start
    dP[:, CL], dP[:, CM] = 1 / _spec.CL_SCALE, 1 / _spec.CM_SCALE
    powers = _spec.LN_CD_SCALE ** np.arange(1, 4)[:, None] * P[:, CD]
    for array, d_CD in zip((dP, ddP, dddP), powers, strict=True):
        if array is not None:
            array[:, CD] = d_CD
    transitions = slice(slices["transition", "upper"].start, slices["transition", "lower"].stop)
    P[:, transitions] = _core.limit_transitions(y[:, transitions])
    derivatives = _limit_derivatives(y[:, transitions], 0.0, 1.0, inside=True, third=third)
    for array, d_limit in zip((dP, ddP, dddP), derivatives, strict=True):
        if array is not None:
            array[:, transitions] = d_limit

    ### The confidence is lower beyond the Mach numbers of the training data, and for airfoils
    # whose sides cross. Where neither happens at any point, a factor is exactly 1 with derivatives
    # 0, also for active inputs, so its steps are left out, with the same results bit for bit. They
    # stay where P has inf or NaN, whose products with the factors' zero slopes are NaN.
    d = _decoder(n_outputs)
    factors = []
    is_finite = np.isfinite(P).all()
    if not (is_finite and np.all(_multiply(np.asarray(inputs.value), d.mach) < _spec.MAX_MACH)):
        mach = s.linear(inputs, d.mach)
        excess = np.asarray(mach.value) - _spec.MAX_MACH
        sd = _spec.MACH_STANDARD_DEVIATION
        e = _core._at_least_zero(excess) / sd
        f = _core.mach_factor(np.asarray(mach.value))
        factors.append(
            s.elementwise(
                mach,
                f,
                -2 * e / sd * f,
                np.where(excess < 0, 0.0, (4 * e**2 - 2) / sd**2 * f),
                (12 * e - 8 * e**3) / sd**3 * f if third else None,
            )
        )
    ### See `_core.crossing_factor()`. Crossings count from a / 600 on: the test leaves out the
    # factor below half of that, so that a recorder whose products round differently sees none.
    a = _core.CROSSING_ONSET
    thickness = _multiply(np.asarray(latent.x.value), _core.THICKNESS_MATRIX)
    if not (is_finite and np.all(thickness + _core.CROSSING_TOLERANCE > -a / 1200)):
        thickness = s.linear(latent.x, _core.THICKNESS_MATRIX, _core.CROSSING_TOLERANCE)  # Plus it
        u = -np.asarray(thickness.value)  # The crossing beyond it
        is_crossing = u > a / 600
        u = np.where(is_crossing, u, 1.0)
        exp, v = np.where(is_crossing, np.exp(-a / u), 0.0), a / u
        terms = s.elementwise(  # u^2 exp(-a / u), and its derivatives by the thickness, -d/du
            thickness,
            exp * u**2,
            -exp * (2 * u + a),
            exp * (2 + 2 * v + v**2),
            -exp * v**3 / u if third else None,
        )
        excess = s.linear(terms, d.total)
        e, s2 = np.asarray(excess.value), _core.CROSSING_SCALE**2
        f = 1 / (1 + e / s2)
        factors.append(
            s.elementwise(
                excess, f, -(f**2) / s2, 2 * f**3 / s2**2, -6 * f**4 / s2**3 if third else None
            )
        )

    Q = None  # Without factors and the boundary layer, 1
    if factors:
        factor = s.multiply(*factors) if len(factors) == 2 else factors[0]
        Q = s.linear(factor, d.to_confidence, d.constant)

    if include_boundary_layer:
        ### The boundary layer: (10^t - offset) / (sqrt(ue^2 + floor^2) * Re) and H_ref * exp(h)
        ln10, theta = np.log(10), P[:, _THETA] + _spec.RET_OFFSET
        theta_derivatives = ln10 * theta, ln10**2 * theta, ln10**3 * theta
        for array, d_theta in zip((dP, ddP, dddP), theta_derivatives, strict=True):
            if array is not None:
                array[:, _THETA], array[:, _H] = d_theta, P[:, _H]

        ue = s.linear(latent.outputs, d.ue)
        u, floor = np.asarray(ue.value), _matrices(model_size).theta_denominator_floor
        r = _core.theta_denominator(u, floor)
        one_over_denominator = s.elementwise(
            ue,
            1 / r,
            -u / r**3,
            (2 * u**2 - floor**2) / r**5,
            3 * u * (3 * floor**2 - 2 * u**2) / r**7 if third else None,
        )
        Re = s.linear(inputs, d.Re)
        R = np.asarray(Re.value)
        one_over_Re = s.elementwise(Re, 1 / R, -1 / R**2, 2 / R**3, -6 / R**4 if third else None)
        product = s.multiply(one_over_denominator, one_over_Re)
        if Q is None:
            Q = s.linear(product, d.to_theta, d.constant + d.to_confidence[0])
        else:
            Q = s.add(Q, s.linear(product, d.to_theta))

    outputs = s.elementwise(latent.outputs, P, dP, ddP, dddP)
    if Q is not None:
        outputs = s.multiply(outputs, Q)
    return Outputs(outputs, latent.ue_over_vinf)


def graph(
    columns: Sequence[Any], model_size: str, *, include_boundary_layer: bool = False
) -> cas.MX:
    """
    Return the outputs [point, 6 or 198] of `decode_outputs()` as NeuralFoil's own graph of CasADi,
    for one column (or number) per input in the order of `INPUT_NAMES`. This also has the higher
    derivatives. With the boundary layer, the outputs that nobody reads cost nothing.
    """
    from neuralfoil._arrays import join
    from neuralfoil.main import _evaluate_graph

    results = _evaluate_graph(join(*columns), model_size, include_boundary_layer)
    fields = OUTPUT_FIELDS if include_boundary_layer else _spec.SCALAR_OUTPUT_FIELDS
    return cas.horzcat(*[_spec.get_key_path(results, field.key_path) for field in fields])


class _NeuralFoil(NamedTuple):
    """NeuralFoil of one size, as the computation of a `_Block`."""

    model_size: str
    include_boundary_layer: bool
    name = "neuralfoil"
    n_inputs = N_INPUTS

    @property
    def n_outputs(self) -> int:
        return _spec.N_OUTPUTS if self.include_boundary_layer else _spec.N_SCALAR_OUTPUTS

    def run(self, X: bytes, n: int, active: tuple[int, ...]) -> tuple[_Variable, _Sweep]:
        """Evaluate n points, with the slopes along the `active` inputs."""
        s = _Sweep()
        values = np.frombuffer(X).reshape(N_INPUTS, n).T  # CasADi stores matrices by column
        slopes = np.broadcast_to(np.eye(N_INPUTS)[list(active)], (n, len(active), N_INPUTS))
        inputs = s.input(values, slopes)
        x = encode_inputs(s, inputs)
        latent = network(s, x, self.model_size, include_boundary_layer=self.include_boundary_layer)
        outputs = decode_outputs(s, latent, inputs, self.model_size).outputs
        return outputs, s

    def formulas(self, columns: list[cas.MX]) -> cas.MX:
        return graph(columns, self.model_size, include_boundary_layer=self.include_boundary_layer)


class _NewestRuns(threading.local):
    """Results of runs for their arguments, from the oldest to the newest. Each thread has its own."""

    def __init__(self):
        self.results = {}
        self.sweeps = {}  # The keys of the runs that keep their sweeps, from the oldest to the newest
        self.nbytes = 0  # Of the results with their inputs, so that no new run sums them all

    def get(self, X: bytes, n: int, model, active, needs_sweep=False) -> tuple:
        """
        Run, or reuse results: the optimizer asks for values, Jacobian and Hessian at the same
        inputs, one by one. The key has the exact bytes of the inputs.
        """
        key = X, n, model, active
        result = self.results.get(key)
        if result is None or (needs_sweep and result[1] is None):
            result = model.run(X, n, active)
            self._pop(key)
            self.results[key], self.sweeps[key] = result, None
            self.nbytes += len(X) + _nbytes(result)
            self._free_memory()
        return result

    def drop_sweep(self, X: bytes, n: int, model, active):
        """Free the sweep of a run, after its Hessian: the optimizer asks for one at each point."""
        key = X, n, model, active
        if key in self.sweeps:
            del self.sweeps[key]
            outputs, sweep = self.results[key]
            self.results[key] = outputs, None
            self.nbytes -= sweep.nbytes

    def _pop(self, key):
        """Forget a run, if there is one."""
        if key in self.results:
            self.sweeps.pop(key, None)
            self.nbytes -= len(key[0]) + _nbytes(self.results.pop(key))

    def clear(self):
        self.results.clear()
        self.sweeps.clear()
        self.nbytes = 0

    def _free_memory(self):
        """
        Keep the newest `MAX_RUNS` runs. While they take more than `MAX_BYTES`, free the sweeps from
        the oldest run on, and then whole runs. The newest run stays. Without their sweeps, runs
        still give values and slopes.
        """
        results, sweeps = self.results, self.sweeps
        while len(results) > MAX_RUNS:
            self._pop(next(iter(results)))
        newest = next(reversed(results))
        while self.nbytes > MAX_BYTES and next(iter(sweeps)) is not newest:
            self.drop_sweep(*next(iter(sweeps)))
        while self.nbytes > MAX_BYTES and len(results) > 1:
            self._pop(next(iter(results)))


def _nbytes(run: tuple) -> int:
    """The memory of a run: its outputs with their slopes, and its sweep."""
    outputs, sweep = run
    return outputs.value.nbytes + outputs.slopes.nbytes + (sweep.nbytes if sweep else 0)


def forget_runs() -> None:
    """Free the memory of the newest runs of the calling thread, such as after an optimization."""
    newest_runs.clear()


# The most memory that the newest runs of each thread keep, with their inputs, unless the newest
# alone takes more
MAX_BYTES = 5e8
# and the most runs: each also takes some memory that `_nbytes()` doesn't count. One iteration of
# an optimizer needs all of its runs, which can be many, as a run can have as few as 13 points.
MAX_RUNS = 4000
newest_runs = _NewestRuns()
_blocks = {}


def _get_block(*args) -> "_Block":
    """Return a block, a new one if necessary. CasADi needs these to stay alive, so all problems
    share them."""
    if args not in _blocks:
        _blocks.setdefault(args, _Block(*args))
    return _blocks[args]


class _Block(cas.Callback):
    """
    A computation for n points as a function of CasADi: the outputs Y for the inputs X, both
    [point, entry].

    Or, for weights g [point, output], the gradient by X of the sum of g * Y. Or, for either of
    these, its changes along some directions dX (and dg). From these, CasADi gets the Jacobian and
    the Hessian of an optimization problem.
    """

    def __init__(self, name, is_gradient: bool, n_directions: int, n: int, model, active: tuple):
        super().__init__()
        self.is_gradient, self.n_directions = is_gradient, n_directions
        self.key = n, model, active

        # CasADi also passes the result to its derivatives. They don't need it, so its sparsity is
        # empty there.
        X = cas.Sparsity.dense(n, model.n_inputs)
        Y = cas.Sparsity.dense(n, model.n_outputs)
        no_X, no_Y = cas.Sparsity(*X.shape), cas.Sparsity(*Y.shape)
        inputs, output, no_output = [X], Y, no_Y
        if is_gradient:
            inputs, output, no_output = [X, no_Y, Y], X, no_X
        if n_directions > 0:
            changes = [cas.repmat(s, 1, n_directions) for s in inputs]
            inputs = [*inputs, no_output, *changes]
            output = cas.repmat(output, 1, n_directions)
        self._inputs, self._output = inputs, output
        self.construct(name)

    has_forward = has_jac_sparsity = has_eval_buffer = lambda self, *args: True

    def has_reverse(self, nadj):
        return nadj == 1 or self.is_gradient or self.n_directions > 0

    def get_n_in(self):
        return len(self._inputs)

    def get_sparsity_in(self, i):
        return self._inputs[i]

    def get_sparsity_out(self, i):
        return self._output

    def get_jac_sparsity(self, oind, iind, symmetric):
        """Return which outputs depend on which inputs. The points do not depend on each other."""
        if self.n_directions > 0:
            return self._graph.jac_sparsity(oind, iind)
        n, model, active = self.key
        X, Y = cas.DM(1, model.n_inputs), cas.DM.ones(1, model.n_outputs)
        X[0, list(active)] = 1
        output, input = X if self.is_gradient else Y, (X, 0 * X, Y)[iind]
        return cas.kron(cas.sparsify(output.T @ input), cas.DM.eye(n)).sparsity()

    def get_forward(self, nfwd, name, inames, onames, opts):
        if self.n_directions > 0:
            return self._graph.forward(nfwd)
        return _get_block(name, self.is_gradient, nfwd, *self.key)

    def get_reverse(self, nadj, name, inames, onames, opts):
        if self.n_directions > 0:
            return self._graph.reverse(nadj)
        if not self.is_gradient:
            return _get_block(name, True, 0, *self.key)

        # Second derivatives are symmetric, so these are changes along directions again: of the
        # gradient and of the values
        forward = self.forward(nadj)
        inputs = [cas.MX.sym("x", forward.sparsity_in(i)) for i in range(5)]
        X, _, g, _, dX = inputs
        values = _get_block(self.key[1].name, False, 0, *self.key)
        dY = values.forward(nadj)(X, 0, dX)
        results = [forward(X, 0, g, 0, dX, 0, 0), cas.MX(*dY.shape), dY]
        return cas.Function(name, inputs, results)

    @functools.cached_property
    def _graph(self) -> cas.Function:
        """
        The same function as a graph of CasADi, for the still higher derivatives.

        These are rare: they occur if the objective or a constraint contains a derivative.
        """
        n, model, active = self.key
        inputs = [cas.MX.sym("x", s) for s in self._inputs]
        columns = [cas.MX.sym("x", n) for _ in range(model.n_inputs)]
        is_active = [i in active for i in range(model.n_inputs)]
        f = cas.Function("values", columns, [model.formulas(columns)], {"is_diff_in": is_active})
        f = cas.Function("values", inputs[:1], [f(*cas.horzsplit(inputs[0]))])
        f = f.reverse(1) if self.is_gradient else f
        result = f.forward(self.n_directions)(*inputs)
        return cas.Function(self.name(), inputs, [cas.densify(result)])

    def eval_buffer(self, arg, res):
        """Read the inputs and write the result in the memory of CasADi, where matrices are stored
        column by column."""
        n, model, active = self.key
        n_inputs, n_outputs, active = model.n_inputs, model.n_outputs, list(active)

        def read(i, n_columns):
            return np.frombuffer(arg[i]).reshape(-1, n_columns, n)

        with np.errstate(all="ignore"):  # The optimizer may try inputs that give NaN
            needs_sweep = self.is_gradient and self.n_directions > 0
            (Y, J, _), sweep = newest_runs.get(bytes(arg[0]), *self.key, needs_sweep=needs_sweep)
            if self.is_gradient:
                g = read(2, n_outputs)
                result = np.zeros((max(self.n_directions, 1), n_inputs, n))
                if self.n_directions > 0:
                    H, dX = sweep.hessian(g[0].T), read(4, n_inputs)[:, active]
                    newest_runs.drop_sweep(bytes(arg[0]), *self.key)
                    result[:, active] = np.einsum("nij,djn->din", H, dX)
                    g = read(6, n_outputs)  # From here on, the changes of g
                changes = np.einsum("nio,don->din", J, g)
                if not np.all(np.isfinite(changes)):  # Rare: then, as in `_Sweep.hessian()`,
                    is_read = np.any(g != 0, axis=0).T[:, None, :]  # [point, 1, output]
                    changes = np.einsum("nio,don->din", np.where(is_read, J, 0.0), g)
                result[:, active] += changes
            elif self.n_directions > 0:
                result = np.einsum("nio,din->don", J, read(2, n_inputs)[:, active])
            else:
                result = Y.T
        np.frombuffer(res[0])[:] = result.ravel()
        return 0


def is_in_optimization(inputs: Sequence[Any]) -> bool:
    """
    Return whether these depend on variables or parameters of a `casadi.Opti`.

    Other graphs of CasADi do not get a block. So, users can still expand their own functions to
    SX, generate C code from them, and save them, all of which CasADi cannot do with a Callback.
    """
    symbols = [x for x in inputs if isinstance(x, cas.MX)]
    return bool(symbols) and any(
        re.match(r"opti\d+_", symbol.name()) for symbol in cas.symvar(cas.veccat(*symbols))
    )


def evaluate(
    inputs: Sequence[Any], model_size: str, include_boundary_layer: bool
) -> dict[str, Any]:
    """
    Return the results of `neuralfoil._core.decode_outputs()` for the inputs of `INPUT_NAMES`, each
    a number, a NumPy vector, or a column of CasADi, with NeuralFoil as one block for each
    chunk of points, see `CHUNK_BYTES`.
    """
    from neuralfoil._arrays import _SHAPE_ERROR

    shape = np.broadcast_shapes(
        *[x.shape[:1] if isinstance(x, cas.MX) else np.shape(x) for x in inputs]
    )
    if len(shape) > 1:
        raise ValueError(_SHAPE_ERROR)
    n = shape[0] if shape else 1

    def column(x):
        if isinstance(x, cas.MX):
            return x * cas.DM.ones(n) if x.shape[0] == 1 else x
        return cas.DM(np.broadcast_to(np.asarray(x, dtype=float), (n,)))

    X = cas.horzcat(*map(column, inputs))
    active = tuple(i for i, x in enumerate(inputs) if isinstance(x, cas.MX))
    model = _NeuralFoil(model_size, include_boundary_layer)
    width = max(_matrices(model_size).first[0].shape[1], model.n_outputs)
    n_points = min(N_POINTS, max(1, CHUNK_BYTES // (8 * width * (1 + len(active)))))
    Y = cas.vertcat(
        *[
            _get_block(model.name, False, 0, x.shape[0], model, active)(x)
            for x in cas.vertsplit(X, n_points)
        ]
    )
    fields = OUTPUT_FIELDS if include_boundary_layer else _spec.SCALAR_OUTPUT_FIELDS
    return _spec.tree_from_key_paths(
        {field.key_path: Y[:, _spec.OUTPUT_SLICES[field.key_path]] for field in fields}
    )
