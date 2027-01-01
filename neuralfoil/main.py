from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from functools import cache, partial, wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, get_args

import numpy as np

from neuralfoil import _core, _numpy_inference, _spec
from neuralfoil._arrays import (
    Array,
    as_like,
    constant,
    full_precision,
    is_casadi,
    join,
    library,
    rows,
    stack_features,
)
from neuralfoil._artifact import ModelArtifact, load_model_artifact
from neuralfoil._compat import AeroResult, current_model_size, number_or_array
from neuralfoil._geometry import fit_kulfan_parameters

if TYPE_CHECKING:
    from aerosandbox import Airfoil, KulfanAirfoil
else:
    Airfoil = KulfanAirfoil = Any

ModelSize = Literal["xsmall", "small", "medium", "large", "xlarge"]
MODEL_SIZES: tuple[ModelSize, ...] = get_args(ModelSize)
"""The sizes of the networks, from the fastest to the most accurate: "xsmall", "small", "medium",
"large" (the default), and "xlarge"."""

_MODEL_DIR = Path(__file__).parent / "models"

bl_x_points = _spec.BL_X_POINTS
"""The 32 stations of the boundary layer on each side of an airfoil, as a fraction of the chord. They
are the centers of 32 equal steps: 0.016, 0.047, ..., 0.984."""


def _read_once(function: Callable) -> Callable:
    """Keep the results of a function that reads files, for later calls and as constants."""
    cached = cache(function)

    @wraps(function)
    def read(name: str) -> Any:
        return cached(name)

    # This is all that torch.compiler.assume_constant_result() does. torch.compile cannot trace
    # reading a file, and does not heed this mark on the result of `cache()` itself.
    read._dynamo_marked_constant = True
    return read


@_read_once
def _load_model(model_size: ModelSize) -> ModelArtifact:
    """Load one model artifact."""
    return load_model_artifact(_MODEL_DIR / f"nn-{model_size}.npz")


def get_aero_from_kulfan_parameters(
    kulfan_parameters: dict[str, float | Array],
    alpha: float | Array,
    Re: float | Array,
    *,
    mach: float | Array = 0.0,
    n_crit: float | Array = 9.0,
    xtr_upper: float | Array = 1.0,
    xtr_lower: float | Array = 1.0,
    model_size: ModelSize = "large",
    include_boundary_layer: bool = False,
) -> dict[str, Any]:
    """
    Predict the aerodynamics of an airfoil from its Kulfan (CST) parameters.

    See ``get_aero_from_airfoil()`` for the arguments that are not explained here, and for the range
    in which the results are valid.

    Args:
        kulfan_parameters: The shape of the airfoil, as a dictionary with these keys:

            - "upper_weights": Eight weights of the upper side, from leading to trailing edge.
            - "lower_weights": Eight weights of the lower side, from leading to trailing edge.
            - "leading_edge_weight": Weight of the leading-edge modification.
            - "TE_thickness": Thickness of the trailing edge, as a fraction of the chord.

            For several airfoils, the values are arrays, and the weights have the shape
            ``(8, n_airfoils)``.
        alpha: Angle of attack, in degrees.
        Re: Reynolds number.

    Returns:
        The same dictionary as ``get_aero_from_airfoil()``.

    Examples:
        >>> import aerosandbox as asb, neuralfoil as nf
        >>> shape = asb.Airfoil("naca4412").to_kulfan_airfoil().kulfan_parameters
        >>> aero = nf.get_aero_from_kulfan_parameters(shape, alpha=5, Re=1e6)
        >>> print(f"CL = {aero['CL']:.2f}, CD = {aero['CD']:.4f}")
        CL = 1.01, CD = 0.0078

    Notes:
        This part is for authors of array libraries. An array type can run NeuralFoil itself, in one
        step, as the variables of an AeroSandbox 5 optimization will. It then has a method
        ``__neuralfoil__(self, inputs, model_size, include_boundary_layer, **options)``. NeuralFoil
        finds the type by its ``__array_namespace__()``, as in the Python array API standard, or as
        a subclass of PyTorch's tensor. If no input is a matrix of CasADi, NeuralFoil calls the
        method of each such input in turn, and takes the first answer that is not
        ``NotImplemented``. Its arguments are:

        - ``inputs``: a list of 24 inputs, in this order: "upper_weights_0" to "upper_weights_7",
          "lower_weights_0" to "lower_weights_7", "leading_edge_weight", "TE_thickness", "alpha" (in
          degrees), "Re", "mach", "n_crit", "xtr_upper", "xtr_lower". Each is a number or an array,
          of NumPy or of the library. Their shapes can differ, and broadcast like NumPy arrays.
        - ``model_size``: one of ``MODEL_SIZES``.
        - ``include_boundary_layer``: a bool.
        - ``options``: none so far. Later versions may pass some, by name. A method that gets an
          option it does not know returns ``NotImplemented``.

        The method returns ``NotImplemented``, or an array with the shape of the inputs, broadcast
        together, and one more, last axis for the outputs. NeuralFoil takes them apart with
        ``y[..., i]`` and slices. They must equal what NeuralFoil computes itself:

        - 6 outputs: "analysis_confidence", "CL", "CD", "CM", and the transitions "upper" and
          "lower".
        - With the boundary layer, 192 more: "theta", "H" and "ue_over_vinf" of the upper side, each
          at the 32 stations, and then the same of the lower side.

        If every such input returns ``NotImplemented``, NeuralFoil computes in the library, as for
        JAX. The method, and the names and the order of the inputs and outputs, stay the same
        through all 0.4.x releases.
    """
    model_size = current_model_size(model_size)
    if model_size not in MODEL_SIZES:
        raise ValueError(f"Invalid {model_size=}. Must be one of {MODEL_SIZES}.")

    n = _spec.N_WEIGHTS_PER_SIDE
    weights = {key: rows(kulfan_parameters[key]) for key in ("upper_weights", "lower_weights")}
    for key, values in weights.items():
        if len(values) != n:
            raise ValueError(
                f"NeuralFoil's neural networks expect exactly {n} CST weights per side, but "
                f"`kulfan_parameters[{key!r}]` has {len(values)}. If your airfoil is parameterized "
                f"with a different CST resolution, refit it via "
                f"`aerosandbox.Airfoil.to_kulfan_airfoil(n_weights_per_side={n})`."
            )
    inputs = join(
        *weights["upper_weights"],
        *weights["lower_weights"],
        kulfan_parameters["leading_edge_weight"],
        kulfan_parameters["TE_thickness"],
        *(alpha, Re, mach, n_crit, xtr_upper, xtr_lower),
    )
    kulfan_parameters = {
        "upper_weights": inputs[:n],
        "lower_weights": inputs[n : 2 * n],
        "leading_edge_weight": inputs[2 * n],
        "TE_thickness": inputs[2 * n + 1],
    }
    alpha, Re, mach, n_crit, xtr_upper, xtr_lower = inputs[2 * n + 2 :]

    evaluate = _evaluate_graph
    if any(is_casadi(value) for value in inputs):
        from neuralfoil import _casadi_block

        if _casadi_block.is_in_optimization(inputs):  # One block in the graph, for speed
            evaluate = _casadi_block.evaluate
    elif any(hasattr(type(value), "__neuralfoil__") for value in inputs):
        evaluate = _evaluate_by_type
    results = evaluate(inputs, model_size, include_boundary_layer)
    output_fields = _spec.SCHEMA.outputs if include_boundary_layer else _spec.SCALAR_OUTPUT_FIELDS
    if library(inputs) is not np and not any(is_casadi(value) for value in inputs):
        return results  # JAX and PyTorch can only return plain dictionaries from traced functions
    return AeroResult(
        _spec.tree_from_key_paths(
            {
                field.key_path: number_or_array(_spec.get_key_path(results, field.key_path))
                for field in output_fields
            }
        ),
        evaluate_in_full=partial(
            get_aero_from_kulfan_parameters,
            kulfan_parameters,
            alpha=alpha,
            Re=Re,
            mach=mach,
            n_crit=n_crit,
            xtr_upper=xtr_upper,
            xtr_lower=xtr_lower,
            model_size=model_size,
            include_boundary_layer=True,
        ),
    )


def _evaluate_by_type(
    inputs: list[Array], model_size: str, include_boundary_layer: bool
) -> dict[str, Any]:
    """
    Let the type of an input compute NeuralFoil in one step, as AeroSandbox's unknowns of an
    optimization do, with exact derivatives, or else evaluate the graph.

    The method ``__neuralfoil__()`` of the type is specified in ``get_aero_from_kulfan_parameters()``:
    it gets the inputs as `join()` gives them, in the order of `_casadi_block.INPUT_NAMES`, and
    returns the outputs of `_casadi_block.decode_outputs()`, in the order of `OUTPUT_FIELDS`. So
    NeuralFoil needs no import of the library.
    """
    for value in inputs:
        method = getattr(type(value), "__neuralfoil__", None)
        if method is None:
            continue
        y = method(value, inputs, model_size, include_boundary_layer)
        if y is NotImplemented:
            continue
        fields = _spec.SCHEMA.outputs if include_boundary_layer else _spec.SCALAR_OUTPUT_FIELDS
        leaves = {}
        for field in fields:
            part = _spec.OUTPUT_SLICES[field.key_path]
            leaves[field.key_path] = y[..., part if field.shape else part.start]
        return _spec.tree_from_key_paths(leaves)
    return _evaluate_graph(inputs, model_size, include_boundary_layer)


def _evaluate_graph(
    inputs: list[Array], model_size: str, include_boundary_layer: bool
) -> dict[str, Any]:
    """Evaluate NeuralFoil in the library of the inputs, given in the order of `_casadi_block.INPUT_NAMES`."""
    model = _load_model(model_size)
    n = _spec.N_WEIGHTS_PER_SIDE
    kulfan_parameters = {
        "upper_weights": inputs[:n],
        "lower_weights": inputs[n : 2 * n],
        "leading_edge_weight": inputs[2 * n],
        "TE_thickness": inputs[2 * n + 1],
    }
    alpha, Re, mach, n_crit, xtr_upper, xtr_lower = inputs[2 * n + 2 :]

    x = stack_features(
        _core.encode_inputs(
            kulfan_parameters=kulfan_parameters,
            alpha=alpha,
            Re=Re,
            mach=mach,
            n_crit=n_crit,
            xtr_upper=xtr_upper,
            xtr_lower=xtr_lower,
        )
    )
    xp = library(x)
    scalar_output = not include_boundary_layer
    if xp is np:
        y_fused = _numpy_inference.evaluate_model(x, model, scalar_output=scalar_output)
    else:
        layers = [(constant(weight, x), constant(bias, x)) for weight, bias in model.layers]
        output_flip = _spec.OUTPUT_FLIP
        if scalar_output:
            output_weight, output_bias = layers[-1]
            layers[-1] = (
                output_weight[: _spec.N_SCALAR_OUTPUTS],
                output_bias[: _spec.N_SCALAR_OUTPUTS],
            )
            output_flip = _spec.SCALAR_OUTPUT_FLIP
        with full_precision(x):
            y_fused = _core.evaluate_fused(
                x,
                layer_weights_and_biases=layers,
                input_distribution={  # torch.compile cannot search a constant dictionary for a key
                    "confidence_mean_inputs_scaled": constant(
                        model.distribution["confidence_mean_inputs_scaled"], x
                    ),
                    "confidence_input_whitener_scaled": constant(
                        model.distribution["confidence_input_whitener_scaled"], x
                    ),
                    "confidence_distance_offset": model.distribution["confidence_distance_offset"],
                },
                output_flip=output_flip,
            )

    results = _core.decode_outputs(
        y_fused,
        Re,
        mach,
        include_boundary_layer=include_boundary_layer,
        theta_denominator_floor=model.theta_denominator_floor,
        x=x,
    )
    return results


@_read_once
def _find_airfoil(name: str) -> Airfoil:
    """Look up a NACA 4-digit or UIUC database airfoil, such as "NACA 4412", "E387" or "clarky"."""
    from aerosandbox import Airfoil
    from aerosandbox.geometry.airfoil.airfoil_families import (
        get_NACA_coordinates,
        get_UIUC_coordinates,
    )

    compact_name = name.lower().replace(" ", "")
    if Path(name).name != name or compact_name.endswith(".dat"):
        raise ValueError(f"{name!r} is a file path: use get_aero_from_dat_file().")
    naca_name = re.sub(r"[\s_-]", "", name.lower())
    if re.fullmatch(r"naca\d{4}", naca_name):
        return Airfoil(name=name, coordinates=get_NACA_coordinates(name=naca_name))
    for spelling in (name, compact_name):
        try:
            return Airfoil(name=name, coordinates=get_UIUC_coordinates(name=spelling))
        except (OSError, ValueError):
            continue
    raise ValueError(
        f"No airfoil is named {name!r}: it is neither a NACA 4-digit airfoil nor in the UIUC airfoil "
        "database. Use get_aero_from_dat_file() or get_aero_from_coordinates() for its coordinates."
    )


def _get_coordinates(airfoil: str | Airfoil) -> Array:
    if isinstance(airfoil, str):
        return _find_airfoil(airfoil).coordinates
    if not hasattr(airfoil, "coordinates"):
        raise TypeError(
            f"An airfoil is a name or an AeroSandbox Airfoil, not a {type(airfoil).__name__}: use "
            "get_aero_from_coordinates() or get_aero_from_dat_file()."
        )
    airfoil.x()  # Explains why an airfoil has no coordinates, such as an unknown name
    return airfoil.coordinates


def get_aero_from_airfoil(
    airfoil: str | Airfoil | KulfanAirfoil | Sequence[str | Airfoil],
    alpha: float | Array,
    Re: float | Array,
    *,
    mach: float | Array = 0.0,
    n_crit: float | Array = 9.0,
    xtr_upper: float | Array = 1.0,
    xtr_lower: float | Array = 1.0,
    model_size: ModelSize = "large",
    include_boundary_layer: bool = False,
) -> dict[str, Any]:
    """
    Predict the aerodynamics of an airfoil from its name, or from an AeroSandbox airfoil.

    The inputs can be numbers, lists, or arrays of NumPy, JAX, PyTorch, or CasADi. NeuralFoil
    computes in the library of the arrays, which can then differentiate and compile it, and returns
    its arrays.

    The inputs broadcast like NumPy arrays: ``alpha`` with shape ``(n, 1)`` and ``Re`` with shape
    ``(m,)`` give results with shape ``(n, m)``. CasADi only has scalars and vectors.

    The training data covers angles of attack up to about 40 degrees and Mach numbers up to 0.7.
    Predictions far beyond that are extrapolations and can be wrong by orders of magnitude.
    "analysis_confidence" is then nearly zero, though for Mach numbers only from about 1.

    Values beyond a physical limit count as the limit, so their derivatives are zero: a negative
    trailing-edge thickness or ``n_crit``, or a forced transition before 0 or after 1. Just beyond
    the limit (within 0.0002, 0.045 and 0.01), the derivatives fall smoothly to zero, so that they
    are continuous. The transitions approach 0 and 1 smoothly, within 0.01.

    Args:
        airfoil: The name of any NACA 4-digit airfoil, such as "naca4412", or of any airfoil in the
            UIUC database, such as "e387", or an AeroSandbox ``Airfoil`` or ``KulfanAirfoil``. A
            list of airfoils broadcasts like an array: with one ``alpha`` and ``Re`` for each
            airfoil, for example. In a list, a ``KulfanAirfoil`` counts by its coordinates.
        alpha: Angle of attack, in degrees.
        Re: Reynolds number per unit length of the airfoil's coordinates. If the chord is 1, this is
            the usual Reynolds number.
        mach: Mach number of the freestream. The networks model subsonic effects directly.
        n_crit: Critical amplification factor for natural transition to turbulent flow (e^N
            method). NeuralFoil follows XFoil's response to it, and 9 is XFoil's default. On this
            scale, fits to measured transition on smooth unswept wings give about 7 to 8.5: in
            flight, on light-airplane wing gloves at Reynolds numbers of 7.6 to 12.6 million, and
            in quiet wind tunnels above 1 million. At lower Reynolds numbers, fits to laminar
            separation bubbles give 8.5 to 12. The 12 to 17 of stability-theory papers are on
            another scale, and fits to measured drag give other values, since computed drag also
            differs from measured drag for reasons other than transition. Lower values give earlier
            transition. This adds drag, except at low Reynolds numbers, where it can shorten
            laminar separation bubbles. At Reynolds numbers from 60,000 to 500,000, the lift slope
            within 3 degrees of zero lift comes out 13 to 14% steeper than measured at 9, in the
            median (11% with "xsmall"), and more on thin, lightly cambered sections. Lower values
            reduce that, but move laminar separation bubbles ahead of where they were measured.
        xtr_upper: Where transition is forced on the upper side, as a fraction of the chord. With
            1.0, it is natural.
        xtr_lower: Where transition is forced on the lower side, as a fraction of the chord. With
            1.0, it is natural.
        model_size: One of ``neuralfoil.MODEL_SIZES``. Larger networks are slower and more accurate.
        include_boundary_layer: Whether to also return the boundary layer. Without it, the smaller
            networks are up to twice as fast, and the other results are the same.

    Returns:
        A dictionary. For a single case, its values are numbers. Otherwise, they have the shape of
            the inputs, broadcast together.

            - "analysis_confidence": From 0 to 1. Roughly, how likely XFoil is to find a solution,
              lowered far from the training data. It is not an estimate of the error. It also falls
              for shapes whose sides cross by more than 0.1% of the chord: to 1/2 for a crossing of
              1.15% at one of the points where it is checked (the 32 stations of the boundary layer
              and 5 more toward the leading edge, from x/c = 1/2048), and to about 0.02 for one of
              up to 2.8% over a third of the chord. Shallower crossings barely lower it, so to keep
              an optimizer away from crossings, constrain the local thickness.
            - "CL": Lift coefficient.
            - "CD": Drag coefficient.
            - "CM": Moment coefficient about the point (0.25, 0) of the coordinates, positive nose up.
              That is the quarter chord, if the chord is 1.
            - "transition": A dictionary with "upper" and "lower", the locations of transition on
              both sides, as a fraction of the chord.
            - "boundary_layer": Only with ``include_boundary_layer=True``. A dictionary with "upper"
              and "lower", each a dictionary with the keys below. Their values have one more, last
              dimension of 32, for the stations ``neuralfoil.bl_x_points``.

                - "theta": Momentum thickness, as a fraction of the chord.
                - "H": Kinematic shape factor.
                - "ue_over_vinf": Velocity at the edge of the boundary layer, as a fraction of the
                  freestream's. As in XFoil, flow toward the trailing edge is positive on the upper
                  side and negative on the lower side. At low Mach numbers, the pressure coefficient
                  is ``1 - ue_over_vinf**2``.

    Examples:
        One airfoil at one angle, and a table of two airfoils at three angles:

        >>> import numpy as np, neuralfoil as nf
        >>> aero = nf.get_aero_from_airfoil("naca4412", alpha=5, Re=1e6)
        >>> print(f"CL = {aero['CL']:.2f}, CD = {aero['CD']:.4f}")
        CL = 1.03, CD = 0.0079
        >>> alpha = np.array([0, 5, 10])
        >>> table = nf.get_aero_from_airfoil(["naca4412", "e387"], alpha[:, None], Re=1e6)
        >>> table["CL"].shape
        (3, 2)
    """
    from aerosandbox import KulfanAirfoil

    options = {
        "mach": mach,
        "n_crit": n_crit,
        "xtr_upper": xtr_upper,
        "xtr_lower": xtr_lower,
        "model_size": current_model_size(model_size),
        "include_boundary_layer": include_boundary_layer,
    }
    if (
        isinstance(airfoil, KulfanAirfoil)
        and (airfoil.N1, airfoil.N2) == (0.5, 1.0)
        and len(rows(airfoil.upper_weights)) == _spec.N_WEIGHTS_PER_SIDE
        and len(rows(airfoil.lower_weights)) == _spec.N_WEIGHTS_PER_SIDE
    ):
        return get_aero_from_kulfan_parameters(airfoil.kulfan_parameters, alpha, Re, **options)
    if isinstance(airfoil, (list, tuple)):
        coordinates = [_get_coordinates(item) for item in airfoil]
    else:
        coordinates = _get_coordinates(airfoil)
    return get_aero_from_coordinates(coordinates, alpha, Re, **options)


def get_aero_from_coordinates(
    coordinates: Array | Sequence[Array],
    alpha: float | Array,
    Re: float | Array,
    *,
    mach: float | Array = 0.0,
    n_crit: float | Array = 9.0,
    xtr_upper: float | Array = 1.0,
    xtr_lower: float | Array = 1.0,
    model_size: ModelSize = "large",
    include_boundary_layer: bool = False,
) -> dict[str, Any]:
    """
    Predict the aerodynamics of an airfoil from points on its surface.

    See ``get_aero_from_airfoil()`` for the arguments that are not explained here, and for the range
    in which the results are valid.

    Args:
        coordinates: An array with the shape ``(n_points, 2)``. The points go around the airfoil,
            from the upper trailing edge to the lower one, or in the reverse order. For several
            airfoils, an array with the shape ``(n_airfoils, n_points, 2)``, or a list of arrays if
            their numbers of points differ. They broadcast with the other inputs.
        alpha: Angle of attack against the x-axis of the coordinates, in degrees.
        Re: Reynolds number per unit length of the coordinates. If the chord is 1, this is the usual
            Reynolds number.

    Returns:
        The same dictionary as ``get_aero_from_airfoil()``.

    Examples:
        >>> import numpy as np, neuralfoil as nf
        >>> coordinates = np.loadtxt("my_airfoil.csv", delimiter=",")
        >>> aero = nf.get_aero_from_coordinates(coordinates, alpha=5, Re=1e6)
    """
    conditions = (alpha, Re, mach, n_crit, xtr_upper, xtr_lower)
    kulfan_parameters, placement = fit_kulfan_parameters(coordinates, conditions)
    alpha, Re, *placement = join(alpha, Re, *placement)
    x_leading_edge, y_leading_edge, chord, incidence = placement
    aero = get_aero_from_kulfan_parameters(
        kulfan_parameters,
        alpha=alpha + incidence,
        Re=Re * chord,
        mach=mach,
        n_crit=n_crit,
        xtr_upper=xtr_upper,
        xtr_lower=xtr_lower,
        model_size=current_model_size(model_size),
        include_boundary_layer=include_boundary_layer,
    )

    # Move the moment reference from the quarter chord to (0.25, 0), with the force in the axes of
    # the given coordinates.
    x_reference = 0.25 * _core.cosd(incidence) + (x_leading_edge - 0.25) / chord
    y_reference = -0.25 * _core.sind(incidence) + y_leading_edge / chord
    CL, CD, CM = aero["CL"], aero["CD"], aero["CM"]
    alpha, x_reference, y_reference = (as_like(x, CL) for x in (alpha, x_reference, y_reference))
    normal_force = CL * _core.cosd(alpha) + CD * _core.sind(alpha)
    axial_force = CD * _core.cosd(alpha) - CL * _core.sind(alpha)
    aero["CM"] = number_or_array(CM - normal_force * x_reference + axial_force * y_reference)
    return aero


def get_aero_from_dat_file(
    filename: str | Path,
    alpha: float | Array,
    Re: float | Array,
    *,
    mach: float | Array = 0.0,
    n_crit: float | Array = 9.0,
    xtr_upper: float | Array = 1.0,
    xtr_lower: float | Array = 1.0,
    model_size: ModelSize = "large",
    include_boundary_layer: bool = False,
) -> dict[str, Any]:
    """
    Predict the aerodynamics of an airfoil from a ``.dat`` file.

    See ``get_aero_from_airfoil()`` for the arguments that are not explained here, and for the range
    in which the results are valid.

    Args:
        filename: Path to a file with the name of the airfoil in the first line, and then the x and y
            of one point per line, in the order that ``get_aero_from_coordinates()`` explains.
        alpha: Angle of attack against the x-axis of the coordinates, in degrees.
        Re: Reynolds number per unit length of the coordinates. If the chord is 1, this is the usual
            Reynolds number.

    Returns:
        The same dictionary as ``get_aero_from_airfoil()``.

    Examples:
        >>> import neuralfoil as nf
        >>> aero = nf.get_aero_from_dat_file("my_airfoil.dat", alpha=5, Re=1e6)
    """
    from aerosandbox.geometry.airfoil.airfoil_families import (
        get_coordinates_from_raw_dat,
    )

    text = Path(filename).read_text(encoding="utf-8-sig", errors="replace")
    lines = re.sub("[\u2010-\u2015\u2212]", "-", text).splitlines()  # Dashes as minus signs
    if any("\ufffd" in line for line in lines[1:]):  # The first line is the airfoil's name
        raise ValueError(f"{filename} has characters that cannot be read: save it as UTF-8.")
    return get_aero_from_coordinates(
        coordinates=get_coordinates_from_raw_dat(raw_text=lines),
        alpha=alpha,
        Re=Re,
        mach=mach,
        n_crit=n_crit,
        xtr_upper=xtr_upper,
        xtr_lower=xtr_lower,
        model_size=current_model_size(model_size),
        include_boundary_layer=include_boundary_layer,
    )
