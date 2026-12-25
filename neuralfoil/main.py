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

# Ordered from smallest to largest.
ModelSize = Literal["xsmall", "small", "medium", "large", "xlarge"]
MODEL_SIZES: tuple[ModelSize, ...] = get_args(ModelSize)
_DEFAULT_MODEL_SIZE: ModelSize = "large"

_MODEL_DIR = Path(__file__).parent / "models"

# Chordwise locations of the returned boundary-layer profiles.
bl_x_points = _spec.BL_X_POINTS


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
    model_size: ModelSize = _DEFAULT_MODEL_SIZE,
    include_boundary_layer: bool = False,
) -> dict[str, Any]:
    """
    Predict aerodynamic coefficients and boundary-layer properties from Kulfan parameters.

    The inputs can be numbers, lists, or arrays of NumPy, JAX, PyTorch, or CasADi. NeuralFoil
    computes in the library of the arrays, which can then differentiate and compile it, and returns
    its arrays.

    The inputs broadcast like NumPy arrays: ``alpha`` with shape ``(n, 1)`` and ``Re`` with shape
    ``(m,)`` give results with shape ``(n, m)``. CasADi only has scalars and vectors.

    Args:
        kulfan_parameters: The Kulfan (CST) parameters for the airfoil, with these keys:

            - "upper_weights": Eight upper-surface coefficients, from leading to trailing edge.
            - "lower_weights": Eight lower-surface coefficients, from leading to trailing edge.
            - "leading_edge_weight": Leading-edge modification weight.
            - "TE_thickness": Trailing-edge thickness.

            For several airfoils, the values are arrays, and the weights have the shape
            ``(8, n_airfoils)``.

        alpha: Angle of attack in degrees.
        Re: Reynolds number.
        mach: Freestream Mach number. Subsonic Mach effects are modeled directly by
            NeuralFoil; it was trained up to Mach 0.7.
        n_crit: Critical amplification factor for natural turbulent transition.
            Guidelines from the XFoil manual:
            situation                Ncrit
            -----------------        -----
            sailplane                12-14
            motorglider              11-13
            clean wind tunnel        10-12
            average wind tunnel        9     <=  standard "e^9 method"
            dirty wind tunnel         4-8

        xtr_upper: Forced upper-surface transition location as a fraction of chord.
            A value of 1.0 allows fully natural transition.
        xtr_lower: Forced lower-surface transition location as a fraction of chord.
            A value of 1.0 allows fully natural transition.
        model_size: A member of ``neuralfoil.MODEL_SIZES``. Larger models are slower and more
            accurate. The default is "large".
        include_boundary_layer: Whether to also return detailed boundary-layer fields. The
            default, ``False``, skips the wide output projection, and leaves the other outputs
            unchanged.

    The training data covers angles of attack up to about 40 degrees and Mach numbers up to 0.7.
    Predictions far beyond that are extrapolations and can be wrong by orders of magnitude.
    "analysis_confidence" is then nearly zero, though for Mach numbers only from about 1.

    Values beyond a physical limit count as the limit, so their derivatives are zero: a negative
    trailing-edge thickness or ``n_crit``, or a forced transition before 0 or after 1.

    Returns: The canonical nested NeuralFoil output dictionary:

        - "analysis_confidence": Confidence of the neural network in its prediction.
        - "CL": Lift coefficient.
        - "CD": Drag coefficient.
        - "CM": Moment coefficient.
        - "transition": A dictionary containing:

            - "upper": Transition location on the upper surface, as a fraction of chord (x/c).
            - "lower": Transition location on the lower surface, as a fraction of chord (x/c).

        - "boundary_layer": A dictionary with "upper" and "lower" surface dictionaries.
          Each surface contains:

            - "theta": Momentum thickness at the 32 locations in ``neuralfoil.bl_x_points``,
              in chord-normalized length units.
            - "H": Boundary-layer kinematic shape factor at those locations.
            - "ue_over_vinf": Ratio of edge velocity to freestream velocity at those locations.
              As in XFoil, it is positive for flow toward the trailing edge on the upper surface,
              and negative for flow toward the trailing edge on the lower surface. At low Mach
              numbers, the pressure coefficient is ``1 - ue_over_vinf**2``.

        For a single case (scalars, and weights of shape ``(8,)``), the coefficients are numbers
        and each boundary-layer leaf has shape ``(32,)``. Otherwise, the coefficients have the
        shape of the inputs, broadcast together, and the leaves have a last dimension of 32 more.
        The ``"boundary_layer"`` key is present only if ``include_boundary_layer=True``.
    """
    model_size = current_model_size(model_size)
    if model_size not in MODEL_SIZES:
        raise ValueError(f"Invalid {model_size=}. Must be one of {MODEL_SIZES}.")
    model = _load_model(model_size)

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
    output_fields = _spec.SCHEMA.outputs if include_boundary_layer else _spec.SCALAR_OUTPUT_FIELDS
    scalar_output = not include_boundary_layer
    if xp is np:
        y_fused = _numpy_inference.evaluate_model(x, model, scalar_output=scalar_output)
    else:
        layers = [(as_like(weight, x), as_like(bias, x)) for weight, bias in model.layers]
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
                    key: model.distribution[key]
                    for key in (
                        "confidence_mean_inputs_scaled",
                        "confidence_input_whitener_scaled",
                        "confidence_distance_offset",
                    )
                },
                output_flip=output_flip,
            )

    results = _core.decode_outputs(
        y_fused,
        Re,
        mach,
        include_boundary_layer=include_boundary_layer,
        theta_denominator_floor=model.theta_denominator_floor,
    )
    if xp is not np and not is_casadi(x):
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
    model_size: ModelSize = _DEFAULT_MODEL_SIZE,
    include_boundary_layer: bool = False,
) -> dict[str, Any]:
    """
    Predict aerodynamics for an airfoil name, or an AeroSandbox Airfoil or KulfanAirfoil.

    Args:
        airfoil: The geometry to analyze. A name can be any NACA 4-digit airfoil, such as
            "naca4412", or any airfoil in the UIUC database, such as "e387". A list of airfoils
            broadcasts like an array: with one ``alpha`` and ``Re`` for each airfoil, for example.
            In a list, a KulfanAirfoil counts by its coordinates.
        Re: Reynolds number per unit length of the geometry's coordinates. If the chord is 1,
            this is the usual Reynolds number.

        For all other arguments, see ``get_aero_from_kulfan_parameters()``.

    Returns: See ``get_aero_from_kulfan_parameters()``.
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
    model_size: ModelSize = _DEFAULT_MODEL_SIZE,
    include_boundary_layer: bool = False,
) -> dict[str, Any]:
    """
    Predict aerodynamics from Selig-ordered airfoil coordinates.

    Args:
        coordinates: An array with shape ``(n_points, 2)``, beginning at the upper
            trailing edge and ending at the lower trailing edge, or in the reverse order. For
            several airfoils, an array with shape ``(n_airfoils, n_points, 2)``, or a list of arrays
            if their numbers of points differ. They broadcast with the operating conditions.
        Re: Reynolds number per unit length of the coordinates. If the chord is 1, this is
            the usual Reynolds number.

        For all other arguments, see ``get_aero_from_kulfan_parameters()``.

    Returns: See ``get_aero_from_kulfan_parameters()``.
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
    model_size: ModelSize = _DEFAULT_MODEL_SIZE,
    include_boundary_layer: bool = False,
) -> dict[str, Any]:
    """
    Predict aerodynamics from a standard Selig ``.dat`` file.

    Args:
        filename: Path to the airfoil file.
        Re: Reynolds number per unit length of the coordinates. If the chord is 1, this is
            the usual Reynolds number.

        For all other arguments, see ``get_aero_from_kulfan_parameters()``.

    Returns: See ``get_aero_from_kulfan_parameters()``.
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
