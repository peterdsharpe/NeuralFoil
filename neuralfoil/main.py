from __future__ import annotations

import re
from functools import cache, partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, get_args

import numpy as np

from neuralfoil import _backend_numpy, _core, _spec
from neuralfoil._artifact import load_model_artifact
from neuralfoil._compat import AeroResult, current_model_size, number_or_array

if TYPE_CHECKING:
    from aerosandbox import Airfoil, KulfanAirfoil
else:
    Airfoil = KulfanAirfoil = Any

Array = _backend_numpy.Array

# Ordered from smallest to largest.
ModelSize = Literal["xsmall", "small", "medium", "large", "xlarge"]
MODEL_SIZES: tuple[ModelSize, ...] = get_args(ModelSize)
_DEFAULT_MODEL_SIZE: ModelSize = "large"

_MODEL_DIR = Path(__file__).parent / "models"

# Chordwise locations of the returned boundary-layer profiles.
bl_x_points = _spec.BL_X_POINTS


@cache
def _load_model(model_size: ModelSize):
    """Load one model artifact on first use, then retain it for later calls."""
    return load_model_artifact(_MODEL_DIR / f"nn-{model_size}.npz")


def get_aero_from_kulfan_parameters(
    kulfan_parameters: dict[str, float | np.ndarray],
    alpha: float | np.ndarray,
    Re: float | np.ndarray,
    *,
    mach: float | np.ndarray = 0.0,
    n_crit: float | np.ndarray = 9.0,
    xtr_upper: float | np.ndarray = 1.0,
    xtr_lower: float | np.ndarray = 1.0,
    model_size: ModelSize = _DEFAULT_MODEL_SIZE,
    include_boundary_layer: bool = False,
) -> dict[str, Array | dict]:
    """
    Predict aerodynamic coefficients and boundary-layer properties from Kulfan parameters.

    Args:
        kulfan_parameters: The Kulfan (CST) parameters for the airfoil, with these keys:

            - "upper_weights": Eight upper-surface coefficients, from leading to trailing edge.
            - "lower_weights": Eight lower-surface coefficients, from leading to trailing edge.
            - "leading_edge_weight": Leading-edge modification weight.
            - "TE_thickness": Trailing-edge thickness.

            Values may be scalars or arrays sharing one case dimension. For vectorized
            weights, the shape is ``(8, n_cases)``.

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
    "analysis_confidence" is then nearly zero for the angle of attack, but it does not reliably
    flag the Mach number.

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
              and negative for flow toward the trailing edge on the lower surface.

        For a single case (scalars, and weights of shape ``(8,)``), the coefficients are numbers
        and each boundary-layer leaf has shape ``(32,)``. Otherwise, they have shapes
        ``(n_cases,)`` and ``(n_cases, 32)``. The ``"boundary_layer"`` key is present only if
        ``include_boundary_layer=True``.
    """
    model_size = current_model_size(model_size)
    if model_size not in MODEL_SIZES:
        raise ValueError(f"Invalid {model_size=}. Must be one of {MODEL_SIZES}.")
    model = _load_model(model_size)

    kulfan_parameters = {
        "upper_weights": _backend_numpy.rows(kulfan_parameters["upper_weights"]),
        "lower_weights": _backend_numpy.rows(kulfan_parameters["lower_weights"]),
        "leading_edge_weight": _backend_numpy.asarray(kulfan_parameters["leading_edge_weight"]),
        "TE_thickness": _backend_numpy.asarray(kulfan_parameters["TE_thickness"]),
    }
    alpha, Re, mach, n_crit, xtr_upper, xtr_lower = map(
        _backend_numpy.asarray, (alpha, Re, mach, n_crit, xtr_upper, xtr_lower)
    )

    expected_weights = _spec.N_WEIGHTS_PER_SIDE
    for key in ("upper_weights", "lower_weights"):
        n_weights = len(kulfan_parameters[key])
        if n_weights != expected_weights:
            raise ValueError(
                f"NeuralFoil's neural networks expect exactly {expected_weights} CST weights "
                f"per side, but `kulfan_parameters[{key!r}]` has {n_weights}. If your airfoil "
                f"is parameterized with a different CST resolution, refit it via "
                f"`aerosandbox.Airfoil.to_kulfan_airfoil(n_weights_per_side={expected_weights})`."
            )

    input_rows: list[Array | float] = _core.encode_inputs(
        kulfan_parameters=kulfan_parameters,
        alpha=alpha,
        Re=Re,
        mach=mach,
        n_crit=n_crit,
        xtr_upper=xtr_upper,
        xtr_lower=xtr_lower,
    )

    # Broadcast scalar inputs to the common vector length.
    lengths = {_backend_numpy.length(row) for row in input_rows}
    lengths.discard(1)
    if len(lengths) > 1:
        raise ValueError(
            f"All neural-network inputs must share one length (or be scalar); "
            f"got conflicting lengths {sorted(lengths)}."
        )
    n_cases = lengths.pop() if lengths else 1

    x = _backend_numpy.stack([np.ones(n_cases) * row for row in input_rows], axis=1)
    # Symbolic inputs use the backend-independent graph; numeric inputs use its
    # algebraically equivalent fused NumPy implementation.
    output_fields = _spec.SCHEMA.outputs if include_boundary_layer else _spec.SCALAR_OUTPUT_FIELDS
    scalar_output = not include_boundary_layer
    symbolic = _backend_numpy._is_casadi_type(x)
    if symbolic:
        layers = list(model.layers)
        output_flip = _spec.OUTPUT_FLIP
        if scalar_output:
            output_weight, output_bias = layers[-1]
            layers[-1] = (
                output_weight[: _spec.N_SCALAR_OUTPUTS],
                output_bias[: _spec.N_SCALAR_OUTPUTS],
            )
            output_flip = _spec.SCALAR_OUTPUT_FLIP
        y_fused = _core.evaluate_fused(
            x,
            layer_weights_and_biases=layers,
            input_distribution=model.distribution,
            output_flip=output_flip,
        )
    else:
        y_fused = _backend_numpy.evaluate_model(x, model, scalar_output=scalar_output)

    results = _core.decode_outputs(
        y_fused,
        Re,
        include_boundary_layer=include_boundary_layer,
        theta_denominator_floor=model.theta_denominator_floor,
    )
    # Results have the shape of the operating conditions, so scalar inputs give numbers. CasADi
    # has no zero-dimensional values.
    is_scalar = not symbolic and all(np.ndim(row) == 0 for row in input_rows)
    batch_shape = () if is_scalar else (n_cases,)
    tree = _spec.tree_from_key_paths(
        {
            field.key_path: number_or_array(
                _backend_numpy.reshape(
                    _spec.get_key_path(results, field.key_path), (*batch_shape, *field.shape)
                )
            )
            for field in output_fields
        }
    )
    return AeroResult(
        tree,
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


def get_aero_from_airfoil(
    airfoil: str | Airfoil | KulfanAirfoil,
    alpha: float | np.ndarray,
    Re: float | np.ndarray,
    *,
    mach: float | np.ndarray = 0.0,
    n_crit: float | np.ndarray = 9.0,
    xtr_upper: float | np.ndarray = 1.0,
    xtr_lower: float | np.ndarray = 1.0,
    model_size: ModelSize = _DEFAULT_MODEL_SIZE,
    include_boundary_layer: bool = False,
) -> dict[str, Array | dict]:
    """
    Predict aerodynamics for an airfoil name, or an AeroSandbox Airfoil or KulfanAirfoil.

    Args:
        airfoil: The geometry to analyze. A name can be any NACA 4-digit airfoil, such as
            "naca4412", or any airfoil in the UIUC database, such as "e387".
        Re: Reynolds number per unit length of the geometry's coordinates. If the chord is 1,
            this is the usual Reynolds number.

        For all other arguments, see ``get_aero_from_kulfan_parameters()``.

    Returns: See ``get_aero_from_kulfan_parameters()``.
    """
    from aerosandbox import Airfoil, KulfanAirfoil

    if isinstance(airfoil, str):
        airfoil = _find_airfoil(airfoil)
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
        and len(_backend_numpy.rows(airfoil.upper_weights)) == _spec.N_WEIGHTS_PER_SIDE
        and len(_backend_numpy.rows(airfoil.lower_weights)) == _spec.N_WEIGHTS_PER_SIDE
    ):
        return get_aero_from_kulfan_parameters(airfoil.kulfan_parameters, alpha, Re, **options)

    if airfoil.area() < 0:  # The points start at the lower trailing edge
        airfoil = Airfoil(name=airfoil.name, coordinates=airfoil.coordinates[::-1])
    alpha, Re = _backend_numpy.asarray(alpha), _backend_numpy.asarray(Re)
    normalization_outputs = airfoil.normalize(return_dict=True)
    normalized_airfoil = normalization_outputs["airfoil"].to_kulfan_airfoil(
        n_weights_per_side=_spec.N_WEIGHTS_PER_SIDE,
        normalize_coordinates=False,
    )
    delta_alpha = normalization_outputs["rotation_angle"]
    x_translation_LE = normalization_outputs["x_translation"]
    y_translation_LE = normalization_outputs["y_translation"]
    scale = normalization_outputs["scale_factor"]

    # Quarter-chord point relative to (0.25, 0) of the given geometry, in chords.
    x_translation_qc = 0.25 * _backend_numpy.cosd(delta_alpha) - scale * (x_translation_LE + 0.25)
    y_translation_qc = 0.25 * _backend_numpy.sind(-delta_alpha) - scale * y_translation_LE

    raw_aero = get_aero_from_kulfan_parameters(
        kulfan_parameters=normalized_airfoil.kulfan_parameters,
        alpha=alpha + delta_alpha,
        Re=Re / scale,
        **options,
    )

    # Move the moment reference to (0.25, 0), with the force in the axes of the given geometry.
    cos_alpha, sin_alpha = _backend_numpy.cosd(alpha), _backend_numpy.sind(alpha)
    normal_force = raw_aero["CL"] * cos_alpha + raw_aero["CD"] * sin_alpha
    axial_force = raw_aero["CD"] * cos_alpha - raw_aero["CL"] * sin_alpha
    raw_aero["CM"] = number_or_array(
        raw_aero["CM"] - normal_force * x_translation_qc + axial_force * y_translation_qc
    )

    return raw_aero


def get_aero_from_coordinates(
    coordinates: np.ndarray,
    alpha: float | np.ndarray,
    Re: float | np.ndarray,
    *,
    mach: float | np.ndarray = 0.0,
    n_crit: float | np.ndarray = 9.0,
    xtr_upper: float | np.ndarray = 1.0,
    xtr_lower: float | np.ndarray = 1.0,
    model_size: ModelSize = _DEFAULT_MODEL_SIZE,
    include_boundary_layer: bool = False,
) -> dict[str, Array | dict]:
    """
    Predict aerodynamics from Selig-ordered airfoil coordinates.

    Args:
        coordinates: An array with shape ``(n_points, 2)``, beginning at the upper
            trailing edge and ending at the lower trailing edge, or in the reverse order.
        Re: Reynolds number per unit length of the coordinates. If the chord is 1, this is
            the usual Reynolds number.

        For all other arguments, see ``get_aero_from_kulfan_parameters()``.

    Returns: See ``get_aero_from_kulfan_parameters()``.
    """
    from aerosandbox import Airfoil

    return get_aero_from_airfoil(
        airfoil=Airfoil(coordinates=coordinates),
        alpha=alpha,
        Re=Re,
        mach=mach,
        n_crit=n_crit,
        xtr_upper=xtr_upper,
        xtr_lower=xtr_lower,
        model_size=current_model_size(model_size),
        include_boundary_layer=include_boundary_layer,
    )


def get_aero_from_dat_file(
    filename: str | Path,
    alpha: float | np.ndarray,
    Re: float | np.ndarray,
    *,
    mach: float | np.ndarray = 0.0,
    n_crit: float | np.ndarray = 9.0,
    xtr_upper: float | np.ndarray = 1.0,
    xtr_lower: float | np.ndarray = 1.0,
    model_size: ModelSize = _DEFAULT_MODEL_SIZE,
    include_boundary_layer: bool = False,
) -> dict[str, Array | dict]:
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
