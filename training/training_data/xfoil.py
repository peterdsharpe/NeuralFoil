"""Run XFoil and translate its results into canonical nested training rows."""

import subprocess
import warnings
from functools import partial
from typing import Any, NamedTuple

import aerosandbox as asb
import numpy as np
from scipy import interpolate

from neuralfoil import _spec


class XFoilRun(NamedTuple):
    rows: list[dict[str, Any]]
    raw_outputs: list[dict[str, Any] | None]


def _finite_float(value: Any) -> float | None:
    value = float(value)
    return value if np.isfinite(value) else None


def _finite_list(values: Any) -> list[float | None]:
    return [_finite_float(value) for value in np.asarray(values).flatten()]


def _resample_to_bl_points(x: Any, y: Any) -> list[float | None]:
    """Resample one XFoil surface profile onto the model's canonical BL stations."""
    interpolator = interpolate.PchipInterpolator(x, y, extrapolate=True)
    return _finite_list(interpolator(_spec.BL_X_POINTS))


def _base_row(
    airfoil: asb.KulfanAirfoil,
    *,
    alpha: float,
    Re: float,
    mach: float,
    n_crit: float,
    xtr_upper: float,
    xtr_lower: float,
    analysis_confidence: float,
) -> dict[str, Any]:
    outputs = _spec.empty_tree(_spec.SCHEMA.outputs)
    outputs["analysis_confidence"] = analysis_confidence
    return {
        "inputs": {
            "kulfan_parameters": {
                "upper_weights": _finite_list(airfoil.upper_weights),
                "lower_weights": _finite_list(airfoil.lower_weights),
                "leading_edge_weight": _finite_float(
                    np.asarray(airfoil.leading_edge_weight).item()
                ),
                "TE_thickness": _finite_float(np.asarray(airfoil.TE_thickness).item()),
            },
            "alpha": _finite_float(alpha),
            "Re": _finite_float(Re),
            "mach": _finite_float(mach),
            "n_crit": _finite_float(n_crit),
            "xtr_upper": _finite_float(xtr_upper),
            "xtr_lower": _finite_float(xtr_lower),
        },
        "outputs": outputs,
    }


def run_xfoil(
    airfoil: asb.Airfoil | asb.KulfanAirfoil,
    alphas: Any,
    Re: float,
    mach: float,
    n_crit: float,
    xtr_upper: float,
    xtr_lower: float,
    timeout: float | int = 5,
    max_iter: int = 100,
    xfoil_command: str = "xfoil",
    hinge_point_x: float = 0.75,
) -> XFoilRun:
    """Analyze one airfoil/flow case and return one canonical row per requested alpha."""
    airfoil = airfoil.normalize().to_kulfan_airfoil(n_weights_per_side=_spec.N_WEIGHTS_PER_SIDE)
    alphas = np.atleast_1d(alphas)

    xf = asb.XFoil(
        airfoil=airfoil,
        Re=Re,
        mach=mach,
        n_crit=n_crit,
        xtr_upper=xtr_upper,
        xtr_lower=xtr_lower,
        xfoil_repanel=True,
        timeout=timeout,
        max_iter=max_iter,
        xfoil_command=xfoil_command,
        hinge_point_x=hinge_point_x,
        include_bl_data=True,
    )
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            xf_outputs = xf.alpha(alphas)
    except (asb.XFoil.XFoilError, subprocess.SubprocessError, UnicodeDecodeError) as error:
        warnings.warn(
            f"XFoil crashed on this case; recording it as unconverged. ({error})",
            stacklevel=2,
        )
        xf_outputs = {"alpha": np.array([])}

    rows: list[dict[str, Any]] = []
    raw_outputs: list[dict[str, Any] | None] = []

    # Every row of this case shares the same geometry and flow condition; only
    # alpha and whether XFoil converged vary.
    case_row = partial(
        _base_row,
        airfoil,
        Re=Re,
        mach=mach,
        n_crit=n_crit,
        xtr_upper=xtr_upper,
        xtr_lower=xtr_lower,
    )

    def append_empty(alpha: float) -> None:
        rows.append(case_row(alpha=alpha, analysis_confidence=0.0))
        raw_outputs.append(None)

    for alpha in alphas:
        alpha_deviations = np.abs(np.asarray(xf_outputs["alpha"]) - alpha)
        if len(alpha_deviations) == 0 or np.min(alpha_deviations) > 0.001:
            append_empty(alpha)
            continue

        index = np.argmin(alpha_deviations)
        xf_output = {key: value[index] for key, value in xf_outputs.items() if len(value) > index}
        bl_data = xf_output["bl_data"]

        try:
            dx = np.diff(bl_data["x"].values)
            upper_bl_data = bl_data.iloc[: np.flatnonzero(dx < 0)[-1] + 2 :].iloc[::-1, :]
            lower_bl_data = bl_data.iloc[np.flatnonzero(dx > 0)[0] :, :]
        except IndexError as error:
            warnings.warn(f"Boundary-layer data too short for alpha={alpha}: {error}", stacklevel=2)
            append_empty(alpha)
            continue

        if len(upper_bl_data) <= 4 or len(lower_bl_data) <= 4:
            warnings.warn(f"Boundary-layer data too short for alpha={alpha}", stacklevel=2)
            append_empty(alpha)
            continue

        try:
            row = case_row(alpha=alpha, analysis_confidence=1.0)
            outputs = row["outputs"]
            outputs.update(
                CL=_finite_float(xf_output["CL"]),
                CD=_finite_float(xf_output["CD"]),
                CM=_finite_float(xf_output["CM"]),
            )
            outputs["transition"].update(
                upper=_finite_float(xf_output["Top_Xtr"]),
                lower=_finite_float(xf_output["Bot_Xtr"]),
            )
            for side, data in (("upper", upper_bl_data), ("lower", lower_bl_data)):
                for variable, source in (
                    ("theta", "theta"),
                    ("H", "H"),
                    ("ue_over_vinf", "ue/vinf"),
                ):
                    outputs["boundary_layer"][side][variable] = _resample_to_bl_points(
                        data["x"], data[source]
                    )
        except ValueError as error:
            warnings.warn(f"Failed to interpolate BL data for alpha={alpha}: {error}", stacklevel=2)
            append_empty(alpha)
            continue

        rows.append(row)
        raw_outputs.append(
            {
                "Cpmin": _finite_float(xf_output.get("Cpmin", np.nan)),
                "CDp": _finite_float(xf_output.get("CDp", np.nan)),
                "Chinge": _finite_float(xf_output.get("Chinge", np.nan)),
                "hinge_x": float(hinge_point_x),
                "boundary_layer": {
                    target: _finite_list(bl_data[source].to_numpy())
                    for target, source in (
                        ("s", "s"),
                        ("x", "x"),
                        ("y", "y"),
                        ("ue_over_vinf", "ue/vinf"),
                        ("dstar", "dstar"),
                        ("theta", "theta"),
                        ("cf", "cf"),
                        ("H", "H"),
                    )
                },
            }
        )

    return XFoilRun(rows, raw_outputs)
