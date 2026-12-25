"""Test equivalent geometry entry points and public model sizes."""

import inspect
import subprocess
import sys
from pathlib import Path

import aerosandbox as asb
import casadi as ca
import numpy as np
import pytest

import neuralfoil as nf
from neuralfoil import _spec
from neuralfoil._artifact import load_model_artifact
from neuralfoil._geometry import fit_kulfan_parameters
from neuralfoil.main import _MODEL_DIR
from tests.fixtures.common import CAMBERED_KULFAN

ALPHA = 4.0
RE = 2e6
MACH = 0.4


def test_numeric_entry_point_does_not_import_aerosandbox_or_torch():
    code = """
import sys
import neuralfoil as nf

parameters = {
    "upper_weights": [0.1] * 8,
    "lower_weights": [-0.1] * 8,
    "leading_edge_weight": 0.0,
    "TE_thickness": 0.0,
}
nf.get_aero_from_kulfan_parameters(
    parameters, alpha=2.0, Re=1e6, model_size="xsmall", include_boundary_layer=False
)
assert "aerosandbox" not in sys.modules
assert "torch" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize(
    "entry_point",
    [
        nf.get_aero_from_kulfan_parameters,
        nf.get_aero_from_airfoil,
        nf.get_aero_from_coordinates,
        nf.get_aero_from_dat_file,
    ],
)
def test_default_model_size_is_large(entry_point):
    assert inspect.signature(entry_point).parameters["model_size"].default == "large"


@pytest.mark.parametrize(
    "entry_point",
    [
        nf.get_aero_from_kulfan_parameters,
        nf.get_aero_from_airfoil,
        nf.get_aero_from_coordinates,
        nf.get_aero_from_dat_file,
    ],
)
def test_arguments_after_reynolds_number_are_keyword_only(entry_point):
    """NeuralFoil 0.3 took n_crit where mach is now, so that position must raise an error."""
    parameters = list(inspect.signature(entry_point).parameters.values())
    assert [parameter.name for parameter in parameters[1:4]] == ["alpha", "Re", "mach"]
    assert all(parameter.kind is inspect.Parameter.KEYWORD_ONLY for parameter in parameters[3:])


def test_model_sizes_match_distinct_release_artifacts():
    artifact_sizes = {path.stem.removeprefix("nn-") for path in _MODEL_DIR.glob("nn-*.npz")}
    assert artifact_sizes == set(nf.MODEL_SIZES)

    signatures = set()
    for model_size in nf.MODEL_SIZES:
        model = load_model_artifact(_MODEL_DIR / f"nn-{model_size}.npz")
        signatures.add((len(model.layers), model.layers[0][0].shape[0]))
    assert len(signatures) == len(nf.MODEL_SIZES)


@pytest.fixture(scope="module")
def airfoil() -> asb.Airfoil:
    return asb.Airfoil("naca4412")


def test_airfoil_vs_coordinates(airfoil):
    aero_airfoil = nf.get_aero_from_airfoil(
        airfoil, alpha=ALPHA, Re=RE, mach=MACH, include_boundary_layer=True
    )
    aero_coordinates = nf.get_aero_from_coordinates(
        airfoil.coordinates, alpha=ALPHA, Re=RE, mach=MACH, include_boundary_layer=True
    )
    for field in _spec.SCHEMA.outputs:
        np.testing.assert_allclose(
            _spec.get_key_path(aero_airfoil, field.key_path),
            _spec.get_key_path(aero_coordinates, field.key_path),
            rtol=1e-10,
            err_msg=".".join(field.key_path),
        )


def test_airfoil_vs_dat_file(airfoil, tmp_path):
    dat_file = tmp_path / "naca4412.dat"
    dat_file.write_text(
        airfoil.name + "\n" + "\n".join(f"{x:.16f} {y:.16f}" for x, y in airfoil.coordinates)
    )

    aero_airfoil = nf.get_aero_from_airfoil(
        airfoil, alpha=ALPHA, Re=RE, mach=MACH, include_boundary_layer=True
    )
    aero_dat = nf.get_aero_from_dat_file(
        filename=dat_file, alpha=ALPHA, Re=RE, mach=MACH, include_boundary_layer=True
    )
    for field in _spec.SCHEMA.outputs:
        np.testing.assert_allclose(
            _spec.get_key_path(aero_airfoil, field.key_path),
            _spec.get_key_path(aero_dat, field.key_path),
            rtol=1e-6,
            err_msg=".".join(field.key_path),
        )


@pytest.mark.parametrize("wrap", [list, tuple], ids=["list", "tuple"])
@pytest.mark.parametrize("values", [[5.0], [-4.0, 2.0, 9.0]], ids=["one", "three"])
def test_sequences_match_arrays(wrap, values):
    """Doubling a list repeats it, so ``2 * alpha`` must see an array."""
    n = len(values)
    names = ("alpha", "Re", "mach", "n_crit", "xtr_upper", "xtr_lower")
    columns = (values, [RE] * n, [MACH] * n, [8.0] * n, [0.9] * n, [0.8] * n)
    kulfan_airfoil = asb.Airfoil("naca4412").to_kulfan_airfoil()
    for entry_point, geometry in (
        (nf.get_aero_from_kulfan_parameters, CAMBERED_KULFAN),
        (nf.get_aero_from_airfoil, kulfan_airfoil),
    ):
        arrays, sequences = (
            entry_point(
                geometry,
                **{name: convert(column) for name, column in zip(names, columns, strict=True)},
                model_size="xsmall",
            )
            for convert in (np.array, wrap)
        )
        assert arrays["CL"].shape == (n,)
        for field in _spec.SCALAR_OUTPUT_FIELDS:
            np.testing.assert_array_equal(
                _spec.get_key_path(sequences, field.key_path),
                _spec.get_key_path(arrays, field.key_path),
            )


def test_moment_does_not_depend_on_the_drawing_axes_or_units(airfoil):
    """
    Turning an offset airfoil and the freestream together about the moment reference (0.25, 0),
    or drawing it at another scale about that point, describes the same situation.
    """
    offset = airfoil.translate(0.3, 0.5)
    aero = nf.get_aero_from_airfoil(offset, alpha=ALPHA, Re=RE)

    turned = offset.rotate(np.deg2rad(25), x_center=0.25, y_center=0)
    reference = np.array([0.25, 0])
    enlarged = asb.Airfoil("enlarged", reference + 3 * (offset.coordinates - reference))
    for other in (
        nf.get_aero_from_airfoil(turned, alpha=ALPHA + 25, Re=RE),
        nf.get_aero_from_airfoil(enlarged, alpha=ALPHA, Re=RE / 3),  # Re is per unit length
    ):
        np.testing.assert_allclose(other["CL"], aero["CL"], rtol=1e-6)
        np.testing.assert_allclose(other["CM"], aero["CM"], rtol=1e-6)


@pytest.mark.parametrize("model_size", ["xsmall", "xlarge"])
def test_without_boundary_layer_matches_full_scalar_outputs(model_size):
    full = nf.get_aero_from_kulfan_parameters(
        CAMBERED_KULFAN,
        alpha=np.array([-4.0, 2.0, 9.0]),
        Re=RE,
        mach=MACH,
        model_size=model_size,
        include_boundary_layer=True,
    )
    assert "boundary_layer" in full
    scalars = nf.get_aero_from_kulfan_parameters(
        CAMBERED_KULFAN,
        alpha=np.array([-4.0, 2.0, 9.0]),
        Re=RE,
        mach=MACH,
        model_size=model_size,
        include_boundary_layer=False,
    )

    assert set(scalars) == {"analysis_confidence", "CL", "CD", "CM", "transition"}
    for field in _spec.SCALAR_OUTPUT_FIELDS:
        np.testing.assert_allclose(
            _spec.get_key_path(scalars, field.key_path),
            _spec.get_key_path(full, field.key_path),
            rtol=1e-13,
            atol=1e-14,
            err_msg=".".join(field.key_path),
        )


def test_every_entry_point_passes_on_every_condition(airfoil, tmp_path):
    """Each entry point must equal the evaluation of the Kulfan parameters of the same airfoil."""
    conditions = dict(mach=0.5, n_crit=5.0, xtr_upper=0.3, xtr_lower=0.2, model_size="small")
    drawn = asb.Airfoil("drawn", 2 * airfoil.rotate(np.deg2rad(-3)).coordinates)
    normalized = drawn.normalize(return_dict=True)
    expected = nf.get_aero_from_kulfan_parameters(
        normalized["airfoil"].to_kulfan_airfoil().kulfan_parameters,
        alpha=ALPHA + normalized["rotation_angle"],
        Re=RE / normalized["scale_factor"],
        **conditions,
    )
    dat_file = tmp_path / "drawn.dat"
    dat_file.write_text("drawn\n" + "\n".join(f"{x:.16f} {y:.16f}" for x, y in drawn.coordinates))
    for entry_point, geometry in (
        (nf.get_aero_from_airfoil, drawn),
        (nf.get_aero_from_coordinates, drawn.coordinates),
        (nf.get_aero_from_dat_file, dat_file),
    ):
        aero = entry_point(geometry, alpha=ALPHA, Re=RE, **conditions)
        for key_path in (("CL",), ("CD",), ("transition", "upper"), ("transition", "lower")):
            np.testing.assert_allclose(
                _spec.get_key_path(aero, key_path),
                _spec.get_key_path(expected, key_path),
                rtol=5e-3,
                atol=2e-3,  # AeroSandbox takes one of the points as the leading edge
            )


@pytest.mark.parametrize("start", [0, 10, 20, 30])
def test_leading_edge_can_lie_between_two_points(start):
    """Points at other places of the same shape must give about the same leading edge."""
    shape = asb.KulfanAirfoil("e387").to_airfoil(n_coordinates_per_side=1000).coordinates
    points = np.unique([0, *range(start, len(shape), 40), len(shape) - 1])
    (_, expected), (_, actual) = fit_kulfan_parameters(shape), fit_kulfan_parameters(shape[points])
    np.testing.assert_allclose(actual[:3], expected[:3], atol=2e-3)
    np.testing.assert_allclose(actual.incidence, expected.incidence, atol=0.1)


@pytest.mark.parametrize("n_points_per_side", [20, 200])
def test_points_from_kulfan_parameters_give_them_back(n_points_per_side):
    """The leading edge is one of these points, with a nose that is much rounder above than below."""
    expected = {
        "upper_weights": np.linspace(0.3, 0.2, 8),
        "lower_weights": np.linspace(-0.1, 0.05, 8),
        "leading_edge_weight": 0.1,
        "TE_thickness": 0.002,
    }
    airfoil = asb.KulfanAirfoil(**expected).to_airfoil(n_points_per_side)
    actual, placement = fit_kulfan_parameters(airfoil.coordinates)
    for key, value in expected.items():
        np.testing.assert_allclose(np.asarray(actual[key], dtype=float), value, atol=1e-3)
    np.testing.assert_allclose(placement, [0, 0, 1, 0], atol=1e-5)


@pytest.mark.parametrize("name", ["clarky", "e387", "naca4412"])
def test_few_points_that_crowd_at_the_nose(name):
    """The gaps between the others leave some weights open, which must not let the shape oscillate."""
    airfoil = asb.Airfoil(name).repanel(100)
    x = np.linspace(0, 1, 10) ** 2
    sides = airfoil.upper_coordinates()[::-1], airfoil.lower_coordinates()
    upper, lower = (np.stack([x, np.interp(x, *side.T)], axis=1) for side in sides)
    few_points = np.concatenate([upper[::-1], lower[1:]])

    def fitted_shape(coordinates):
        parameters, _ = fit_kulfan_parameters(coordinates)
        fitted = asb.KulfanAirfoil(name, **{key: np.array(x) for key, x in parameters.items()})
        return fitted.local_camber(), fitted.local_thickness()

    expected = fitted_shape(airfoil.coordinates)
    np.testing.assert_allclose(fitted_shape(few_points), expected, atol=0.015)


@pytest.mark.parametrize("n_lower_points", [1, 4, 19])
def test_leading_edge_at_a_corner(n_lower_points):
    """A curved upper side over a flat lower side with few points, and a sharp nose at (0, 0)."""
    x = np.linspace(1, 0, 30)
    upper = np.stack([x, 0.4 * x * (1 - x)], axis=1)
    x = np.linspace(0, 1, n_lower_points + 1)[1:]
    coordinates = np.concatenate([upper, np.stack([x, 0 * x], axis=1)])
    _, placement = fit_kulfan_parameters(coordinates)
    np.testing.assert_allclose(placement.x_leading_edge, 0, atol=0.01)
    np.testing.assert_allclose(placement.incidence, 0, atol=0.15)


def test_order_of_the_coordinates_does_not_matter():
    airfoil = asb.Airfoil("naca2424")
    reverse = airfoil.coordinates[::-1]
    aero = nf.get_aero_from_coordinates(airfoil.coordinates, alpha=ALPHA, Re=RE)
    for reversed_order in (
        nf.get_aero_from_coordinates(reverse, alpha=ALPHA, Re=RE),
        nf.get_aero_from_airfoil(asb.Airfoil("reverse", reverse), alpha=ALPHA, Re=RE),
    ):
        for key in ("CL", "CD", "CM"):
            np.testing.assert_allclose(reversed_order[key], aero[key], rtol=1e-6)


@pytest.mark.parametrize("name", ["naca2424", "NACA 2424", "NACA-2424", "naca_2424"])
def test_spellings_of_naca_airfoils(name):
    expected = nf.get_aero_from_airfoil(asb.Airfoil("naca2424"), alpha=ALPHA, Re=RE)
    np.testing.assert_array_equal(
        nf.get_aero_from_airfoil(name, alpha=ALPHA, Re=RE)["CL"], expected["CL"]
    )


@pytest.mark.parametrize(
    "header", ["Göttingen 4412\n".encode("latin-1"), b"\xef\xbb\xbf"], ids=["Latin-1", "BOM"]
)
def test_dat_file_encodings(airfoil, tmp_path, header):
    """A byte-order mark in front of the first point must not hide that point."""
    points = "\n".join(f"{x:.16f} {y:.16f}" for x, y in airfoil.coordinates)
    dat_file = tmp_path / "airfoil.dat"
    dat_file.write_bytes(header + points.encode())
    expected = nf.get_aero_from_airfoil(airfoil, alpha=ALPHA, Re=RE)
    np.testing.assert_allclose(
        nf.get_aero_from_dat_file(dat_file, alpha=ALPHA, Re=RE)["CL"], expected["CL"], rtol=1e-12
    )


def test_kulfan_airfoil_with_other_exponents():
    """The networks know only the standard class function, so other shapes must be fitted again."""
    airfoil = asb.KulfanAirfoil(**CAMBERED_KULFAN, N1=1.0)
    aero = nf.get_aero_from_airfoil(airfoil, alpha=ALPHA, Re=RE)
    expected = nf.get_aero_from_airfoil(airfoil.to_airfoil(), alpha=ALPHA, Re=RE)
    for key in ("CL", "CD", "CM"):
        np.testing.assert_allclose(aero[key], expected[key], rtol=1e-6)


def test_dat_file_with_dashes_as_minus_signs(airfoil, tmp_path):
    """Word processors write them. The points with negative values must not silently disappear."""
    points = "\n".join(f"{x:.16f} {y:.16f}" for x, y in airfoil.coordinates)
    dat_file = tmp_path / "airfoil.dat"
    dat_file.write_text("airfoil\n" + points.replace("-", "\N{EN DASH}"), encoding="cp1252")
    with pytest.raises(ValueError, match="save it as UTF-8"):
        nf.get_aero_from_dat_file(dat_file, alpha=ALPHA, Re=RE)

    expected = nf.get_aero_from_airfoil(airfoil, alpha=ALPHA, Re=RE)["CL"]
    for dash in ("\N{EN DASH}", "\N{MINUS SIGN}"):
        dat_file.write_text("airfoil\n" + points.replace("-", dash), encoding="utf-8")
        aero = nf.get_aero_from_dat_file(dat_file, alpha=ALPHA, Re=RE)
        np.testing.assert_allclose(aero["CL"], expected, rtol=1e-12)


@pytest.mark.parametrize("name", ["naca4412", "e387", "s1223", "naca0012"])
@pytest.mark.parametrize("n_points_per_side", [10, 30, 100])
def test_fit_matches_aerosandbox(name, n_points_per_side):
    """With few points, the fit leaves out what these do not determine."""
    airfoil = asb.Airfoil(name).repanel(n_points_per_side)
    actual = nf.get_aero_from_coordinates(airfoil.coordinates, alpha=ALPHA, Re=RE)
    expected = nf.get_aero_from_coordinates(asb.Airfoil(name).coordinates, alpha=ALPHA, Re=RE)
    np.testing.assert_allclose(actual["CL"], expected["CL"], atol=0.05)
    np.testing.assert_allclose(actual["CD"], expected["CD"], rtol=0.15)


def test_coordinates_can_have_two_rows(airfoil):
    expected = nf.get_aero_from_coordinates(airfoil.coordinates, alpha=ALPHA, Re=RE)
    actual = nf.get_aero_from_coordinates(airfoil.coordinates.T, alpha=ALPHA, Re=RE)
    np.testing.assert_allclose(actual["CL"], expected["CL"], rtol=1e-12)


def test_several_airfoils_at_once():
    """Airfoils with different numbers of points, each with its own angle and Reynolds number."""
    airfoils = ["naca4412", "E387", asb.Airfoil("s1223").repanel(40)]
    alpha, Re = np.array([1.0, 3.0, 5.0]), np.array([1e5, 1e6, 5e6])
    options = {"mach": 0.2, "include_boundary_layer": True}
    actual = nf.get_aero_from_airfoil(airfoils, alpha=alpha, Re=Re, **options)
    for i, airfoil in enumerate(airfoils):
        expected = nf.get_aero_from_airfoil(airfoil, alpha=alpha[i], Re=Re[i], **options)
        for key_path in (("CL",), ("CD",), ("CM",), ("boundary_layer", "lower", "theta")):
            np.testing.assert_allclose(
                _spec.get_key_path(actual, key_path)[i],
                _spec.get_key_path(expected, key_path),
                rtol=1e-9,
            )

    table = nf.get_aero_from_airfoil(airfoils, alpha=alpha[:, None], Re=Re, **options)
    np.testing.assert_allclose(np.diag(table["CL"]), actual["CL"], rtol=1e-9)


@pytest.mark.parametrize("airfoil", [Path("naca4412.dat"), np.ones((50, 2))], ids=["path", "array"])
def test_other_kinds_of_airfoils_raise(airfoil):
    with pytest.raises(TypeError, match="get_aero_from_dat_file"):
        nf.get_aero_from_airfoil(airfoil, alpha=ALPHA, Re=RE)


@pytest.mark.filterwarnings("ignore:Airfoil unknown")
def test_airfoil_without_coordinates_raises():
    with pytest.raises(ValueError, match="unknown"):
        nf.get_aero_from_airfoil(asb.Airfoil("unknown"), alpha=ALPHA, Re=RE)


@pytest.mark.parametrize("shape", [(50,), (50, 3), (4, 50, 3), (0, 2), (2, 2)])
def test_coordinates_of_wrong_shape_raise(shape):
    with pytest.raises(ValueError, match="n_points, 2"):
        nf.get_aero_from_coordinates(np.ones(shape), alpha=ALPHA, Re=RE)


def test_points_that_do_not_go_around_the_airfoil_raise(airfoil):
    nose = np.argmin(airfoil.x())
    upper, lower = airfoil.coordinates[: nose + 1], airfoil.coordinates[nose:]
    without_a_piece = np.concatenate([upper[upper[:, 0] < 0.95], lower])
    for coordinates in (upper, np.concatenate([upper[::-1], lower]), without_a_piece):
        with pytest.raises(ValueError, match="from trailing edge to trailing edge"):
            nf.get_aero_from_coordinates(coordinates, alpha=ALPHA, Re=RE)

    blunt = asb.Airfoil("s4096").add_control_surface(deflection=60, hinge_point_x=0.75)
    nf.get_aero_from_airfoil(blunt, alpha=ALPHA, Re=RE)


@pytest.mark.parametrize("wrap", [lambda x: x, lambda x: [x, x]], ids=["one", "list"])
def test_symbolic_coordinates_raise(wrap):
    with pytest.raises(TypeError, match="get_aero_from_kulfan_parameters"):
        coordinates = wrap(ca.MX.sym("coordinates", 50, 2))
        nf.get_aero_from_coordinates(coordinates, alpha=ALPHA, Re=RE)
