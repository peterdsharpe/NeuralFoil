"""Test equivalent geometry entry points and public model sizes."""

import inspect
import subprocess
import sys

import aerosandbox as asb
import numpy as np
import pytest

import neuralfoil as nf
from neuralfoil import _spec
from neuralfoil._artifact import load_model_artifact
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
