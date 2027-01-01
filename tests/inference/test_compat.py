"""Test that code written for NeuralFoil 0.3 still runs, and says what to change."""

import gc
import pickle
import subprocess
import sys
import weakref

import aerosandbox as asb
import casadi
import numpy as np
import pytest

import neuralfoil as nf
from tests.fixtures.common import CAMBERED_KULFAN as KULFAN
from tests.fixtures.common import DEG

ALPHA = np.array([-4.0, 2.0, 9.0])
KWARGS = dict(alpha=ALPHA, Re=1e6, mach=0.3, model_size="xsmall")

OLD_KEYS = {
    "Top_Xtr": lambda aero: aero["transition"]["upper"],
    "Bot_Xtr": lambda aero: aero["transition"]["lower"],
    "upper_bl_theta_0": lambda aero: aero["boundary_layer"]["upper"]["theta"][:, 0],
    "lower_bl_H_31": lambda aero: aero["boundary_layer"]["lower"]["H"][:, 31],
    "upper_bl_ue/vinf_7": lambda aero: aero["boundary_layer"]["upper"]["ue_over_vinf"][:, 7],
}


@pytest.fixture
def dat_file(tmp_path):
    path = tmp_path / "naca4412.dat"
    rows = "\n".join(f"{x:.8f} {y:.8f}" for x, y in asb.Airfoil("naca4412").coordinates)
    path.write_text("naca4412\n" + rows)
    return path


@pytest.mark.parametrize(
    "old, new", [("xxsmall", "xsmall"), ("xxlarge", "large"), ("xxxlarge", "xlarge")]
)
def test_retired_model_sizes(old, new, dat_file):
    airfoil = asb.Airfoil("naca4412")
    for entry_point, geometry in (
        (nf.get_aero_from_kulfan_parameters, KULFAN),
        (nf.get_aero_from_airfoil, airfoil),
        (nf.get_aero_from_coordinates, airfoil.coordinates),
        (nf.get_aero_from_dat_file, dat_file),
    ):
        with pytest.warns(DeprecationWarning, match=f'"{old}".*"{new}"') as record:
            aero = entry_point(geometry, alpha=5.0, Re=1e6, model_size=old)
        # Python hides a DeprecationWarning that does not point at the user's own script.
        assert [warning.filename for warning in record] == [__file__]
        assert aero["CD"] == entry_point(geometry, alpha=5.0, Re=1e6, model_size=new)["CD"]


@pytest.mark.parametrize("include_boundary_layer", [True, False])
@pytest.mark.parametrize("old_key", OLD_KEYS)
def test_old_result_keys(old_key, include_boundary_layer):
    full = nf.get_aero_from_kulfan_parameters(KULFAN, **KWARGS, include_boundary_layer=True)
    aero = nf.get_aero_from_kulfan_parameters(
        KULFAN, **KWARGS, include_boundary_layer=include_boundary_layer
    )
    current_keys = list(aero)
    assert old_key in aero
    for read in (lambda: aero[old_key], lambda: aero.get(old_key)):
        with pytest.warns(DeprecationWarning, match="is from|are from") as record:
            value = read()
        assert [warning.filename for warning in record] == [__file__]
        np.testing.assert_allclose(value, OLD_KEYS[old_key](full), rtol=1e-12)
    # Old code may read an old key while it iterates, so nothing may be added to the dictionary.
    assert list(aero) == current_keys
    assert ("boundary_layer" in current_keys) == include_boundary_layer


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_old_boundary_layer_keys_describe_the_original_call():
    """Without include_boundary_layer=True, they are computed only when they are read."""
    alpha = ALPHA.copy()
    kulfan = {key: np.array(value) for key, value in KULFAN.items()}
    kwargs = KWARGS | dict(mach=0.5, n_crit=5.0, xtr_upper=0.3, xtr_lower=0.2)
    full = nf.get_aero_from_kulfan_parameters(KULFAN, **kwargs, include_boundary_layer=True)
    expected = full["boundary_layer"]["upper"]["H"][..., 5]
    aero = nf.get_aero_from_kulfan_parameters(kulfan, **kwargs | dict(alpha=alpha))
    alpha += 3
    kulfan["upper_weights"] *= 2
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(aero))["upper_bl_H_5"], expected)


def test_value_stored_under_an_old_key():
    aero = nf.get_aero_from_kulfan_parameters(KULFAN, **KWARGS)
    aero["Top_Xtr"] = "stored"
    assert aero["Top_Xtr"] == aero.get("Top_Xtr") == "stored"


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize("include_boundary_layer", [True, False])
def test_results_are_freed_without_the_garbage_collector(include_boundary_layer):
    """A result can hold a lot of memory, so reading an old key must not make it refer to itself."""
    gc.disable()
    try:
        aero = nf.get_aero_from_kulfan_parameters(
            KULFAN, **KWARGS, include_boundary_layer=include_boundary_layer
        )
        aero["upper_bl_H_0"]
        reference = weakref.ref(aero)
        del aero
        assert reference() is None
    finally:
        gc.enable()


@pytest.mark.parametrize("key", ["upper_bl_H_32", "upper_bl_Cf_0", "Cpmin", 0])
def test_unknown_keys(key):
    aero = nf.get_aero_from_kulfan_parameters(KULFAN, **KWARGS)
    with pytest.raises(KeyError, match="this result has analysis_confidence, CL"):
        aero[key]
    assert key not in aero
    assert aero.get(key, "absent") == "absent"


def test_boundary_layer_error_says_how_to_get_it():
    with pytest.raises(KeyError, match="include_boundary_layer=True"):
        nf.get_aero_from_kulfan_parameters(KULFAN, **KWARGS)["boundary_layer"]


def test_script_for_neuralfoil_03_runs_and_shows_the_new_names():
    """The warnings must appear with Python's default filters, once for a loop over stations."""
    code = """
import neuralfoil as nf
aero = nf.get_aero_from_airfoil("naca4412", 5, 1e6, model_size="xxsmall")
aero["Top_Xtr"]
H = [aero[f"upper_bl_H_{i}"] for i in range(32)]
"""
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert run.stderr.count("DeprecationWarning") == 3


@pytest.mark.filterwarnings("error::DeprecationWarning")
@pytest.mark.parametrize("n_crit, shape", [(9.0, ()), ([9.0], (1,)), ([9.0, 5.0], (2,))])
def test_results_have_the_shape_of_the_inputs(n_crit, shape):
    aero = nf.get_aero_from_airfoil(
        "naca4412", 5.0, 1e6, n_crit=n_crit, model_size="xsmall", include_boundary_layer=True
    )
    for value in (aero["CL"], aero["CM"], aero["transition"]["upper"]):
        assert np.shape(value) == shape
        assert isinstance(value, np.ndarray if shape else float)
    assert aero["boundary_layer"]["upper"]["H"].shape == (*shape, 32)


def test_single_results_are_numbers_that_accept_an_index():
    """NumPy 2.4 refuses float() of an array of length 1, which NeuralFoil 0.3 gave."""
    aero = nf.get_aero_from_airfoil("naca4412", 5.0, 1e6, model_size="xsmall")
    array = nf.get_aero_from_airfoil("naca4412", [5.0], 1e6, model_size="xsmall")
    with pytest.warns(DeprecationWarning, match="from NeuralFoil 0.3"):
        old_keys = [(aero[key], array[key]) for key in ("Top_Xtr", "upper_bl_H_3")]
    for number, expected in [(aero[key], array[key]) for key in ("CL", "CD", "CM")] + old_keys:
        assert float(number) == number == pickle.loads(pickle.dumps(number)) == expected[0]
        assert f"{number:.4f}" == f"{expected[0]:.4f}"
        assert not np.iterable(number)
        assert np.ravel(number)[0] == np.atleast_1d(number)[0] == number.item() == number
        with pytest.warns(DeprecationWarning, match="leave out the index") as record:
            assert number[0] == number[-1] == pickle.loads(pickle.dumps(number))[0] == number
        assert {warning.filename for warning in record} == {__file__}


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_released_aerosandbox_interface():
    """AeroSandbox 4.2 reads the old keys, with numbers and with CasADi variables."""
    airfoil = asb.Airfoil("naca4412")
    direct = nf.get_aero_from_airfoil(airfoil, alpha=ALPHA, Re=1e6, model_size="medium")
    conditions = dict(Re=1e6, model_size="medium", include_360_deg_effects=False)
    aero = airfoil.get_aero_from_neuralfoil(**{f"alpha{DEG}": ALPHA}, **conditions)
    # Its compressibility correction changes the lift by 0.5% even at Mach 0, and it takes one of the
    # points as the leading edge.
    np.testing.assert_allclose(aero["CL"], direct["CL"], rtol=1e-2)
    np.testing.assert_allclose(aero["Top_Xtr"], direct["transition"]["upper"], atol=1e-2)

    alpha = casadi.MX.sym("alpha", len(ALPHA))
    symbolic = airfoil.get_aero_from_neuralfoil(**{f"alpha{DEG}": alpha}, **conditions)
    Cpmin = casadi.Function("Cpmin", [alpha], [symbolic["Cpmin"]])(ALPHA)
    np.testing.assert_allclose(np.ravel(Cpmin), aero["Cpmin"], rtol=1e-8)


@pytest.mark.parametrize(
    "name, database_name",
    [("naca4412", "naca4412"), ("NACA 4412", "naca4412"), ("E387", "e387"), ("PW75", "PW75")],
)
def test_airfoil_names(name, database_name):
    by_name = nf.get_aero_from_airfoil(name, alpha=ALPHA, Re=1e6, model_size="xsmall")
    by_object = nf.get_aero_from_airfoil(
        asb.Airfoil(database_name), alpha=ALPHA, Re=1e6, model_size="xsmall"
    )
    np.testing.assert_array_equal(by_name["CL"], by_object["CL"])


@pytest.mark.parametrize(
    "name, message",
    [
        ("nope", "No airfoil is named"),
        ("reversed naca0012", "No airfoil is named"),
        ("e387.DAT", "get_aero_from_dat_file"),
        ("shapes/e387", "get_aero_from_dat_file"),
    ],
)
def test_unknown_airfoil_names_raise(name, message):
    with pytest.raises(ValueError, match=message):
        nf.get_aero_from_airfoil(name, alpha=5.0, Re=1e6)
