"""Test the coverage and reproducibility of the stratified sampler."""

import numpy as np
import pytest

from neuralfoil import _spec
from training.training_data import sampling


@pytest.fixture(scope="module")
def database():
    return sampling.load_airfoil_database(limit=100)


@pytest.fixture()
def sampler(database):
    return sampling.AirfoilSampler(rng=np.random.default_rng(0), database=database)


def _max_thickness(airfoil):
    return float(np.max(airfoil.local_thickness(np.linspace(0.01, 0.99, 100))))


def _max_camber(airfoil):
    return float(np.max(np.abs(airfoil.local_camber(np.linspace(0.01, 0.99, 100)))))


def test_database_loads(database):
    assert database.shape[1] == 2 * _spec.N_WEIGHTS_PER_SIDE + 2
    assert 50 <= database.shape[0] <= 100


def test_all_strata_produce_valid_airfoils(sampler):
    seen = set()
    for _ in range(60):
        airfoil, stratum = sampler.sample()
        seen.add(stratum)
        assert len(airfoil.upper_weights) == _spec.N_WEIGHTS_PER_SIDE
        assert len(airfoil.lower_weights) == _spec.N_WEIGHTS_PER_SIDE
        assert airfoil.TE_thickness >= 0
        assert np.all(np.isfinite(airfoil.upper_weights))
        assert np.all(np.isfinite(airfoil.lower_weights))
    assert len(seen) >= 5  # the mixture actually mixes


def test_thick_stratum_reaches_very_thick_sections(sampler):
    thicknesses = [_max_thickness(sampler._to_airfoil(sampler.sample_thick())) for _ in range(40)]
    assert max(thicknesses) > 0.35
    assert np.median(thicknesses) > 0.18


def test_thin_cambered_stratum_reaches_avian_like_sections(sampler):
    airfoils = [sampler._to_airfoil(sampler.sample_thin_cambered()) for _ in range(40)]
    cambers = [_max_camber(a) for a in airfoils]
    thicknesses = [_max_thickness(a) for a in airfoils]
    assert max(cambers) > 0.12  # strongly cambered...
    assert np.median(thicknesses) < 0.09  # ...and thin


def _wiggliness(params):
    """Sum of squared second differences of the CST weights (the paper's regularization metric)."""
    upper, lower = params[..., :8], params[..., 8:16]
    return (np.diff(upper, n=2, axis=-1) ** 2).sum(-1) + (np.diff(lower, n=2, axis=-1) ** 2).sum(-1)


def test_high_frequency_stratum_energizes_wiggle_content(sampler, database):
    samples = np.stack([sampler.sample_high_frequency() for _ in range(80)])
    database_median = np.median(_wiggliness(database))
    assert np.median(_wiggliness(samples)) > 2.5 * database_median
    assert np.quantile(_wiggliness(samples), 0.95) > 8 * database_median


def test_uniform_box_explores_beyond_database(sampler, database):
    samples = np.stack([sampler.sample_uniform_box() for _ in range(200)])
    fraction_outside = np.mean(
        np.any(
            (samples < database.min(axis=0)) | (samples > database.max(axis=0)),
            axis=1,
        )
    )
    assert fraction_outside > 0.9


def test_sampling_is_deterministic_given_seed(database):
    def draw(seed):
        s = sampling.AirfoilSampler(np.random.default_rng(seed), database)
        airfoil, stratum = s.sample()
        return stratum, airfoil.upper_weights, airfoil.lower_weights

    s1, u1, l1 = draw(42)
    s2, u2, l2 = draw(42)
    assert s1 == s2
    np.testing.assert_array_equal(u1, u2)
    np.testing.assert_array_equal(l1, l2)


def test_flat_plate_stratum_is_thin_with_camber_span(sampler):
    airfoils = [sampler._to_airfoil(sampler.sample_flat_plate()) for _ in range(40)]
    thicknesses = [_max_thickness(a) for a in airfoils]
    cambers = [_max_camber(a) for a in airfoils]
    assert np.median(thicknesses) < 0.03  # plate-like
    assert max(cambers) > 0.15  # reaches strongly-curved membranes
    assert min(cambers) < 0.05  # ...and near-flat plates


def test_bluff_body_stratum_approaches_cylinder_limit(sampler):
    airfoils = [sampler._to_airfoil(sampler.sample_bluff_body()) for _ in range(40)]
    thicknesses = [_max_thickness(a) for a in airfoils]
    assert np.median(thicknesses) > 0.45
    assert max(thicknesses) > 0.8  # near the cylinder end of the spectrum
    te = [a.TE_thickness for a in airfoils]
    assert max(te) > 0.1  # blunt trailing edges represented


def test_extrapolated_blend_leaves_convex_hull(sampler, database):
    samples = np.stack([sampler.sample_extrapolated_blend() for _ in range(200)])
    fraction_outside_range = np.mean(
        np.any(
            (samples < database.min(axis=0)) | (samples > database.max(axis=0)),
            axis=1,
        )
    )
    assert fraction_outside_range > 0.3


def test_flow_sampler_contract():
    rng = np.random.default_rng(0)
    flow_sampler = sampling.FlowSampler(rng)
    machs = []
    for _ in range(200):
        flow = flow_sampler.sample()
        assert flow.alphas.shape == (7,)
        assert flow.Re > 0
        assert 0 <= flow.mach <= 0.7
        assert 0 <= flow.n_crit <= 18
        assert 0 <= flow.xtr_upper <= 1 and 0 <= flow.xtr_lower <= 1
        machs.append(flow.mach)
    assert 0.2 < np.mean(np.array(machs) == 0) < 0.6  # the incompressible spike

    with pytest.raises(ValueError, match="mode"):
        sampling.FlowSampler(rng, mode="practicle")
