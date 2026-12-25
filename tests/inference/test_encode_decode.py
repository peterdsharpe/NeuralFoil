"""Test that output encoding and decoding remain inverse transforms."""

import numpy as np

from neuralfoil import _core, _spec
from tests.fixtures.common import random_outputs


def test_encode_decode_outputs_roundtrip():
    rng = np.random.default_rng(0)
    n_cases = 13
    Re = 10 ** rng.uniform(4, 8, n_cases)
    outputs = random_outputs(rng, n_cases)

    latent = _core.encode_outputs(outputs, Re=Re)
    y_fused = np.stack([np.asarray(column) for column in latent], axis=-1)

    decoded = _core.decode_outputs(y_fused, Re=Re)

    for field in _spec.SCHEMA.outputs:
        if field.key_path == ("analysis_confidence",):
            continue  # not a round-trip quantity (label vs. sigmoid-of-logit)
        np.testing.assert_allclose(
            _spec.get_key_path(decoded, field.key_path),
            _spec.get_key_path(outputs, field.key_path),
            rtol=1e-9,
            atol=1e-12,
            err_msg=".".join(field.key_path),
        )


def test_confidence_does_not_change_up_to_the_largest_mach_number_of_the_training_data():
    y_fused, mach = np.zeros((3, _spec.N_OUTPUTS)), np.array([0.0, _spec.MAX_MACH, 0.8])
    decoded = _core.decode_outputs(y_fused, Re=1e6, mach=mach, include_boundary_layer=False)
    without, at_the_limit, beyond = decoded["analysis_confidence"]
    assert without == at_the_limit == 0.5 > beyond
