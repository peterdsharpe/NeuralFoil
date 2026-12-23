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
