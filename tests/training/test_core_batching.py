"""Batch-shape and symmetry-packing tests for the model core."""

import casadi as cas
import numpy as np
import pytest
import torch

from neuralfoil import _core, _spec
from neuralfoil._artifact import _add_fused_confidence_distribution
from training.model import Net


def _random_problem(seed: int = 0):
    rng = np.random.default_rng(seed)
    layers = [
        (
            rng.normal(scale=0.1, size=(19, _spec.N_INPUTS)),
            rng.normal(scale=0.1, size=19),
        ),
        (
            rng.normal(scale=0.1, size=(19, 19)),
            rng.normal(scale=0.1, size=19),
        ),
        (
            rng.normal(scale=0.1, size=(19, 19)),
            rng.normal(scale=0.1, size=19),
        ),
        (
            rng.normal(scale=0.1, size=(_spec.N_OUTPUTS, 19)),
            rng.normal(scale=0.1, size=_spec.N_OUTPUTS),
        ),
    ]
    distribution = {
        "mean_inputs_scaled": rng.normal(scale=0.1, size=_spec.N_INPUTS),
        "input_whitener_scaled": rng.normal(scale=0.1, size=(_spec.N_INPUTS, _spec.N_INPUTS)),
    }
    return rng, layers, distribution


def _separate_branch_reference(x, layers, distribution):
    """Evaluate each symmetry branch separately as an equivalence reference."""
    batch_shape = x.shape[:-1]

    def single_branch_forward(x):
        def squareplus(value):
            return 0.5 * (value + np.sqrt(1 + value**2))

        x = x.reshape(-1, x.shape[-1])
        x = squareplus(x @ layers[0][0].T + layers[0][1])
        branch = x @ layers[1][0].T + layers[1][1]
        branch = squareplus(branch) @ layers[2][0].T + layers[2][1]
        x = x + branch
        x = x @ layers[3][0].T + layers[3][1]
        return x.reshape(*batch_shape, _spec.N_OUTPUTS)

    x_flipped = x @ _spec.INPUT_FLIP_MATRIX
    y = single_branch_forward(x)
    y_unflipped = single_branch_forward(x_flipped) @ _spec.OUTPUT_FLIP_MATRIX
    y_fused = (y + y_unflipped) / 2

    correction = (
        _core.squared_mahalanobis_distance(x, distribution)
        + _core.squared_mahalanobis_distance(x_flipped, distribution)
    ) / (4 * _spec.N_INPUTS)
    y_fused = np.concatenate(
        [y_fused[..., 0:1] - correction[..., None], y_fused[..., 1:]],
        axis=-1,
    )
    return np.concatenate(
        [
            y_fused[..., 0:4],
            np.clip(y_fused[..., 4:5], 0, 1),
            np.clip(y_fused[..., 5:6], 0, 1),
            y_fused[..., 6:],
        ],
        axis=-1,
    )


@pytest.mark.parametrize("batch_shape", [(), (5,), (2, 3)])
def test_fused_confidence_distance_matches_two_branch_reference(batch_shape):
    rng, layers, distribution = _random_problem()
    x = rng.normal(size=(*batch_shape, _spec.N_INPUTS))
    prepared = _add_fused_confidence_distribution(distribution)

    actual = _core.evaluate_fused(x, layers, prepared)
    expected = _core.evaluate_fused(x, layers, distribution)

    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-13)


@pytest.mark.parametrize("batch_shape", [(), (5,), (2, 3), (2, 3, 4)])
def test_fused_forward_preserves_arbitrary_batch_dimensions(batch_shape):
    rng, layers, distribution = _random_problem()
    x = rng.normal(size=(*batch_shape, _spec.N_INPUTS))

    actual = _core.evaluate_fused(x, layers, distribution)
    expected = _separate_branch_reference(x, layers, distribution)

    assert actual.shape == (*batch_shape, _spec.N_OUTPUTS)
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-14)


def test_fused_forward_dispatches_the_network_once(monkeypatch):
    rng, layers, distribution = _random_problem()
    x = rng.normal(size=(2, 3, _spec.N_INPUTS))
    calls = []
    hidden_layers = _core.hidden_layers

    def record_call(x, *args, **kwargs):
        calls.append(x.shape)
        return hidden_layers(x, *args, **kwargs)

    monkeypatch.setattr(_core, "hidden_layers", record_call)
    _core.evaluate_fused(x, layers, distribution)

    assert calls == [(2, 3, 2, _spec.N_INPUTS)]


def test_training_net_preserves_batch_dimensions_and_gradients():
    torch.manual_seed(0)
    net = Net(
        mean_inputs_scaled=torch.zeros(_spec.N_INPUTS, dtype=torch.float64),
        cov_inputs_scaled=torch.eye(_spec.N_INPUTS, dtype=torch.float64),
        n_residual_blocks=1,
        width=16,
    ).double()
    x = torch.randn(2, 3, 4, _spec.N_INPUTS, dtype=torch.float64, requires_grad=True)

    actual = net(x)
    numpy_layers = [
        (layer.weight.detach().numpy(), layer.bias.detach().numpy()) for layer in net.net
    ]
    expected = _core.evaluate_fused(
        x.detach().numpy(),
        numpy_layers,
        {
            "mean_inputs_scaled": net.mean_inputs_scaled.numpy(),
            "input_whitener_scaled": net.input_whitener_scaled.numpy(),
        },
    )

    assert actual.shape == (2, 3, 4, _spec.N_OUTPUTS)
    np.testing.assert_allclose(actual.detach().numpy(), expected, rtol=1e-12, atol=1e-12)

    actual.square().mean().backward()
    assert x.grad is not None and torch.all(torch.isfinite(x.grad))
    assert all(parameter.grad is not None for parameter in net.parameters())


def test_casadi_row_packing_matches_numpy_and_is_differentiable():
    rng, layers, distribution = _random_problem()
    x_values = rng.normal(size=(2, _spec.N_INPUTS))
    x = cas.MX.sym("x", *x_values.shape)

    y = _core.evaluate_fused(x, layers, distribution)
    objective = cas.sum1(cas.sum2(y))
    evaluate = cas.Function("evaluate", [x], [y, cas.jacobian(objective, cas.vec(x))])
    actual, jacobian = evaluate(x_values)

    expected = _core.evaluate_fused(x_values, layers, distribution)
    np.testing.assert_allclose(np.asarray(actual), expected, rtol=1e-12, atol=1e-12)
    assert y.shape == (2, _spec.N_OUTPUTS)
    assert np.all(np.isfinite(np.asarray(jacobian)))
