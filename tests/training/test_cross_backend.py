"""Verify equivalence between the NumPy/CasADi and PyTorch model backends."""

from itertools import pairwise

import numpy as np
import pytest
import torch

from neuralfoil import _backend_numpy, _backend_torch, _core, _spec
from neuralfoil._artifact import _add_fused_confidence_distribution
from training.model import Net, _whitener_from_covariance

N_RESIDUAL_BLOCKS = 2
WIDTH = 16


@pytest.fixture(scope="module")
def numpy_weights():
    rng = np.random.default_rng(0)
    return [
        (
            rng.normal(scale=0.1, size=(n_outputs, n_inputs)),
            rng.normal(scale=0.1, size=n_outputs),
        )
        for n_inputs, n_outputs in pairwise(_core.layer_sizes(N_RESIDUAL_BLOCKS, WIDTH))
    ]


@pytest.fixture(scope="module")
def distribution():
    """
    A deterministic, ill-conditioned covariance (cond ~1e7), with its mean,
    Cholesky factor, and whitening transform.
    """
    rng = np.random.default_rng(1)
    basis, _ = np.linalg.qr(rng.normal(size=(_spec.N_INPUTS, _spec.N_INPUTS)))
    eigenvalues = np.geomspace(1e-7, 1, _spec.N_INPUTS)
    covariance = (basis * eigenvalues) @ basis.T
    covariance = (covariance + covariance.T) / 2
    cholesky = np.linalg.cholesky(covariance)
    return {
        "mean": rng.normal(size=_spec.N_INPUTS),
        "whitener": np.linalg.inv(cholesky),
        "covariance": covariance,
        "cholesky": cholesky,
    }


@pytest.fixture(scope="module")
def numpy_distribution(distribution):
    return {
        "mean_inputs_scaled": distribution["mean"],
        "input_whitener_scaled": distribution["whitener"],
    }


@pytest.fixture(scope="module")
def x_batch():
    rng = np.random.default_rng(0)
    return rng.standard_normal((11, _spec.N_INPUTS))


def test_core_torch_matches_numpy_float64(numpy_weights, numpy_distribution, x_batch):
    """Same weights, same inputs, float64 both sides: results must agree to ~machine precision."""
    y_numpy = _core.evaluate_fused(x_batch, numpy_weights, numpy_distribution)

    y_torch = _core.evaluate_fused(
        torch.tensor(x_batch, dtype=torch.float64),
        [(torch.tensor(w), torch.tensor(b)) for w, b in numpy_weights],
        {key: torch.tensor(value) for key, value in numpy_distribution.items()},
        backend=_backend_torch,
    )

    np.testing.assert_allclose(y_torch.numpy(), y_numpy, rtol=1e-12, atol=1e-12)


def test_core_defines_training_topology():
    """The torch wrapper registers parameters; the core owns the architecture."""
    sizes = _core.layer_sizes(n_residual_blocks=2, width=16)
    net = Net(
        mean_inputs_scaled=torch.zeros(_spec.N_INPUTS),
        cov_inputs_scaled=torch.eye(_spec.N_INPUTS),
        n_residual_blocks=2,
        width=16,
    )

    assert sizes == (_spec.N_INPUTS, 16, 16, 16, 16, 16, _spec.N_OUTPUTS)
    assert all(isinstance(layer, torch.nn.Linear) for layer in net.net)
    assert [(layer.in_features, layer.out_features) for layer in net.net] == list(pairwise(sizes))


def test_residual_blocks_start_as_identities():
    torch.manual_seed(0)
    net = Net(
        mean_inputs_scaled=torch.zeros(_spec.N_INPUTS),
        cov_inputs_scaled=torch.eye(_spec.N_INPUTS),
        n_residual_blocks=2,
        width=16,
    )
    layers = [(layer.weight, layer.bias) for layer in net.net]
    x = torch.randn(7, _spec.N_INPUTS)

    for _, second_layer in _core.residual_blocks(net.net):
        assert isinstance(second_layer, torch.nn.Linear)
        torch.testing.assert_close(second_layer.weight, torch.zeros_like(second_layer.weight))
        torch.testing.assert_close(second_layer.bias, torch.zeros_like(second_layer.bias))

    expected = _backend_torch.squareplus(net.net[0](x))
    actual = _core.hidden_layers(x, layers, backend=_backend_torch)
    torch.testing.assert_close(actual, expected)


def test_training_net_matches_numpy_inference(numpy_weights, distribution, x_batch):
    """Exercise parameter ordering and the distribution buffers through ``Net``."""
    net = Net(
        mean_inputs_scaled=torch.tensor(distribution["mean"], dtype=torch.float64),
        cov_inputs_scaled=torch.tensor(distribution["covariance"], dtype=torch.float64),
        n_residual_blocks=N_RESIDUAL_BLOCKS,
        width=WIDTH,
    ).double()
    for layer, (weight, bias) in zip(net.net, numpy_weights, strict=True):
        layer.weight.data.copy_(torch.tensor(weight))
        layer.bias.data.copy_(torch.tensor(bias))

    x = torch.tensor(x_batch, dtype=torch.float64, requires_grad=True)
    y_torch = net(x)

    # Use Net's whitener to isolate backend math from factorization roundoff.
    y_numpy = _core.evaluate_fused(
        x_batch,
        numpy_weights,
        {
            "mean_inputs_scaled": net.mean_inputs_scaled.numpy(),
            "input_whitener_scaled": net.input_whitener_scaled.numpy(),
        },
    )
    np.testing.assert_allclose(y_torch.detach().numpy(), y_numpy, rtol=1e-12, atol=1e-12)

    # Autograd must flow through the model core.
    y_torch.sum().backward()
    assert x.grad is not None and torch.all(torch.isfinite(x.grad))
    for parameter in net.parameters():
        assert parameter.grad is not None


def test_core_torch_float32_close_to_float64(numpy_weights, numpy_distribution, x_batch):
    """Float32 (the training dtype) agrees with float64 to float32 precision."""
    y64 = _core.evaluate_fused(x_batch, numpy_weights, numpy_distribution)
    y32 = _core.evaluate_fused(
        torch.tensor(x_batch, dtype=torch.float32),
        [
            (torch.tensor(w, dtype=torch.float32), torch.tensor(b, dtype=torch.float32))
            for w, b in numpy_weights
        ],
        {
            key: torch.tensor(value, dtype=torch.float32)
            for key, value in numpy_distribution.items()
        },
        backend=_backend_torch,
    )
    np.testing.assert_allclose(y32.numpy(), y64, rtol=2e-3, atol=1e-4)


@pytest.mark.parametrize(
    ("dtype", "value"),
    [(np.float32, -1e4), (np.float64, -1e10)],
)
def test_squareplus_preserves_the_negative_tail(dtype, value):
    x = np.asarray(value, dtype=dtype)
    root = np.sqrt(1 + np.square(x))
    expected = 0.5 / (root - x)

    actual_numpy = _backend_numpy.squareplus(x)
    actual_torch = _backend_torch.squareplus(torch.as_tensor(x)).numpy()

    assert actual_numpy > 0
    np.testing.assert_allclose(actual_numpy, expected, rtol=2 * np.finfo(dtype).eps)
    np.testing.assert_allclose(actual_torch, expected, rtol=2 * np.finfo(dtype).eps)


@pytest.mark.parametrize("autocast_dtype", [torch.bfloat16, torch.float16])
def test_mahalanobis_is_stable_under_mixed_precision(autocast_dtype, distribution):
    """Keep confidence distances stable for an ill-conditioned covariance."""
    mean = distribution["mean"]
    whitener = distribution["whitener"]
    # In-distribution points x = mean + z @ L.T have squared distance ||z||**2,
    # since W @ (x - mean) = L^-1 @ L @ z = z.
    rng = np.random.default_rng(1)
    z = rng.standard_normal((2048, mean.size))
    x = mean + z @ distribution["cholesky"].T
    reference = np.sum(z**2, axis=1)

    torch_distribution = {
        "mean_inputs_scaled": torch.tensor(mean, dtype=torch.float32),
        "input_whitener_scaled": torch.tensor(whitener, dtype=torch.float64),
    }
    x_tensor = torch.tensor(x, dtype=torch.float32, requires_grad=True)
    with torch.autocast(device_type="cpu", dtype=autocast_dtype):
        actual = _core.squared_mahalanobis_distance(
            x_tensor,
            torch_distribution,
            backend=_backend_torch,
        )

    assert actual.dtype == torch.float32
    assert torch.all(torch.isfinite(actual))
    assert torch.all(actual >= 0)
    np.testing.assert_allclose(actual.detach().numpy(), reference, rtol=2e-4, atol=2e-4)
    actual.mean().backward()
    assert torch.all(torch.isfinite(x_tensor.grad))

    # Zero weights isolate the distance term across both symmetry branches.
    width = 16
    torch_layers = [
        (
            torch.zeros((width, _spec.N_INPUTS), dtype=torch.float32),
            torch.zeros(width, dtype=torch.float32),
        ),
        (
            torch.zeros((_spec.N_OUTPUTS, width), dtype=torch.float32),
            torch.zeros(_spec.N_OUTPUTS, dtype=torch.float32),
        ),
    ]
    numpy_layers = [(weight.numpy(), bias.numpy()) for weight, bias in torch_layers]
    numpy_distribution = {"mean_inputs_scaled": mean, "input_whitener_scaled": whitener}
    reference_fused = _core.evaluate_fused(x.astype(np.float64), numpy_layers, numpy_distribution)
    with torch.autocast(device_type="cpu", dtype=autocast_dtype):
        actual_fused = _core.evaluate_fused(
            x_tensor,
            torch_layers,
            torch_distribution,
            backend=_backend_torch,
        )

    assert actual_fused.dtype == torch.float32
    assert torch.all(torch.isfinite(actual_fused))
    np.testing.assert_allclose(
        actual_fused[:, 0].detach().numpy(), reference_fused[:, 0], rtol=2e-4, atol=2e-4
    )
    x_tensor.grad = None
    actual_fused[:, 0].mean().backward()
    assert torch.all(torch.isfinite(x_tensor.grad))


def test_fused_confidence_distance_keeps_its_precision():
    """In data within 5 degrees of zero, cos(alpha) and 1 - cos(alpha)^2 are nearly the same input."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((5_000, _spec.N_INPUTS))
    alpha = np.deg2rad(rng.uniform(-5, 5, len(x)))
    x[:, _spec.INPUT_SLICES[("alpha",)]] = np.stack(
        [np.sin(2 * alpha), np.cos(alpha), 1 - np.cos(alpha) ** 2], axis=1
    )
    whitener = _whitener_from_covariance(torch.from_numpy(np.cov(x, rowvar=False))).numpy()
    base = {"mean_inputs_scaled": x.mean(axis=0), "input_whitener_scaled": whitener}
    fused = _add_fused_confidence_distribution(base)

    def distance(x, mean, whitener):
        return np.sum(((x - mean) @ whitener.T) ** 2, axis=1)

    x_flipped = x @ _spec.INPUT_FLIP_MATRIX
    expected = (distance(x, *base.values()) + distance(x_flipped, *base.values())) / 2
    actual = (
        distance(
            x, fused["confidence_mean_inputs_scaled"], fused["confidence_input_whitener_scaled"]
        )
        + fused["confidence_distance_offset"]
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-9)
