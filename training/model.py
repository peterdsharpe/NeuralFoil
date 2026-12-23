"""Expose NeuralFoil's model core as a PyTorch module."""

from itertools import pairwise

import torch

from neuralfoil import _backend_torch, _core


def _whitener_from_covariance(covariance: torch.Tensor) -> torch.Tensor:
    """Compute a float64 whitening transform from a covariance matrix."""
    covariance = covariance.double()
    covariance = (covariance + covariance.T) / 2
    covariance_cholesky = torch.linalg.cholesky(covariance)
    return torch.linalg.solve_triangular(
        covariance_cholesky,
        torch.eye(covariance.shape[0], dtype=covariance.dtype, device=covariance.device),
        upper=False,
    )


class Net(torch.nn.Module):
    mean_inputs_scaled: torch.Tensor
    input_whitener_scaled: torch.Tensor

    def __init__(
        self,
        mean_inputs_scaled: torch.Tensor,
        cov_inputs_scaled: torch.Tensor,
        n_residual_blocks: int,
        width: int,
    ):
        """
        Args:
            mean_inputs_scaled: Mean of the training data in the input latent
                space, shape (N_INPUTS,).
            cov_inputs_scaled: Covariance of the training data in the input
                latent space, shape (N_INPUTS, N_INPUTS).
            n_residual_blocks: Number of two-layer residual blocks.
            width: Neurons per hidden layer.
        """
        super().__init__()

        layers = [
            torch.nn.Linear(n_inputs, n_outputs)
            for n_inputs, n_outputs in pairwise(_core.layer_sizes(n_residual_blocks, width))
        ]
        # Each residual block starts as the identity.
        for _, second_layer in _core.residual_blocks(layers):
            torch.nn.init.zeros_(second_layer.weight)
            torch.nn.init.zeros_(second_layer.bias)
        self.net = torch.nn.ModuleList(layers)

        # Checkpoints store these separately from the model parameters.
        self.register_buffer("mean_inputs_scaled", mean_inputs_scaled, persistent=False)
        self.register_buffer(
            "input_whitener_scaled",
            _whitener_from_covariance(cov_inputs_scaled),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _core.evaluate_fused(
            x,
            layer_weights_and_biases=[(layer.weight, layer.bias) for layer in self.net],
            input_distribution={
                "mean_inputs_scaled": self.mean_inputs_scaled,
                "input_whitener_scaled": self.input_whitener_scaled,
            },
            backend=_backend_torch,
        )
