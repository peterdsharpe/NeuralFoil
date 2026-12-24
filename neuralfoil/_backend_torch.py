"""PyTorch implementation of the array operations used by :mod:`neuralfoil._core`.

Public inference never imports this optional backend.
"""

import torch

from neuralfoil import _spec


def linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Applies a linear layer over the last axis, preserving all leading axes."""
    return torch.nn.functional.linear(x, weight, bias)


def feature_slice(x: torch.Tensor, start: int, stop: int | None = None) -> torch.Tensor:
    return x[..., start:stop]


def feature_item(x: torch.Tensor, index: int) -> torch.Tensor:
    return x[..., index]


def concatenate_features(arrays: list[torch.Tensor]) -> torch.Tensor:
    return torch.cat(arrays, dim=-1)


def add_feature_axis(x: torch.Tensor) -> torch.Tensor:
    return x.unsqueeze(-1)


def stack_symmetry_branches(x: torch.Tensor, x_flipped: torch.Tensor) -> torch.Tensor:
    return torch.stack((x, x_flipped), dim=-2)


def unstack_symmetry_branches(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return x[..., 0, :], x[..., 1, :]


def clip(x: torch.Tensor, lower: float, upper: float) -> torch.Tensor:
    return torch.clamp(x, lower, upper)


def exp(x: torch.Tensor) -> torch.Tensor:
    return torch.exp(x)


def log(x: torch.Tensor) -> torch.Tensor:
    return torch.log(x)


def log10(x: torch.Tensor) -> torch.Tensor:
    return torch.log10(x)


def sqrt(x: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(x)


def abs(x: torch.Tensor) -> torch.Tensor:
    return torch.abs(x)


def sind(x: torch.Tensor) -> torch.Tensor:
    return torch.sin(torch.deg2rad(x))


def cosd(x: torch.Tensor) -> torch.Tensor:
    return torch.cos(torch.deg2rad(x))


def tanh(x: torch.Tensor) -> torch.Tensor:
    return torch.tanh(x)


def squareplus(x: torch.Tensor) -> torch.Tensor:
    """Evaluate Squareplus with ``b=1``, stably on the negative branch."""
    root = torch.sqrt(1 + x.square())
    negative_denominator = root - torch.clamp_max(x, 0)
    return torch.where(x >= 0, 0.5 * (x + root), 0.5 / negative_denominator)


def flip_features(x: torch.Tensor, flip: _spec.LatentFlip) -> torch.Tensor:
    """Apply an exact signed permutation over the last axis."""
    indices = torch.as_tensor(flip.indices, device=x.device)
    signs = torch.as_tensor(flip.signs, dtype=x.dtype, device=x.device)
    return x[..., indices] * signs


def fused_output(
    hidden: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, flip: _spec.LatentFlip
) -> torch.Tensor:
    """Apply the output layer to both symmetry branches, and average them."""
    y, y_flipped = unstack_symmetry_branches(linear(hidden, weight, bias))
    return (y + flip_features(y_flipped, flip)) / 2


def squared_mahalanobis_distance(
    x: torch.Tensor, mean: torch.Tensor, whitener: torch.Tensor
) -> torch.Tensor:
    """Compute the whitened confidence distance outside mixed-precision autocast."""
    work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    with torch.autocast(device_type=x.device.type, enabled=False):
        centered = x.to(work_dtype) - mean.to(device=x.device, dtype=work_dtype)
        transformed = torch.nn.functional.linear(
            centered,
            whitener.to(device=x.device, dtype=work_dtype),
        )
        return torch.sum(transformed.square(), dim=-1)
