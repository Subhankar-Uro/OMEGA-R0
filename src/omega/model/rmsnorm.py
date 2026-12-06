"""Root Mean Square Layer Normalization for OMEGA."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization.

    RMSNorm normalizes activations using their root-mean-square
    magnitude without subtracting the mean.

    Given input x:

        rms(x) = sqrt(mean(x^2) + eps)

        y = weight * x / rms(x)
    """

    def __init__(
        self,
        dim: int,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()

        if dim <= 0:
            raise ValueError(
                f"dim must be positive, got {dim}"
            )

        if eps <= 0.0:
            raise ValueError(
                f"eps must be positive, got {eps}"
            )

        self.dim = dim
        self.eps = eps

        self.weight = nn.Parameter(
            torch.ones(dim)
        )

    def forward(self, x: Tensor) -> Tensor:
        """Normalize the final dimension of x."""

        if x.shape[-1] != self.dim:
            raise ValueError(
                "Expected final dimension "
                f"{self.dim}, got {x.shape[-1]}"
            )

        input_dtype = x.dtype

        # Compute normalization statistics in FP32 for improved
        # numerical stability when the model runs in FP16/BF16.
        x_float = x.float()

        rms_inverse = torch.rsqrt(
            x_float.pow(2).mean(dim=-1, keepdim=True)
            + self.eps
        )

        normalized = x_float * rms_inverse

        return (
            normalized.to(input_dtype)
            * self.weight.to(input_dtype)
        )
