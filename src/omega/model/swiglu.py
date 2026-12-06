"""SwiGLU feed-forward network for OMEGA."""

from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor, nn

from omega.model.config import OmegaConfig


class SwiGLU(nn.Module):
    """Apply a bias-free SwiGLU feed-forward transformation.

    Inputs and outputs use shape ``[batch, sequence, d_model]``.
    """

    def __init__(self, config: OmegaConfig) -> None:
        super().__init__()

        self.d_model = config.d_model
        self.ffn_hidden_size = config.ffn_hidden_size

        self.gate_proj = nn.Linear(
            self.d_model,
            self.ffn_hidden_size,
            bias=False,
        )
        self.up_proj = nn.Linear(
            self.d_model,
            self.ffn_hidden_size,
            bias=False,
        )
        self.down_proj = nn.Linear(
            self.ffn_hidden_size,
            self.d_model,
            bias=False,
        )

    def forward(self, x: Tensor) -> Tensor:
        """Apply the SwiGLU transformation to ``x``."""

        if x.ndim != 3:
            raise ValueError(
                "SwiGLU expects a rank-3 tensor "
                "[batch, sequence, d_model], "
                f"got shape {tuple(x.shape)}"
            )

        if not x.is_floating_point():
            raise ValueError(
                "SwiGLU requires a floating-point input tensor, "
                f"got dtype {x.dtype}"
            )

        _, sequence_length, input_dim = x.shape

        if sequence_length <= 0:
            raise ValueError(
                "SwiGLU requires a positive sequence length, "
                f"got {sequence_length}"
            )

        if input_dim != self.d_model:
            raise ValueError(
                "Expected final dimension "
                f"{self.d_model}, got {input_dim}"
            )

        gate = self.gate_proj(x)
        up = self.up_proj(x)

        hidden = F.silu(gate) * up

        return self.down_proj(hidden)
