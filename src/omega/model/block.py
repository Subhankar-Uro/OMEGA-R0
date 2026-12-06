"""Pre-normalized Transformer decoder block for OMEGA."""

from __future__ import annotations

from torch import Tensor, nn

from omega.model.attention import GroupedQueryCausalSelfAttention
from omega.model.config import OmegaConfig
from omega.model.rmsnorm import RMSNorm
from omega.model.swiglu import SwiGLU


class TransformerBlock(nn.Module):
    """Compose pre-normalized attention and SwiGLU residual branches.

    Inputs and outputs use shape ``[batch, sequence, d_model]``.
    """

    def __init__(self, config: OmegaConfig) -> None:
        super().__init__()

        self.attention_norm = RMSNorm(
            config.d_model,
            eps=config.rms_norm_eps,
        )
        self.attention = GroupedQueryCausalSelfAttention(config)
        self.ffn_norm = RMSNorm(
            config.d_model,
            eps=config.rms_norm_eps,
        )
        self.swiglu = SwiGLU(config)

    def forward(
        self,
        x: Tensor,
        *,
        start_pos: int = 0,
    ) -> Tensor:
        """Apply the pre-normalized decoder block to ``x``."""

        if x.ndim != 3:
            raise ValueError(
                "TransformerBlock expects a rank-3 tensor "
                "[batch, sequence, d_model], "
                f"got shape {tuple(x.shape)}"
            )

        attention_input = self.attention_norm(x)

        attention_output = self.attention(
            attention_input,
            start_pos=start_pos,
        )

        hidden = x + attention_output

        ffn_input = self.ffn_norm(hidden)

        ffn_output = self.swiglu(ffn_input)

        output = hidden + ffn_output

        return output
