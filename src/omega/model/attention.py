"""Grouped-query causal self-attention for OMEGA."""

from __future__ import annotations

from torch import Tensor, nn
from torch.nn.functional import scaled_dot_product_attention

from omega.model.config import OmegaConfig
from omega.model.rope import RotaryEmbedding


class GroupedQueryCausalSelfAttention(nn.Module):
    """Decoder-only grouped-query causal self-attention.

    Inputs and outputs use shape ``[batch, sequence, d_model]``.
    ``start_pos`` is the absolute position of the first input token. Without
    a KV cache, a nonzero value changes positional encoding but cannot restore
    context from prefix tokens that are not present in ``x``.
    """

    def __init__(self, config: OmegaConfig) -> None:
        super().__init__()

        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.attention_scale = config.attention_scale
        self.dropout = config.dropout

        query_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim

        self.q_proj = nn.Linear(
            self.d_model,
            query_dim,
            bias=False,
        )
        self.k_proj = nn.Linear(
            self.d_model,
            kv_dim,
            bias=False,
        )
        self.v_proj = nn.Linear(
            self.d_model,
            kv_dim,
            bias=False,
        )
        self.out_proj = nn.Linear(
            query_dim,
            self.d_model,
            bias=False,
        )

        self.rotary_embedding = RotaryEmbedding(
            head_dim=self.head_dim,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
        )

    def forward(
        self,
        x: Tensor,
        *,
        start_pos: int = 0,
    ) -> Tensor:
        """Apply grouped-query causal self-attention to ``x``."""

        if x.ndim != 3:
            raise ValueError(
                "Attention expects a rank-3 tensor "
                "[batch, sequence, d_model], "
                f"got shape {tuple(x.shape)}"
            )

        if not x.is_floating_point():
            raise ValueError(
                "Attention requires a floating-point input tensor, "
                f"got dtype {x.dtype}"
            )

        batch_size, sequence_length, input_dim = x.shape

        if sequence_length <= 0:
            raise ValueError(
                "Attention requires a positive sequence length, "
                f"got {sequence_length}"
            )

        if input_dim != self.d_model:
            raise ValueError(
                "Expected final dimension "
                f"{self.d_model}, got {input_dim}"
            )

        query = self.q_proj(x).view(
            batch_size,
            sequence_length,
            self.n_heads,
            self.head_dim,
        )
        key = self.k_proj(x).view(
            batch_size,
            sequence_length,
            self.n_kv_heads,
            self.head_dim,
        )
        value = self.v_proj(x).view(
            batch_size,
            sequence_length,
            self.n_kv_heads,
            self.head_dim,
        )

        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)

        query = self.rotary_embedding(
            query,
            start_pos=start_pos,
        )
        key = self.rotary_embedding(
            key,
            start_pos=start_pos,
        )

        attention_output = self._attend(
            query,
            key,
            value,
            is_causal=True,
        )

        merged = attention_output.transpose(1, 2).contiguous().view(
            batch_size,
            sequence_length,
            self.n_heads * self.head_dim,
        )

        return self.out_proj(merged)

    def _attend(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        *,
        attn_mask: Tensor | None = None,
        is_causal: bool,
    ) -> Tensor:
        """Apply the configured grouped-query attention operation."""

        return scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
            scale=self.attention_scale,
            enable_gqa=True,
        )
