"""Rotary Position Embeddings for OMEGA."""

from __future__ import annotations

import torch
from torch import Tensor, nn


def build_rope_cache(
    head_dim: int,
    max_seq_len: int,
    theta: float = 10_000.0,
) -> tuple[Tensor, Tensor]:
    """Build cosine and sine tables for rotary embeddings.

    Returns:
        cos: Shape [max_seq_len, head_dim // 2].
        sin: Shape [max_seq_len, head_dim // 2].
    """

    if head_dim <= 0:
        raise ValueError(
            f"head_dim must be positive, got {head_dim}"
        )

    if head_dim % 2 != 0:
        raise ValueError(
            "head_dim must be even for RoPE, "
            f"got {head_dim}"
        )

    if max_seq_len <= 0:
        raise ValueError(
            "max_seq_len must be positive, "
            f"got {max_seq_len}"
        )

    if theta <= 0.0:
        raise ValueError(
            f"theta must be positive, got {theta}"
        )

    dimension_indices = torch.arange(
        0,
        head_dim,
        2,
        dtype=torch.float32,
    )

    inverse_frequencies = 1.0 / (
        theta ** (dimension_indices / head_dim)
    )

    positions = torch.arange(
        max_seq_len,
        dtype=torch.float32,
    )

    frequencies = torch.outer(
        positions,
        inverse_frequencies,
    )

    return frequencies.cos(), frequencies.sin()


def apply_rotary_embedding(
    x: Tensor,
    cos: Tensor,
    sin: Tensor,
    *,
    start_pos: int = 0,
) -> Tensor:
    """Apply rotary position embeddings to a Q/K tensor.

    Expected input shape:

        [batch, heads, sequence, head_dim]

    `start_pos` allows the same function to work later with
    autoregressive KV-cache decoding.
    """

    if x.ndim != 4:
        raise ValueError(
            "RoPE expects a rank-4 tensor "
            "[batch, heads, sequence, head_dim], "
            f"got shape {tuple(x.shape)}"
        )

    if not x.is_floating_point():
        raise ValueError(
            "RoPE requires a floating-point input tensor, "
            f"got dtype {x.dtype}"
        )

    if x.shape[-1] <= 0:
        raise ValueError(
            "RoPE requires a positive head dimension, "
            f"got {x.shape[-1]}"
        )

    if x.shape[-1] % 2 != 0:
        raise ValueError(
            "RoPE requires an even head dimension, "
            f"got {x.shape[-1]}"
        )

    if not isinstance(start_pos, int) or isinstance(start_pos, bool):
        raise TypeError(
            "start_pos must be an integer, "
            f"got {start_pos!r}"
        )

    if start_pos < 0:
        raise ValueError(
            f"start_pos must be non-negative, got {start_pos}"
        )

    sequence_length = x.shape[-2]
    half_dim = x.shape[-1] // 2
    end_pos = start_pos + sequence_length

    if cos.ndim != 2 or sin.ndim != 2:
        raise ValueError(
            "cos and sin caches must both have rank 2"
        )

    if cos.shape != sin.shape:
        raise ValueError(
            "cos and sin caches must have identical shapes"
        )

    if cos.shape[1] != half_dim:
        raise ValueError(
            "RoPE cache dimension does not match input: "
            f"expected {half_dim}, got {cos.shape[1]}"
        )

    if end_pos > cos.shape[0]:
        raise ValueError(
            "Requested positions exceed RoPE cache: "
            f"end_pos={end_pos}, cache={cos.shape[0]}"
        )

    input_dtype = x.dtype

    # Compute the rotation in FP32 for numerical stability.
    x_float = x.float()

    x_even = x_float[..., 0::2]
    x_odd = x_float[..., 1::2]

    cos_slice = cos[start_pos:end_pos].to(
        device=x.device,
        dtype=torch.float32,
    )
    sin_slice = sin[start_pos:end_pos].to(
        device=x.device,
        dtype=torch.float32,
    )

    # Broadcast across batch and attention heads.
    cos_slice = cos_slice.unsqueeze(0).unsqueeze(0)
    sin_slice = sin_slice.unsqueeze(0).unsqueeze(0)

    rotated_even = (
        x_even * cos_slice
        - x_odd * sin_slice
    )

    rotated_odd = (
        x_even * sin_slice
        + x_odd * cos_slice
    )

    rotated = torch.stack(
        (rotated_even, rotated_odd),
        dim=-1,
    ).flatten(-2)

    return rotated.to(input_dtype)


class RotaryEmbedding(nn.Module):
    """Cached rotary position embedding module."""

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int,
        theta: float = 10_000.0,
    ) -> None:
        super().__init__()

        cos, sin = build_rope_cache(
            head_dim=head_dim,
            max_seq_len=max_seq_len,
            theta=theta,
        )

        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = theta

        self.cos_cached: Tensor
        self.register_buffer(
            "cos_cached",
            cos,
            persistent=False,
        )

        self.sin_cached: Tensor
        self.register_buffer(
            "sin_cached",
            sin,
            persistent=False,
        )

    def forward(
        self,
        x: Tensor,
        *,
        start_pos: int = 0,
    ) -> Tensor:
        """Rotate x according to its sequence positions."""

        self._ensure_fp32_cache(x.device)

        return apply_rotary_embedding(
            x,
            self.cos_cached,
            self.sin_cached,
            start_pos=start_pos,
        )

    def _ensure_fp32_cache(self, device: torch.device) -> None:
        """Keep exact FP32 caches on the activation device."""

        cache_is_fp32 = (
            self.cos_cached.dtype == torch.float32
            and self.sin_cached.dtype == torch.float32
        )

        if not cache_is_fp32:
            cos, sin = build_rope_cache(
                head_dim=self.head_dim,
                max_seq_len=self.max_seq_len,
                theta=self.theta,
            )
            self.cos_cached = cos.to(device=device)
            self.sin_cached = sin.to(device=device)
            return

        if self.cos_cached.device != device:
            self.cos_cached = self.cos_cached.to(device=device)
            self.sin_cached = self.sin_cached.to(device=device)
