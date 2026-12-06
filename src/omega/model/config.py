"""Configuration definitions for OMEGA neural models."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class OmegaConfig:
    """Configuration for an OMEGA causal language model."""

    # ------------------------------------------------------------------
    # Token space
    # ------------------------------------------------------------------

    vocab_size: int = 16_384
    max_seq_len: int = 512

    # ------------------------------------------------------------------
    # Backbone
    # ------------------------------------------------------------------

    d_model: int = 256
    n_layers: int = 6

    # ------------------------------------------------------------------
    # Attention
    # ------------------------------------------------------------------

    # Number of query heads.
    n_heads: int = 8

    # Number of key/value heads.
    #
    # n_kv_heads < n_heads gives Grouped-Query Attention (GQA).
    #
    # Example:
    #   n_heads = 8
    #   n_kv_heads = 2
    #
    # Four query heads therefore share each KV head.
    n_kv_heads: int = 2

    # ------------------------------------------------------------------
    # Feed-forward network
    # ------------------------------------------------------------------

    ffn_hidden_size: int = 1024

    # ------------------------------------------------------------------
    # Numerical behavior
    # ------------------------------------------------------------------

    rms_norm_eps: float = 1e-5

    # Standard deviation for model-level weight initialization.
    initializer_std: float = 0.02

    # Base frequency used by Rotary Position Embeddings.
    rope_theta: float = 10_000.0

    # ------------------------------------------------------------------
    # Regularization
    # ------------------------------------------------------------------

    dropout: float = 0.0

    # ------------------------------------------------------------------
    # Architecture behavior
    # ------------------------------------------------------------------

    tie_word_embeddings: bool = True

    def __post_init__(self) -> None:
        """Validate architecture invariants."""

        positive_int_fields = {
            "vocab_size": self.vocab_size,
            "max_seq_len": self.max_seq_len,
            "d_model": self.d_model,
            "n_layers": self.n_layers,
            "n_heads": self.n_heads,
            "n_kv_heads": self.n_kv_heads,
            "ffn_hidden_size": self.ffn_hidden_size,
        }

        for name, value in positive_int_fields.items():
            if value <= 0:
                raise ValueError(
                    f"{name} must be positive, got {value}"
                )

        # d_model must split evenly across query heads.
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                "d_model must be divisible by n_heads: "
                f"{self.d_model} % {self.n_heads} != 0"
            )

        # RoPE operates on pairs of dimensions.
        if self.head_dim % 2 != 0:
            raise ValueError(
                "head_dim must be even for RoPE: "
                f"got {self.head_dim}"
            )

        # GQA requires an integer number of query heads per KV head.
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                "n_heads must be divisible by n_kv_heads: "
                f"{self.n_heads} % {self.n_kv_heads} != 0"
            )

        if self.n_kv_heads > self.n_heads:
            raise ValueError(
                "n_kv_heads cannot exceed n_heads: "
                f"{self.n_kv_heads} > {self.n_heads}"
            )

        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(
                "dropout must satisfy 0 <= dropout < 1, "
                f"got {self.dropout}"
            )

        if self.rms_norm_eps <= 0.0:
            raise ValueError(
                "rms_norm_eps must be positive, "
                f"got {self.rms_norm_eps}"
            )

        if (
            not isinstance(self.initializer_std, (int, float))
            or isinstance(self.initializer_std, bool)
        ):
            raise TypeError(
                "initializer_std must be a real number, "
                f"got {self.initializer_std!r}"
            )

        if (
            not math.isfinite(self.initializer_std)
            or self.initializer_std <= 0.0
        ):
            raise ValueError(
                "initializer_std must be finite and positive, "
                f"got {self.initializer_std}"
            )

        if self.rope_theta <= 0.0:
            raise ValueError(
                "rope_theta must be positive, "
                f"got {self.rope_theta}"
            )

    @property
    def head_dim(self) -> int:
        """Return the dimension of one attention head."""

        return self.d_model // self.n_heads

    @property
    def query_groups(self) -> int:
        """Return the number of query heads sharing each KV head."""

        return self.n_heads // self.n_kv_heads

    @property
    def kv_dim(self) -> int:
        """Return the total projected dimension for keys or values."""

        return self.n_kv_heads * self.head_dim

    @property
    def attention_scale(self) -> float:
        """Return the scaled-dot-product attention factor."""

        return self.head_dim**-0.5


def omega_r0_debug_config() -> OmegaConfig:
    """Return the initial OMEGA-R0 debugging configuration."""

    return OmegaConfig(
        vocab_size=16_384,
        max_seq_len=512,
        d_model=256,
        n_layers=6,
        n_heads=8,
        n_kv_heads=2,
        ffn_hidden_size=1024,
        rms_norm_eps=1e-5,
        initializer_std=0.02,
        rope_theta=10_000.0,
        dropout=0.0,
        tie_word_embeddings=True,
    )
