"""Token embeddings for OMEGA."""

from __future__ import annotations

from typing import cast

import torch
from torch import Tensor, nn

from omega.model.config import OmegaConfig


class TokenEmbedding(nn.Module):
    """Map token IDs to hidden states without positional information.

    Inputs use shape ``[batch, sequence]`` and outputs use shape
    ``[batch, sequence, d_model]``.
    """

    def __init__(self, config: OmegaConfig) -> None:
        super().__init__()

        self.vocab_size = config.vocab_size
        self.d_model = config.d_model
        self.embedding = nn.Embedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.d_model,
        )

    @property
    def weight(self) -> nn.Parameter:
        """Return the underlying embedding parameter for future tying."""

        return cast(nn.Parameter, self.embedding.weight)

    def forward(self, token_ids: Tensor) -> Tensor:
        """Look up token embeddings for a rank-2 token ID tensor."""

        if token_ids.ndim != 2:
            raise ValueError(
                "TokenEmbedding expects a rank-2 tensor "
                "[batch, sequence], "
                f"got shape {tuple(token_ids.shape)}"
            )

        if token_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError(
                "TokenEmbedding requires torch.int32 or torch.int64 "
                f"token IDs, got dtype {token_ids.dtype}"
            )

        sequence_length = token_ids.shape[1]

        if sequence_length <= 0:
            raise ValueError(
                "TokenEmbedding requires a positive sequence length, "
                f"got {sequence_length}"
            )

        return self.embedding(token_ids)
