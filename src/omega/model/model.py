"""Complete decoder-only language model for OMEGA-R0-A."""

from __future__ import annotations

import math
from typing import cast

from torch import Tensor, nn

from omega.model.block import TransformerBlock
from omega.model.config import OmegaConfig
from omega.model.embedding import TokenEmbedding
from omega.model.lm_head import LMHead
from omega.model.rmsnorm import RMSNorm


class OmegaDecoderLM(nn.Module):
    """Compose the complete OMEGA-R0-A causal decoder language model.

    Inputs are integer token IDs with shape ``[batch, sequence]``. Outputs are
    raw vocabulary logits with shape ``[batch, sequence, vocab_size]``.

    ``start_pos`` selects the absolute RoPE positions for the supplied tokens.
    It does not provide key/value context for an omitted prefix. Until a later
    KV-cache milestone, a chunk beginning at position N can attend only within
    that supplied chunk.
    """

    def __init__(self, config: OmegaConfig) -> None:
        super().__init__()

        self.config = config
        self.token_embedding = TokenEmbedding(config)
        self.blocks = nn.ModuleList(
            TransformerBlock(config)
            for _ in range(config.n_layers)
        )
        self.final_norm = RMSNorm(
            config.d_model,
            eps=config.rms_norm_eps,
        )
        self.lm_head = LMHead(
            config,
            weight=(
                self.token_embedding.weight
                if config.tie_word_embeddings
                else None
            ),
        )

        self._initialize_parameters()

    def _initialize_parameters(self) -> None:
        """Apply the OMEGA-R0-A policy once per live Parameter object."""

        norm_parameter_ids = {id(self.final_norm.weight)}
        residual_parameter_ids: set[int] = set()

        for child in self.blocks:
            block = cast(TransformerBlock, child)
            norm_parameter_ids.update(
                {
                    id(block.attention_norm.weight),
                    id(block.ffn_norm.weight),
                }
            )
            residual_parameter_ids.update(
                {
                    id(block.attention.out_proj.weight),
                    id(block.swiglu.down_proj.weight),
                }
            )
        residual_std = self.config.initializer_std / math.sqrt(
            2 * self.config.n_layers
        )

        for parameter in self.parameters():
            parameter_id = id(parameter)

            if parameter_id in norm_parameter_ids:
                nn.init.ones_(parameter)
            elif parameter_id in residual_parameter_ids:
                nn.init.normal_(
                    parameter,
                    mean=0.0,
                    std=residual_std,
                )
            else:
                nn.init.normal_(
                    parameter,
                    mean=0.0,
                    std=self.config.initializer_std,
                )

    def forward(
        self,
        token_ids: Tensor,
        *,
        start_pos: int = 0,
    ) -> Tensor:
        """Return raw next-token logits for the supplied token IDs."""

        if not isinstance(start_pos, int) or isinstance(start_pos, bool):
            raise TypeError(
                "start_pos must be an integer, "
                f"got {start_pos!r}"
            )

        if start_pos < 0:
            raise ValueError(
                f"start_pos must be non-negative, got {start_pos}"
            )

        hidden = self.token_embedding(token_ids)

        sequence_length = hidden.shape[1]
        end_pos = start_pos + sequence_length
        if end_pos > self.config.max_seq_len:
            raise ValueError(
                "OmegaDecoderLM context exceeds max_seq_len: "
                f"start_pos={start_pos}, sequence_length={sequence_length}, "
                f"max_seq_len={self.config.max_seq_len}"
            )

        for block in self.blocks:
            hidden = block(
                hidden,
                start_pos=start_pos,
            )

        hidden = self.final_norm(hidden)

        logits = self.lm_head(hidden)

        return logits
