"""Training objectives for OMEGA language models."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from omega.model.model import OmegaDecoderLM


def next_token_loss(
    model: OmegaDecoderLM,
    token_ids: Tensor,
    *,
    start_pos: int = 0,
) -> Tensor:
    """Return mean causal next-token cross-entropy for a full sequence.

    ``token_ids`` has shape ``[batch, sequence]``. The model receives all
    tokens except the final token, while the targets contain all tokens except
    the first token. Thus each position predicts the token immediately after
    it, and the model returns logits with shape
    ``[batch, sequence - 1, vocab_size]``.
    """

    if token_ids.ndim != 2:
        raise ValueError(
            "next_token_loss expects a rank-2 token_ids tensor "
            "[batch, sequence], "
            f"got shape {tuple(token_ids.shape)}"
        )

    batch_size, sequence_length = token_ids.shape

    if batch_size <= 0:
        raise ValueError(
            "next_token_loss requires a positive batch size, "
            f"got {batch_size}"
        )

    if sequence_length < 2:
        raise ValueError(
            "next_token_loss requires a sequence length of at least 2, "
            f"got {sequence_length}"
        )

    model_inputs = token_ids[:, :-1]
    terminal_targets = token_ids[:, -1]
    invalid_terminal_targets = (
        (terminal_targets < 0)
        | (terminal_targets >= model.config.vocab_size)
    )
    if torch.any(invalid_terminal_targets).item():
        raise ValueError(
            "next_token_loss requires terminal target IDs to satisfy "
            "0 <= id < vocab_size, "
            f"got vocab_size={model.config.vocab_size}"
        )

    targets = token_ids[:, 1:].to(dtype=torch.int64)

    logits = model(
        model_inputs,
        start_pos=start_pos,
    )

    loss_logits = (
        logits.float()
        if logits.dtype in (torch.float16, torch.bfloat16)
        else logits
    )

    return F.cross_entropy(
        loss_logits.reshape(
            -1,
            loss_logits.shape[-1],
        ),
        targets.reshape(-1),
        reduction="mean",
    )
