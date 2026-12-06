"""Canonical training-batch and token-block geometry for OMEGA-R0-A."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

_TOKEN_DTYPES = (torch.int32, torch.int64)


def _validate_token_tensor(
    token_ids: object,
    *,
    name: str,
    expected_rank: int,
) -> Tensor:
    """Return a structurally valid dense integer token tensor."""

    if not isinstance(token_ids, Tensor):
        raise TypeError(
            f"{name} must be a torch.Tensor, "
            f"got {type(token_ids).__name__}"
        )

    if token_ids.layout is not torch.strided:
        raise ValueError(
            f"{name} must use torch.strided layout, "
            f"got {token_ids.layout}"
        )

    if token_ids.ndim != expected_rank:
        raise ValueError(
            f"{name} must be rank {expected_rank}, "
            f"got shape {tuple(token_ids.shape)}"
        )

    if token_ids.dtype not in _TOKEN_DTYPES:
        raise ValueError(
            f"{name} must have dtype torch.int32 or torch.int64, "
            f"got {token_ids.dtype}"
        )

    return token_ids


@dataclass(frozen=True, slots=True, eq=False)
class TrainingBatch:
    """Describe one structurally valid causal token batch.

    ``token_ids`` has shape ``[batch_size, block_length]``. A block of length
    ``L`` creates ``prediction_length = L - 1`` next-token predictions, so the
    number of supervised targets is ``prediction_count = B * (L - 1)``.

    The wrapper is shallowly immutable: its ``token_ids`` reference cannot be
    replaced, but the Tensor is neither copied nor made immutable. Its storage
    therefore remains mutable through any existing alias.

    This class validates token geometry only. Vocabulary range, model context,
    model device, start position, padding, masks, and tokenizer metadata belong
    to other boundaries.
    """

    token_ids: Tensor

    def __post_init__(self) -> None:
        """Validate universal structural invariants without copying tokens."""

        token_ids = _validate_token_tensor(
            self.token_ids,
            name="TrainingBatch token_ids",
            expected_rank=2,
        )
        batch_size, block_length = token_ids.shape

        if batch_size <= 0:
            raise ValueError(
                "TrainingBatch requires a positive batch_size, "
                f"got {batch_size}"
            )

        if block_length < 2:
            raise ValueError(
                "TrainingBatch requires block_length >= 2, "
                f"got {block_length}"
            )

    @property
    def batch_size(self) -> int:
        """Return the number of training blocks, ``B``."""

        return self.token_ids.shape[0]

    @property
    def block_length(self) -> int:
        """Return the raw token count per block, ``L``."""

        return self.token_ids.shape[1]

    @property
    def prediction_length(self) -> int:
        """Return the supervised next-token predictions per block, ``L - 1``."""

        return self.block_length - 1

    @property
    def raw_token_count(self) -> int:
        """Return the number of raw Tensor elements, ``B * L``."""

        return self.batch_size * self.block_length

    @property
    def prediction_count(self) -> int:
        """Return the number of supervised targets, ``B * (L - 1)``."""

        return self.batch_size * self.prediction_length


def pack_full_training_blocks(
    token_stream: Tensor,
    *,
    prediction_length: int,
) -> Tensor:
    """Pack one token stream into owned full blocks with one-token overlap.

    For stream length ``N`` and prediction length ``M``, every returned row has
    ``M + 1`` raw tokens and consecutive rows start ``M`` tokens apart. Thus
    each row creates exactly ``M`` next-token targets, while adjacent rows
    overlap by exactly one token.

    Only full blocks are returned. A well-formed short stream returns an empty
    contiguous Tensor with shape ``[0, M + 1]``. Vocabulary ranges are not
    inspected, and the result preserves the input dtype and device without
    aliasing its storage.
    """

    token_stream = _validate_token_tensor(
        token_stream,
        name="token_stream",
        expected_rank=1,
    )

    if not isinstance(prediction_length, int) or isinstance(
        prediction_length,
        bool,
    ):
        raise TypeError(
            "prediction_length must be an integer excluding bool, "
            f"got {prediction_length!r}"
        )

    if prediction_length <= 0:
        raise ValueError(
            "prediction_length must be positive, "
            f"got {prediction_length}"
        )

    block_length = prediction_length + 1
    stream_length = token_stream.numel()
    if stream_length < block_length:
        return token_stream.new_empty((0, block_length))

    return token_stream.unfold(
        0,
        block_length,
        prediction_length,
    ).clone(memory_format=torch.contiguous_format)
