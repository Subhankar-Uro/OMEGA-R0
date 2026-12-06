"""Tests for OMEGA training-batch and token-block geometry."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import FrozenInstanceError, fields

import pytest
import torch
from torch import Tensor

from omega.model.config import OmegaConfig
from omega.model.model import OmegaDecoderLM
from omega.training.batch import TrainingBatch, pack_full_training_blocks
from omega.training.objective import next_token_loss
from omega.training.optimizer import AdamWConfig, build_adamw
from omega.training.step import train_step


def small_config(*, max_seq_len: int = 4) -> OmegaConfig:
    """Return a small complete model configuration for compatibility tests."""

    return OmegaConfig(
        vocab_size=32,
        max_seq_len=max_seq_len,
        d_model=8,
        n_layers=1,
        n_heads=2,
        n_kv_heads=1,
        ffn_hidden_size=16,
        dropout=0.0,
        tie_word_embeddings=True,
    )


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_training_batch_preserves_supported_dtype_and_tensor_identity(
    dtype: torch.dtype,
) -> None:
    token_ids = torch.arange(15, dtype=dtype).reshape(3, 5)

    batch = TrainingBatch(token_ids)

    assert batch.token_ids is token_ids
    assert batch.token_ids.dtype == dtype
    assert batch.batch_size == 3
    assert batch.block_length == 5
    assert batch.prediction_length == 4
    assert batch.raw_token_count == 15
    assert batch.prediction_count == 12
    assert type(batch.batch_size) is int
    assert type(batch.block_length) is int
    assert type(batch.prediction_length) is int
    assert type(batch.raw_token_count) is int
    assert type(batch.prediction_count) is int


def test_minimum_block_length_is_valid() -> None:
    batch = TrainingBatch(torch.tensor([[4, 7]], dtype=torch.int64))

    assert batch.block_length == 2
    assert batch.prediction_length == 1
    assert batch.prediction_count == 1


def test_full_context_token_count_example() -> None:
    batch_size = 32
    max_seq_len = 512
    batch = TrainingBatch(
        torch.zeros(
            batch_size,
            max_seq_len + 1,
            dtype=torch.int32,
        )
    )

    assert batch.block_length == 513
    assert batch.prediction_length == max_seq_len
    assert batch.raw_token_count == 16_416
    assert batch.prediction_count == 16_384


@pytest.mark.parametrize(
    "token_ids",
    [
        None,
        [[1, 2]],
        object(),
    ],
)
def test_training_batch_rejects_non_tensor_input(token_ids: object) -> None:
    with pytest.raises(TypeError, match="must be a torch.Tensor"):
        TrainingBatch(token_ids)  # type: ignore[arg-type]


def test_training_batch_rejects_non_strided_layout() -> None:
    token_ids = torch.tensor([[0, 3]], dtype=torch.int64).to_sparse()

    with pytest.raises(ValueError, match="torch.strided layout"):
        TrainingBatch(token_ids)


@pytest.mark.parametrize(
    "token_ids",
    [
        torch.tensor(1, dtype=torch.int64),
        torch.tensor([1, 2], dtype=torch.int64),
        torch.ones(1, 2, 1, dtype=torch.int64),
    ],
)
def test_training_batch_rejects_incorrect_rank(token_ids: Tensor) -> None:
    with pytest.raises(ValueError, match="rank 2"):
        TrainingBatch(token_ids)


def test_training_batch_rejects_zero_batch_size() -> None:
    with pytest.raises(ValueError, match="positive batch_size"):
        TrainingBatch(torch.empty(0, 2, dtype=torch.int64))


@pytest.mark.parametrize("block_length", [0, 1])
def test_training_batch_rejects_short_block_length(
    block_length: int,
) -> None:
    with pytest.raises(ValueError, match="block_length >= 2"):
        TrainingBatch(torch.empty(2, block_length, dtype=torch.int64))


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float32,
        torch.float16,
        torch.bool,
        torch.int8,
        torch.int16,
        torch.uint8,
    ],
)
def test_training_batch_rejects_unsupported_dtype(
    dtype: torch.dtype,
) -> None:
    with pytest.raises(ValueError, match="torch.int32 or torch.int64"):
        TrainingBatch(torch.zeros(2, 3, dtype=dtype))


def test_training_batch_is_shallowly_immutable_without_copying() -> None:
    token_ids = torch.tensor([[1, 2, 3]], dtype=torch.int64)
    batch = TrainingBatch(token_ids)

    with pytest.raises(FrozenInstanceError):
        batch.token_ids = torch.tensor([[4, 5, 6]])  # type: ignore[misc]

    token_ids[0, 1] = 17
    assert batch.token_ids[0, 1].item() == 17

    batch.token_ids[0, 2] = 23
    assert token_ids[0, 2].item() == 23
    assert not hasattr(batch, "__dict__")
    assert [field.name for field in fields(TrainingBatch)] == ["token_ids"]


def test_training_batch_accepts_noncontiguous_dense_tensor_without_copy() -> None:
    source = torch.arange(24, dtype=torch.int64).reshape(3, 8)
    token_ids = source[:, ::2]

    assert not token_ids.is_contiguous()

    batch = TrainingBatch(token_ids)

    assert batch.token_ids is token_ids
    assert not batch.token_ids.is_contiguous()
    assert torch.equal(batch.token_ids, source[:, ::2])


def test_training_batch_does_not_scan_vocabulary_range() -> None:
    token_ids = torch.tensor([[-100, 1_000_000]], dtype=torch.int64)

    batch = TrainingBatch(token_ids)

    assert batch.token_ids is token_ids


@pytest.mark.parametrize(
    "token_stream",
    [
        None,
        [1, 2, 3],
        object(),
    ],
)
def test_packer_rejects_non_tensor_stream(token_stream: object) -> None:
    with pytest.raises(TypeError, match="must be a torch.Tensor"):
        pack_full_training_blocks(  # type: ignore[arg-type]
            token_stream,
            prediction_length=2,
        )


def test_packer_rejects_non_strided_layout() -> None:
    token_stream = torch.tensor([4, 0, 8, 0], dtype=torch.int64).to_sparse()

    with pytest.raises(ValueError, match="torch.strided layout"):
        pack_full_training_blocks(token_stream, prediction_length=2)


@pytest.mark.parametrize(
    "token_stream",
    [
        torch.tensor(1, dtype=torch.int64),
        torch.ones(2, 3, dtype=torch.int64),
        torch.ones(1, 2, 3, dtype=torch.int64),
    ],
)
def test_packer_rejects_incorrect_rank(token_stream: Tensor) -> None:
    with pytest.raises(ValueError, match="rank 1"):
        pack_full_training_blocks(token_stream, prediction_length=2)


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.bool, torch.int8, torch.int16, torch.uint8],
)
def test_packer_rejects_unsupported_dtype(dtype: torch.dtype) -> None:
    token_stream = torch.arange(6).to(dtype=dtype)

    with pytest.raises(ValueError, match="torch.int32 or torch.int64"):
        pack_full_training_blocks(token_stream, prediction_length=2)


@pytest.mark.parametrize(
    "prediction_length",
    [True, False, 1.5, "2", torch.tensor(2), None],
)
def test_packer_rejects_non_integer_prediction_length(
    prediction_length: object,
) -> None:
    token_stream = torch.arange(6, dtype=torch.int64)

    with pytest.raises(TypeError, match="integer excluding bool"):
        pack_full_training_blocks(
            token_stream,
            prediction_length=prediction_length,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("prediction_length", [0, -1, -10])
def test_packer_requires_positive_prediction_length(
    prediction_length: int,
) -> None:
    token_stream = torch.arange(6, dtype=torch.int64)

    with pytest.raises(ValueError, match="must be positive"):
        pack_full_training_blocks(
            token_stream,
            prediction_length=prediction_length,
        )


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_packer_exact_full_blocks_and_one_token_overlap(
    dtype: torch.dtype,
) -> None:
    token_stream = torch.arange(11, dtype=dtype)

    blocks = pack_full_training_blocks(
        token_stream,
        prediction_length=4,
    )

    expected = torch.tensor(
        [
            [0, 1, 2, 3, 4],
            [4, 5, 6, 7, 8],
        ],
        dtype=dtype,
    )
    assert torch.equal(blocks, expected)
    assert blocks.shape == (2, 5)
    assert blocks.is_contiguous()
    assert blocks.layout is torch.strided
    assert blocks.dtype == token_stream.dtype
    assert blocks.device == token_stream.device
    assert torch.equal(blocks[:-1, -1], blocks[1:, 0])
    assert set(blocks[0].tolist()) & set(blocks[1].tolist()) == {4}


def test_emitted_transition_multiset_is_exactly_the_represented_prefix() -> None:
    prediction_length = 4
    token_stream = torch.arange(14, dtype=torch.int64)
    blocks = pack_full_training_blocks(
        token_stream,
        prediction_length=prediction_length,
    )
    number_full_blocks = (token_stream.numel() - 1) // prediction_length
    represented_transition_count = number_full_blocks * prediction_length

    emitted_transitions = [
        (int(block[index].item()), int(block[index + 1].item()))
        for block in blocks
        for index in range(prediction_length)
    ]
    expected_transitions = [
        (index, index + 1)
        for index in range(represented_transition_count)
    ]

    assert len(emitted_transitions) == represented_transition_count
    assert len(set(emitted_transitions)) == represented_transition_count
    assert Counter(emitted_transitions) == Counter(expected_transitions)


@pytest.mark.parametrize(
    ("stream_length", "expected_blocks"),
    [
        (0, 0),
        (1, 0),
        (2, 0),
        (4, 0),
        (5, 1),
        (6, 1),
        (9, 2),
        (10, 2),
    ],
)
def test_full_block_count_edge_cases_for_prediction_length_four(
    stream_length: int,
    expected_blocks: int,
) -> None:
    prediction_length = 4
    token_stream = torch.arange(stream_length, dtype=torch.int64)

    blocks = pack_full_training_blocks(
        token_stream,
        prediction_length=prediction_length,
    )

    assert blocks.shape == (expected_blocks, prediction_length + 1)


@pytest.mark.parametrize(
    ("stream_length", "expected_blocks"),
    [(0, 0), (1, 0), (2, 1), (3, 2), (4, 3)],
)
def test_prediction_length_one_edge_cases(
    stream_length: int,
    expected_blocks: int,
) -> None:
    token_stream = torch.arange(stream_length, dtype=torch.int32)

    blocks = pack_full_training_blocks(
        token_stream,
        prediction_length=1,
    )

    assert blocks.shape == (expected_blocks, 2)
    if expected_blocks:
        assert torch.equal(blocks[:, 0], token_stream[:-1])
        assert torch.equal(blocks[:, 1], token_stream[1:])


@pytest.mark.parametrize("stream_length", [0, 1, 2, 3, 4])
def test_short_stream_returns_well_formed_empty_output(
    stream_length: int,
) -> None:
    token_stream = torch.arange(stream_length, dtype=torch.int32)

    blocks = pack_full_training_blocks(
        token_stream,
        prediction_length=4,
    )

    assert blocks.shape == (0, 5)
    assert blocks.dtype == token_stream.dtype
    assert blocks.device == token_stream.device
    assert blocks.layout is torch.strided
    assert blocks.is_contiguous()


def test_packer_drops_only_the_incomplete_final_remainder() -> None:
    prediction_length = 4
    token_stream = torch.arange(11, dtype=torch.int64)
    remainder_transitions = (
        token_stream.numel() - 1
    ) % prediction_length

    blocks = pack_full_training_blocks(
        token_stream,
        prediction_length=prediction_length,
    )

    assert remainder_transitions == 2
    assert blocks.shape == (2, 5)
    assert blocks[-1, -1].item() == 8
    assert 9 not in blocks
    assert 10 not in blocks


def test_packer_output_owns_storage_in_both_mutation_directions() -> None:
    source = torch.arange(13, dtype=torch.int64)
    packed = pack_full_training_blocks(source, prediction_length=4)
    expected_packed = packed.clone()

    source.fill_(-1)

    assert torch.equal(packed, expected_packed)

    second_source = torch.arange(13, dtype=torch.int64)
    expected_source = second_source.clone()
    second_packed = pack_full_training_blocks(
        second_source,
        prediction_length=4,
    )

    second_packed.fill_(99)

    assert torch.equal(second_source, expected_source)


def test_packer_accepts_noncontiguous_stream_and_returns_owned_contiguous() -> None:
    source = torch.arange(24, dtype=torch.int64)
    token_stream = source[::2]

    assert not token_stream.is_contiguous()

    blocks = pack_full_training_blocks(
        token_stream,
        prediction_length=3,
    )
    expected = torch.tensor(
        [
            [0, 2, 4, 6],
            [6, 8, 10, 12],
            [12, 14, 16, 18],
        ],
        dtype=torch.int64,
    )

    assert torch.equal(blocks, expected)
    assert blocks.is_contiguous()

    source.fill_(-1)
    assert torch.equal(blocks, expected)


def test_packer_is_deterministic_rng_preserving_and_non_mutating() -> None:
    torch.manual_seed(20260814)
    token_stream = torch.arange(17, dtype=torch.int64)
    source_before = token_stream.clone()
    rng_before = torch.random.get_rng_state().clone()

    first = pack_full_training_blocks(token_stream, prediction_length=5)
    second = pack_full_training_blocks(token_stream, prediction_length=5)

    assert torch.equal(first, second)
    assert torch.equal(token_stream, source_before)
    assert torch.equal(torch.random.get_rng_state(), rng_before)


def test_packer_does_not_scan_vocabulary_range() -> None:
    token_stream = torch.tensor([-5, 100, -7, 400], dtype=torch.int32)

    blocks = pack_full_training_blocks(
        token_stream,
        prediction_length=2,
    )

    assert torch.equal(
        blocks,
        torch.tensor([[-5, 100, -7]], dtype=torch.int32),
    )


def test_model_context_compatibility_is_a_consumer_responsibility() -> None:
    max_seq_len = 4
    model = OmegaDecoderLM(small_config(max_seq_len=max_seq_len))
    full_context_batch = TrainingBatch(
        torch.arange(max_seq_len + 1, dtype=torch.int64).unsqueeze(0)
    )
    structurally_valid_overflow = TrainingBatch(
        torch.arange(max_seq_len + 2, dtype=torch.int64).unsqueeze(0)
    )

    loss = next_token_loss(model, full_context_batch.token_ids)

    assert full_context_batch.block_length == max_seq_len + 1
    assert full_context_batch.prediction_length == max_seq_len
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert structurally_valid_overflow.block_length == max_seq_len + 2
    with pytest.raises(ValueError, match="context exceeds max_seq_len"):
        next_token_loss(model, structurally_valid_overflow.token_ids)


def test_full_packer_output_is_compatible_with_next_token_loss() -> None:
    max_seq_len = 4
    model = OmegaDecoderLM(small_config(max_seq_len=max_seq_len))
    blocks = pack_full_training_blocks(
        torch.arange(9, dtype=torch.int32),
        prediction_length=max_seq_len,
    )
    batch = TrainingBatch(blocks)

    loss = next_token_loss(model, batch.token_ids)

    assert batch.batch_size == 2
    assert batch.block_length == max_seq_len + 1
    assert batch.prediction_length == max_seq_len
    assert batch.prediction_count == 2 * max_seq_len
    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_training_batch_integrates_with_train_step_and_adamw() -> None:
    torch.manual_seed(73)
    model = OmegaDecoderLM(small_config())
    optimizer = build_adamw(model, AdamWConfig(lr=1e-3))
    batch = TrainingBatch(
        torch.tensor(
            [
                [1, 5, 2, 8, 3],
                [4, 7, 9, 6, 11],
            ],
            dtype=torch.int64,
        )
    )
    parameters_before = [
        parameter.detach().clone() for parameter in model.parameters()
    ]

    result = train_step(model, optimizer, batch.token_ids)

    assert math.isfinite(result.loss)
    assert math.isfinite(result.grad_norm)
    assert result.grad_norm > 0.0
    assert any(
        not torch.equal(parameter, before)
        for parameter, before in zip(
            model.parameters(),
            parameters_before,
            strict=True,
        )
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_packing_preserves_device_dtype_values_and_ownership() -> None:
    device = torch.device("cuda")
    token_stream = torch.arange(11, device=device, dtype=torch.int32)
    expected_source = token_stream.clone()
    expected_blocks = torch.tensor(
        [
            [0, 1, 2, 3, 4],
            [4, 5, 6, 7, 8],
        ],
        device=device,
        dtype=torch.int32,
    )

    blocks = pack_full_training_blocks(
        token_stream,
        prediction_length=4,
    )

    assert blocks.device == token_stream.device
    assert blocks.dtype == token_stream.dtype
    assert torch.equal(blocks, expected_blocks)
    assert blocks.is_contiguous()

    token_stream.fill_(-1)
    assert torch.equal(blocks, expected_blocks)

    blocks.fill_(99)
    assert torch.equal(token_stream, torch.full_like(expected_source, -1))
