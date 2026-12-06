"""Tests for OMEGA token embeddings."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from omega.model.config import OmegaConfig
from omega.model.embedding import TokenEmbedding


def small_config(*, max_seq_len: int = 8) -> OmegaConfig:
    """Return a small valid configuration for controlled embedding tests."""

    return OmegaConfig(
        vocab_size=6,
        max_seq_len=max_seq_len,
        d_model=8,
        n_layers=1,
        n_heads=2,
        n_kv_heads=1,
        ffn_hidden_size=16,
    )


def literal_weight(
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return distinct, exactly representable rows for lookup tests."""

    return torch.tensor(
        [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [10, 11, 12, 13, 14, 15, 16, 17],
            [20, 21, 22, 23, 24, 25, 26, 27],
            [30, 31, 32, 33, 34, 35, 36, 37],
            [40, 41, 42, 43, 44, 45, 46, 47],
            [50, 51, 52, 53, 54, 55, 56, 57],
        ],
        device=device,
        dtype=dtype,
    )


def test_exact_structure_dimensions_and_weight_identity() -> None:
    config = OmegaConfig()
    token_embedding = TokenEmbedding(config)

    internal_embeddings = [
        module
        for module in token_embedding.modules()
        if isinstance(module, nn.Embedding)
    ]

    assert token_embedding.vocab_size == config.vocab_size
    assert token_embedding.d_model == config.d_model
    assert internal_embeddings == [token_embedding.embedding]
    assert token_embedding.embedding.num_embeddings == config.vocab_size
    assert token_embedding.embedding.embedding_dim == config.d_model
    assert token_embedding.weight.shape == (
        config.vocab_size,
        config.d_model,
    )
    assert token_embedding.weight is token_embedding.embedding.weight
    assert isinstance(token_embedding.weight, nn.Parameter)

    assert token_embedding.embedding.padding_idx is None
    assert token_embedding.embedding.max_norm is None
    assert token_embedding.embedding.scale_grad_by_freq is False
    assert token_embedding.embedding.sparse is False

    assert not any(
        isinstance(module, nn.Dropout)
        for module in token_embedding.modules()
    )
    assert all(
        "position" not in name
        for name, _ in token_embedding.named_modules()
    )
    assert list(token_embedding.named_buffers()) == []

    named_parameters = dict(token_embedding.named_parameters())
    assert set(named_parameters) == {"embedding.weight"}
    assert named_parameters["embedding.weight"] is token_embedding.weight


def test_default_parameter_count_uses_actual_parameters() -> None:
    config = OmegaConfig()
    token_embedding = TokenEmbedding(config)

    actual_parameter_count = sum(
        parameter.numel()
        for parameter in token_embedding.parameters()
    )

    assert actual_parameter_count == config.vocab_size * config.d_model
    assert actual_parameter_count == 4_194_304


@pytest.mark.parametrize(
    "shape",
    [
        (2, 7),
        (1, 7),
        (2, 1),
        (1, 1),
    ],
)
def test_batch_and_sequence_shapes(shape: tuple[int, int]) -> None:
    config = small_config()
    token_embedding = TokenEmbedding(config)
    token_ids = torch.zeros(shape, dtype=torch.int64)

    output = token_embedding(token_ids)

    assert output.shape == (*shape, config.d_model)
    assert output.dtype == token_embedding.weight.dtype
    assert output.device == token_embedding.weight.device


def test_maximum_configured_sequence_length() -> None:
    config = small_config(max_seq_len=8)
    token_embedding = TokenEmbedding(config)
    token_ids = torch.zeros(
        1,
        config.max_seq_len,
        dtype=torch.int64,
    )

    output = token_embedding(token_ids)

    assert output.shape == (1, config.max_seq_len, config.d_model)


def test_sequence_longer_than_configured_maximum_is_supported() -> None:
    config = small_config(max_seq_len=4)
    token_embedding = TokenEmbedding(config)
    token_ids = torch.zeros(
        1,
        config.max_seq_len + 3,
        dtype=torch.int64,
    )

    output = token_embedding(token_ids)

    assert output.shape == (
        1,
        config.max_seq_len + 3,
        config.d_model,
    )


def test_zero_batch_uses_native_embedding_behavior() -> None:
    config = small_config()
    token_embedding = TokenEmbedding(config)
    token_ids = torch.empty(0, 3, dtype=torch.int64)

    output = token_embedding(token_ids)

    assert output.shape == (0, 3, config.d_model)


def test_matches_literal_controlled_lookup_without_scaling() -> None:
    token_embedding = TokenEmbedding(small_config())
    with torch.no_grad():
        token_embedding.embedding.weight.copy_(literal_weight())

    token_ids = torch.tensor(
        [
            [5, 0, 2, 5],
            [3, 1, 0, 4],
        ],
        dtype=torch.int64,
    )
    expected = torch.tensor(
        [
            [
                [50, 51, 52, 53, 54, 55, 56, 57],
                [0, 1, 2, 3, 4, 5, 6, 7],
                [20, 21, 22, 23, 24, 25, 26, 27],
                [50, 51, 52, 53, 54, 55, 56, 57],
            ],
            [
                [30, 31, 32, 33, 34, 35, 36, 37],
                [10, 11, 12, 13, 14, 15, 16, 17],
                [0, 1, 2, 3, 4, 5, 6, 7],
                [40, 41, 42, 43, 44, 45, 46, 47],
            ],
        ],
        dtype=torch.float32,
    )

    actual = token_embedding(token_ids)

    assert torch.equal(actual, expected)


def test_same_token_at_different_positions_is_bitwise_identical() -> None:
    token_embedding = TokenEmbedding(small_config())
    with torch.no_grad():
        token_embedding.embedding.weight.copy_(literal_weight())
    token_ids = torch.tensor(
        [[4, 1, 2, 3, 0, 4]],
        dtype=torch.int64,
    )

    output = token_embedding(token_ids)

    assert torch.equal(output[0, 0], output[0, 5])


@pytest.mark.parametrize("dtype", [torch.int64, torch.int32])
def test_cpu_accepts_supported_index_dtypes(dtype: torch.dtype) -> None:
    token_embedding = TokenEmbedding(small_config())
    token_ids = torch.tensor([[0, 5, 2]], dtype=dtype)

    output = token_embedding(token_ids)

    assert output.shape == (1, 3, token_embedding.d_model)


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
def test_rejects_unsupported_index_dtypes(dtype: torch.dtype) -> None:
    token_embedding = TokenEmbedding(small_config())
    token_ids = torch.zeros((1, 3), dtype=dtype)

    with pytest.raises(ValueError):
        token_embedding(token_ids)


@pytest.mark.parametrize(
    "token_ids",
    [
        torch.tensor(0, dtype=torch.int64),
        torch.tensor([0, 1], dtype=torch.int64),
        torch.tensor([[[0, 1]]], dtype=torch.int64),
    ],
)
def test_incorrect_input_rank_rejected(token_ids: torch.Tensor) -> None:
    token_embedding = TokenEmbedding(small_config())

    with pytest.raises(ValueError, match="rank-2"):
        token_embedding(token_ids)


def test_empty_sequence_rejected() -> None:
    token_embedding = TokenEmbedding(small_config())
    token_ids = torch.empty(2, 0, dtype=torch.int64)

    with pytest.raises(ValueError, match="positive sequence length"):
        token_embedding(token_ids)


@pytest.mark.parametrize("token_id", [0, 5])
def test_vocabulary_boundary_ids_are_supported(token_id: int) -> None:
    token_embedding = TokenEmbedding(small_config())
    token_ids = torch.tensor([[token_id]], dtype=torch.int64)

    output = token_embedding(token_ids)

    assert output.shape == (1, 1, token_embedding.d_model)


@pytest.mark.parametrize("token_id", [-1, 6])
def test_native_embedding_rejects_out_of_range_ids(token_id: int) -> None:
    token_embedding = TokenEmbedding(small_config())
    token_ids = torch.tensor([[token_id]], dtype=torch.int64)

    with pytest.raises(IndexError):
        token_embedding(token_ids)


def test_token_zero_is_an_ordinary_trainable_row() -> None:
    token_embedding = TokenEmbedding(small_config())
    token_ids = torch.tensor([[0]], dtype=torch.int64)

    token_embedding(token_ids).sum().backward()

    gradient = token_embedding.weight.grad
    assert gradient is not None
    assert torch.equal(gradient[0], torch.ones(token_embedding.d_model))


def test_dense_gradients_and_repeated_id_accumulation() -> None:
    config = small_config()
    token_embedding = TokenEmbedding(config)
    token_ids = torch.tensor([[1, 1, 3]], dtype=torch.int64)

    output = token_embedding(token_ids)
    assert output.requires_grad is True

    output.sum().backward()

    gradient = token_embedding.weight.grad
    assert gradient is not None
    assert gradient.layout == torch.strided
    assert torch.isfinite(gradient).all()

    expected = torch.zeros(
        config.vocab_size,
        config.d_model,
    )
    expected[1] = 2.0
    expected[3] = 1.0

    assert torch.equal(gradient, expected)
    assert torch.count_nonzero(gradient[1]) == config.d_model
    assert torch.count_nonzero(gradient[3]) == config.d_model
    assert torch.count_nonzero(gradient[[0, 2, 4, 5]]) == 0


def test_fixed_lookup_is_deterministic_in_train_and_eval() -> None:
    token_embedding = TokenEmbedding(small_config())
    with torch.no_grad():
        token_embedding.embedding.weight.copy_(literal_weight())
    token_ids = torch.tensor([[5, 0, 2, 5]], dtype=torch.int64)

    token_embedding.train()
    train_first = token_embedding(token_ids)
    train_second = token_embedding(token_ids)

    token_embedding.eval()
    eval_first = token_embedding(token_ids)
    eval_second = token_embedding(token_ids)

    assert torch.equal(train_first, train_second)
    assert torch.equal(eval_first, eval_second)
    assert torch.equal(train_first, eval_first)


def cuda_bf16_supported() -> bool:
    """Return whether this host supports CUDA BF16 operations."""

    return torch.cuda.is_available() and torch.cuda.is_bf16_supported()


def run_cuda_lookup_and_backward(
    weight_dtype: torch.dtype,
    index_dtype: torch.dtype,
) -> None:
    """Check exact CUDA lookup semantics and finite dense gradients."""

    device = torch.device("cuda")
    config = small_config()
    token_embedding = TokenEmbedding(config).to(
        device=device,
        dtype=weight_dtype,
    )
    with torch.no_grad():
        token_embedding.embedding.weight.copy_(
            literal_weight(device=device, dtype=weight_dtype)
        )
    token_ids = torch.tensor(
        [[0, 5, 2]],
        device=device,
        dtype=index_dtype,
    )
    expected = torch.tensor(
        [
            [
                [0, 1, 2, 3, 4, 5, 6, 7],
                [50, 51, 52, 53, 54, 55, 56, 57],
                [20, 21, 22, 23, 24, 25, 26, 27],
            ]
        ],
        device=device,
        dtype=weight_dtype,
    )

    actual = token_embedding(token_ids)

    assert actual.device == token_embedding.weight.device
    assert actual.dtype == weight_dtype
    assert torch.equal(actual, expected)

    actual.sum().backward()

    gradient = token_embedding.weight.grad
    assert gradient is not None
    assert gradient.device == token_embedding.weight.device
    assert gradient.dtype == weight_dtype
    assert gradient.layout == torch.strided
    assert torch.isfinite(gradient).all()
    assert torch.count_nonzero(gradient[[0, 2, 5]]) > 0
    assert torch.count_nonzero(gradient[[1, 3, 4]]) == 0


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA unavailable",
)
@pytest.mark.parametrize("index_dtype", [torch.int64, torch.int32])
def test_cuda_fp32_lookup_and_backward(
    index_dtype: torch.dtype,
) -> None:
    run_cuda_lookup_and_backward(torch.float32, index_dtype)


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA unavailable",
)
def test_cuda_fp16_lookup_and_backward() -> None:
    run_cuda_lookup_and_backward(torch.float16, torch.int64)


@pytest.mark.skipif(
    not cuda_bf16_supported(),
    reason="CUDA BF16 unavailable",
)
def test_cuda_bf16_lookup_and_backward() -> None:
    run_cuda_lookup_and_backward(torch.bfloat16, torch.int64)
