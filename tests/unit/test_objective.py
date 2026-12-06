"""Tests for the OMEGA causal next-token objective."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import cast

import pytest
import torch
from torch import Tensor, nn

from omega.model.config import OmegaConfig
from omega.model.model import OmegaDecoderLM
from omega.training.objective import next_token_loss


def small_config(*, max_seq_len: int = 8) -> OmegaConfig:
    """Return a small valid complete-model configuration."""

    return OmegaConfig(
        vocab_size=11,
        max_seq_len=max_seq_len,
        d_model=8,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        ffn_hidden_size=16,
        dropout=0.0,
        tie_word_embeddings=True,
    )


class RecordingDecoder(nn.Module):
    """Return controlled logits while recording objective model inputs."""

    def __init__(self, logits: Tensor) -> None:
        super().__init__()
        self.output_logits = logits
        self.config = SimpleNamespace(vocab_size=logits.shape[-1])
        self.received_token_ids: Tensor | None = None
        self.received_start_pos: int | None = None
        self.call_count = 0

    def forward(
        self,
        token_ids: Tensor,
        *,
        start_pos: int = 0,
    ) -> Tensor:
        self.call_count += 1
        self.received_token_ids = token_ids.detach().clone()
        self.received_start_pos = start_pos
        assert token_ids.shape == self.output_logits.shape[:2]
        return self.output_logits


def controlled_model(logits: Tensor) -> OmegaDecoderLM:
    """Type a recording test double as the public decoder contract."""

    return cast(OmegaDecoderLM, RecordingDecoder(logits))


def independent_nll(logits: list[float], target: int) -> float:
    """Compute one stable negative log-likelihood with Python math."""

    maximum = max(logits)
    log_sum_exp = maximum + math.log(
        math.fsum(math.exp(value - maximum) for value in logits)
    )
    return log_sum_exp - logits[target]


def assert_all_parameter_gradients(model: OmegaDecoderLM) -> None:
    """Require finite, nonzero gradients for every unique parameter."""

    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name


def test_shift_regression_and_start_pos_forwarding() -> None:
    token_ids = torch.tensor(
        [
            [9, 2, 7, 4],
            [3, 8, 1, 6],
        ],
        dtype=torch.int64,
    )
    favored_targets = torch.tensor(
        [
            [2, 7, 4],
            [8, 1, 6],
        ],
        dtype=torch.int64,
    )
    logits = torch.full((2, 3, 10), -8.0)
    logits.scatter_(2, favored_targets.unsqueeze(-1), 8.0)
    logits.requires_grad_()
    model = controlled_model(logits)

    loss = next_token_loss(model, token_ids, start_pos=5)

    recording_model = cast(RecordingDecoder, model)
    assert recording_model.received_token_ids is not None
    assert torch.equal(
        recording_model.received_token_ids,
        torch.tensor(
            [
                [9, 2, 7],
                [3, 8, 1],
            ],
            dtype=torch.int64,
        ),
    )
    assert recording_model.received_start_pos == 5
    assert torch.isfinite(loss)
    assert 0.0 < loss.item() < 2e-6


def test_matches_independent_manual_nll_reference() -> None:
    literal_logits = [
        [[2.0, 0.0, -1.0], [-0.5, 1.0, 0.25]],
        [[0.1, -0.2, 1.5], [1.25, 0.5, -0.75]],
    ]
    logits = torch.tensor(
        literal_logits,
        dtype=torch.float32,
        requires_grad=True,
    )
    token_ids = torch.tensor(
        [
            [2, 1, 0],
            [1, 2, 1],
        ],
        dtype=torch.int64,
    )
    target_values = [[1, 0], [2, 1]]
    expected_terms = [
        independent_nll(row, target)
        for batch_rows, batch_targets in zip(
            literal_logits,
            target_values,
            strict=True,
        )
        for row, target in zip(
            batch_rows,
            batch_targets,
            strict=True,
        )
    ]
    expected = math.fsum(expected_terms) / len(expected_terms)

    loss = next_token_loss(controlled_model(logits), token_ids)

    torch.testing.assert_close(
        loss.detach(),
        torch.tensor(expected, dtype=torch.float32),
        rtol=1e-6,
        atol=1e-7,
    )


def test_uniform_logits_equal_log_vocabulary_size() -> None:
    vocab_size = 7
    logits = torch.full(
        (2, 3, vocab_size),
        3.25,
        requires_grad=True,
    )
    token_ids = torch.tensor(
        [
            [0, 1, 2, 3],
            [6, 5, 4, 3],
        ],
        dtype=torch.int64,
    )

    loss = next_token_loss(controlled_model(logits), token_ids)

    torch.testing.assert_close(
        loss.detach(),
        torch.tensor(math.log(vocab_size), dtype=torch.float32),
        rtol=1e-6,
        atol=1e-7,
    )


def test_perfect_prediction_approaches_zero() -> None:
    vocab_size = 4
    token_ids = torch.tensor(
        [
            [0, 2, 1],
            [3, 0, 2],
        ],
        dtype=torch.int64,
    )
    targets = token_ids[:, 1:]
    logits = torch.full((2, 2, vocab_size), -2.0)
    logits.scatter_(2, targets.unsqueeze(-1), 8.0)
    logits.requires_grad_()
    expected = math.log1p((vocab_size - 1) * math.exp(-10.0))

    loss = next_token_loss(controlled_model(logits), token_ids)

    assert torch.isfinite(loss)
    assert 0.0 < loss.item() < 1e-3
    torch.testing.assert_close(
        loss.detach(),
        torch.tensor(expected, dtype=torch.float32),
        rtol=5e-4,
        atol=1e-7,
    )


def test_minimum_sequence_length_two_succeeds() -> None:
    token_ids = torch.tensor([[1, 3]], dtype=torch.int64)
    logits = torch.tensor(
        [[[-2.0, -2.0, -2.0, 8.0]]],
        requires_grad=True,
    )
    model = controlled_model(logits)

    loss = next_token_loss(model, token_ids)

    recording_model = cast(RecordingDecoder, model)
    assert recording_model.received_token_ids is not None
    assert torch.equal(
        recording_model.received_token_ids,
        torch.tensor([[1]], dtype=torch.int64),
    )
    assert loss.ndim == 0
    assert torch.isfinite(loss)


@pytest.mark.parametrize(
    "token_ids",
    [
        torch.tensor(1, dtype=torch.int64),
        torch.tensor([1, 2], dtype=torch.int64),
        torch.ones(1, 2, 1, dtype=torch.int64),
    ],
)
def test_incorrect_rank_rejected(token_ids: Tensor) -> None:
    model = OmegaDecoderLM(small_config())

    with pytest.raises(ValueError, match="rank-2"):
        next_token_loss(model, token_ids)


def test_zero_batch_rejected() -> None:
    model = OmegaDecoderLM(small_config())
    token_ids = torch.empty(0, 2, dtype=torch.int64)

    with pytest.raises(ValueError, match="positive batch size"):
        next_token_loss(model, token_ids)


@pytest.mark.parametrize("sequence_length", [0, 1])
def test_too_short_sequence_rejected(sequence_length: int) -> None:
    model = OmegaDecoderLM(small_config())
    token_ids = torch.empty(2, sequence_length, dtype=torch.int64)

    with pytest.raises(ValueError, match="at least 2"):
        next_token_loss(model, token_ids)


def test_unsupported_token_dtype_is_delegated_to_embedding() -> None:
    model = OmegaDecoderLM(small_config())
    token_ids = torch.tensor([[1.0, 2.0]], dtype=torch.float32)

    with pytest.raises(ValueError, match="torch.int32 or torch.int64"):
        next_token_loss(model, token_ids)


@pytest.mark.parametrize("invalid_token", [-1, 11])
def test_nonterminal_range_error_is_delegated_to_embedding(
    invalid_token: int,
) -> None:
    model = OmegaDecoderLM(small_config())
    token_ids = torch.tensor([[invalid_token, 2]], dtype=torch.int64)

    with pytest.raises(IndexError):
        next_token_loss(model, token_ids)


@pytest.mark.parametrize("terminal_target", [-1, -100, 11, 14])
def test_invalid_terminal_target_rejected(
    terminal_target: int,
) -> None:
    model = OmegaDecoderLM(small_config())
    token_ids = torch.tensor([[1, terminal_target]], dtype=torch.int64)

    with pytest.raises(ValueError, match="terminal target IDs"):
        next_token_loss(model, token_ids)


def test_invalid_terminal_target_rejected_before_model_forward() -> None:
    logits = torch.zeros((1, 1, 3), requires_grad=True)
    model = controlled_model(logits)
    token_ids = torch.tensor([[1, -100]], dtype=torch.int64)

    with pytest.raises(ValueError, match="terminal target IDs"):
        next_token_loss(model, token_ids)

    recording_model = cast(RecordingDecoder, model)
    assert recording_model.call_count == 0
    assert recording_model.received_token_ids is None
    assert recording_model.received_start_pos is None


@pytest.mark.parametrize(
    "start_pos,error_type",
    [
        (-1, ValueError),
        (True, TypeError),
        (1.5, TypeError),
    ],
)
def test_invalid_start_pos_is_delegated_to_model(
    start_pos: object,
    error_type: type[Exception],
) -> None:
    model = OmegaDecoderLM(small_config())
    token_ids = torch.tensor([[1, 2]], dtype=torch.int64)

    with pytest.raises(error_type, match="start_pos"):
        next_token_loss(
            model,
            token_ids,
            start_pos=start_pos,  # type: ignore[arg-type]
        )


def test_context_boundary_uses_shifted_sequence_length() -> None:
    config = small_config(max_seq_len=4)
    model = OmegaDecoderLM(config)
    boundary_token_ids = torch.arange(
        config.max_seq_len + 1,
        dtype=torch.int64,
    ).unsqueeze(0)

    boundary_loss = next_token_loss(model, boundary_token_ids)

    assert boundary_loss.ndim == 0
    assert torch.isfinite(boundary_loss)

    overflowing_token_ids = torch.arange(
        config.max_seq_len + 2,
        dtype=torch.int64,
    ).unsqueeze(0)
    with pytest.raises(ValueError, match="context exceeds max_seq_len"):
        next_token_loss(model, overflowing_token_ids)


def test_int32_input_reaches_model_unchanged_and_loss_succeeds() -> None:
    model = OmegaDecoderLM(small_config())
    token_ids = torch.tensor(
        [[1, 2, 3, 4]],
        dtype=torch.int32,
    )
    received_dtypes: list[torch.dtype] = []

    def record_embedding_input(
        _module: nn.Module,
        args: tuple[Tensor, ...],
    ) -> None:
        received_dtypes.append(args[0].dtype)

    handle = model.token_embedding.register_forward_pre_hook(
        record_embedding_input
    )
    try:
        loss = next_token_loss(model, token_ids)
    finally:
        handle.remove()

    assert received_dtypes == [torch.int32]
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert loss.dtype == torch.float32


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_reduced_precision_logits_use_fp32_loss_and_preserve_grad_dtype(
    dtype: torch.dtype,
) -> None:
    logits = torch.tensor(
        [[[0.5, -1.0, 2.0], [1.5, 0.25, -0.75]]],
        dtype=dtype,
        requires_grad=True,
    )
    token_ids = torch.tensor([[0, 2, 0]], dtype=torch.int64)

    loss = next_token_loss(controlled_model(logits), token_ids)
    loss.backward()

    assert loss.dtype == torch.float32
    assert logits.grad is not None
    assert logits.grad.dtype == dtype
    assert torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum() > 0


def test_complete_model_cpu_loss_and_backward() -> None:
    torch.manual_seed(101)
    model = OmegaDecoderLM(small_config())
    token_ids = torch.tensor(
        [
            [1, 2, 1, 5],
            [3, 4, 7, 2],
        ],
        dtype=torch.int64,
    )
    shared_weight = model.token_embedding.weight

    assert model.lm_head.weight is shared_weight

    loss = next_token_loss(model, token_ids, start_pos=5)

    assert loss.ndim == 0
    assert loss.requires_grad is True
    assert torch.isfinite(loss)
    assert loss > 0

    loss.backward()

    assert_all_parameter_gradients(model)
    assert model.lm_head.weight is shared_weight
    assert shared_weight.grad is not None
    assert torch.isfinite(shared_weight.grad).all()
    assert shared_weight.grad.abs().sum() > 0


def test_fixed_model_and_tokens_are_deterministic_without_mode_change() -> None:
    torch.manual_seed(42)
    model = OmegaDecoderLM(small_config())
    model.train()
    token_ids = torch.tensor(
        [
            [1, 4, 2, 8],
            [3, 0, 7, 5],
        ],
        dtype=torch.int64,
    )

    first = next_token_loss(model, token_ids, start_pos=2)
    second = next_token_loss(model, token_ids, start_pos=2)

    assert torch.equal(first, second)
    assert model.training is True


def cuda_bf16_supported() -> bool:
    """Return whether this host supports CUDA BF16 operations."""

    return torch.cuda.is_available() and torch.cuda.is_bf16_supported()


def run_cuda_objective(dtype: torch.dtype) -> None:
    """Check CUDA loss precision, full gradients, and tied identity."""

    torch.manual_seed(101)
    device = torch.device("cuda")
    model = OmegaDecoderLM(small_config()).to(
        device=device,
        dtype=dtype,
    )
    token_ids = torch.tensor(
        [
            [1, 2, 1, 5],
            [3, 4, 7, 2],
        ],
        device=device,
        dtype=torch.int64,
    )
    shared_weight = model.token_embedding.weight

    assert model.lm_head.weight is shared_weight

    loss = next_token_loss(model, token_ids, start_pos=5)

    assert loss.ndim == 0
    assert loss.requires_grad is True
    assert torch.isfinite(loss)
    assert loss > 0
    assert loss.device == token_ids.device
    assert loss.dtype == torch.float32

    loss.backward()

    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name
        assert parameter.grad.dtype == parameter.dtype, name

    assert model.lm_head.weight is shared_weight
    assert shared_weight.grad is not None
    assert torch.isfinite(shared_weight.grad).all()
    assert shared_weight.grad.abs().sum() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_fp32_loss_and_backward() -> None:
    run_cuda_objective(torch.float32)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_fp16_loss_and_backward() -> None:
    run_cuda_objective(torch.float16)


@pytest.mark.skipif(not cuda_bf16_supported(), reason="CUDA BF16 unavailable")
def test_cuda_bf16_loss_and_backward() -> None:
    run_cuda_objective(torch.bfloat16)
