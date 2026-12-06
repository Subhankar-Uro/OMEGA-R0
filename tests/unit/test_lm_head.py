"""Tests for the OMEGA language-model output projection."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from omega.model.config import OmegaConfig
from omega.model.lm_head import LMHead


def small_config(
    *,
    max_seq_len: int = 8,
    tie_word_embeddings: bool = True,
) -> OmegaConfig:
    """Return a small valid configuration for controlled LM-head tests."""

    return OmegaConfig(
        vocab_size=6,
        max_seq_len=max_seq_len,
        d_model=8,
        n_layers=1,
        n_heads=2,
        n_kv_heads=1,
        ffn_hidden_size=16,
        tie_word_embeddings=tie_word_embeddings,
    )


def literal_weight(
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Return controlled vocabulary rows with exactly representable values."""

    return torch.tensor(
        [
            [1, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 0],
            [-1, 1, 0, 0, 0, 0, 0, 0],
            [1, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, -1],
        ],
        device=device,
        dtype=dtype,
    )


def assert_finite_nonzero_gradients(
    lm_head: LMHead,
    hidden_states: Tensor,
) -> None:
    """Assert finite, nonzero input and trainable-weight gradients."""

    assert hidden_states.grad is not None
    assert torch.isfinite(hidden_states.grad).all()
    assert hidden_states.grad.abs().sum() > 0

    assert lm_head.weight.grad is not None
    assert torch.isfinite(lm_head.weight.grad).all()
    assert lm_head.weight.grad.abs().sum() > 0


def test_exact_structure_dimensions_bias_and_weight_identity() -> None:
    config = OmegaConfig()
    lm_head = LMHead(config)

    internal_linears = [
        module
        for module in lm_head.modules()
        if isinstance(module, nn.Linear)
    ]

    assert lm_head.d_model == config.d_model
    assert lm_head.vocab_size == config.vocab_size
    assert internal_linears == [lm_head.projection]
    assert lm_head.projection.in_features == config.d_model
    assert lm_head.projection.out_features == config.vocab_size
    assert lm_head.projection.weight.shape == (
        config.vocab_size,
        config.d_model,
    )
    assert lm_head.projection.bias is None
    assert lm_head.weight is lm_head.projection.weight
    assert isinstance(lm_head.weight, nn.Parameter)

    assert [type(module) for module in lm_head.modules()] == [
        LMHead,
        nn.Linear,
    ]
    assert not any(
        isinstance(module, nn.Dropout)
        for module in lm_head.modules()
    )
    assert not any(
        isinstance(module, (nn.LayerNorm, nn.RMSNorm))
        for module in lm_head.modules()
    )
    assert not any(
        isinstance(module, (nn.Softmax, nn.LogSoftmax, nn.Sigmoid))
        for module in lm_head.modules()
    )
    assert list(lm_head.named_buffers()) == []

    named_parameters = dict(lm_head.named_parameters())
    assert set(named_parameters) == {"projection.weight"}
    assert named_parameters["projection.weight"] is lm_head.weight


def test_default_untied_parameter_count_uses_actual_parameters() -> None:
    config = OmegaConfig()
    lm_head = LMHead(config)

    actual_parameter_count = sum(
        parameter.numel()
        for parameter in lm_head.parameters()
    )

    assert actual_parameter_count == config.vocab_size * config.d_model
    assert actual_parameter_count == 4_194_304
    assert lm_head.projection.bias is None


@pytest.mark.parametrize("tie_word_embeddings", [True, False])
def test_standalone_head_ignores_model_level_tying_policy(
    tie_word_embeddings: bool,
) -> None:
    config = small_config(tie_word_embeddings=tie_word_embeddings)

    lm_head = LMHead(config)
    output = lm_head(torch.randn(1, 2, config.d_model))

    assert output.shape == (1, 2, config.vocab_size)
    assert set(dict(lm_head.named_parameters())) == {"projection.weight"}


def test_external_weight_preserves_identity_registration_and_mutations() -> None:
    config = small_config()
    external_weight = nn.Parameter(torch.randn(config.vocab_size, config.d_model))
    original_values = external_weight.detach().clone()

    lm_head = LMHead(config, weight=external_weight)

    assert lm_head.weight is external_weight
    assert lm_head.projection.weight is external_weight
    assert torch.equal(external_weight, original_values)

    named_parameters = dict(lm_head.named_parameters())
    assert set(named_parameters) == {"projection.weight"}
    assert named_parameters["projection.weight"] is external_weight

    with torch.no_grad():
        external_weight[0, 0] = 17.0
    assert lm_head.weight[0, 0].item() == 17.0

    with torch.no_grad():
        lm_head.weight[1, 1] = -23.0
    assert external_weight[1, 1].item() == -23.0


def test_rejects_tensor_that_is_not_parameter() -> None:
    config = small_config()
    weight = torch.randn(config.vocab_size, config.d_model)

    with pytest.raises(TypeError, match="must be an nn.Parameter"):
        LMHead(config, weight=weight)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "shape",
    [
        (5, 8),
        (6, 7),
    ],
)
def test_rejects_external_weight_with_wrong_shape(
    shape: tuple[int, int],
) -> None:
    config = small_config()
    weight = nn.Parameter(torch.randn(shape))

    with pytest.raises(ValueError, match="must have shape"):
        LMHead(config, weight=weight)


@pytest.mark.parametrize("dtype", [torch.int64, torch.bool])
def test_rejects_non_floating_external_parameter(
    dtype: torch.dtype,
) -> None:
    config = small_config()
    weight = nn.Parameter(
        torch.ones(config.vocab_size, config.d_model, dtype=dtype),
        requires_grad=False,
    )

    with pytest.raises(ValueError, match="floating-point dtype"):
        LMHead(config, weight=weight)


def test_accepts_frozen_floating_external_parameter() -> None:
    config = small_config()
    external_weight = nn.Parameter(
        torch.randn(config.vocab_size, config.d_model),
        requires_grad=False,
    )

    lm_head = LMHead(config, weight=external_weight)

    assert lm_head.weight is external_weight
    assert lm_head.weight.requires_grad is False


def test_matches_exact_cpu_fp32_functional_reference() -> None:
    torch.manual_seed(42)
    config = small_config()
    lm_head = LMHead(config)
    hidden_states = torch.randn(2, 5, config.d_model)

    actual = lm_head(hidden_states)
    expected = F.linear(hidden_states, lm_head.weight)

    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)


def test_literal_projection_returns_unmodified_raw_logits() -> None:
    config = small_config()
    lm_head = LMHead(config)
    with torch.no_grad():
        lm_head.weight.copy_(literal_weight())
    hidden_states = torch.tensor(
        [[[2, -3, 5, 0, 0, 0, 0, 4]]],
        dtype=torch.float32,
    )
    expected = torch.tensor(
        [[[2, -3, -5, -1, 0, -4]]],
        dtype=torch.float32,
    )

    actual = lm_head(hidden_states)

    assert torch.equal(actual, expected)
    assert actual.min() < 0
    assert actual.max() > 1
    assert actual.sum() != 1


def test_cpu_output_and_gradients_are_finite_and_nonzero() -> None:
    torch.manual_seed(42)
    config = small_config()
    lm_head = LMHead(config)
    hidden_states = torch.randn(
        2,
        5,
        config.d_model,
        requires_grad=True,
    )

    logits = lm_head(hidden_states)
    target = torch.randn_like(logits)
    (logits * target).sum().backward()

    assert torch.isfinite(logits).all()
    assert_finite_nonzero_gradients(lm_head, hidden_states)


def test_frozen_external_weight_allows_input_gradients_only() -> None:
    torch.manual_seed(42)
    config = small_config()
    external_weight = nn.Parameter(
        torch.randn(config.vocab_size, config.d_model),
        requires_grad=False,
    )
    lm_head = LMHead(config, weight=external_weight)
    hidden_states = torch.randn(
        2,
        5,
        config.d_model,
        requires_grad=True,
    )

    logits = lm_head(hidden_states)
    target = torch.randn_like(logits)
    (logits * target).sum().backward()

    assert hidden_states.grad is not None
    assert torch.isfinite(hidden_states.grad).all()
    assert hidden_states.grad.abs().sum() > 0
    assert external_weight.grad is None


@pytest.mark.parametrize(
    "shape",
    [
        (2, 5, 8),
        (1, 5, 8),
        (2, 1, 8),
        (1, 1, 8),
    ],
)
def test_batch_and_sequence_shapes(shape: tuple[int, int, int]) -> None:
    config = small_config()
    lm_head = LMHead(config)
    hidden_states = torch.randn(shape)

    logits = lm_head(hidden_states)

    assert logits.shape == (*shape[:2], config.vocab_size)
    assert logits.dtype == lm_head.weight.dtype
    assert logits.device == lm_head.weight.device


def test_zero_batch_uses_native_linear_behavior() -> None:
    config = small_config()
    lm_head = LMHead(config)
    hidden_states = torch.empty(0, 3, config.d_model)

    logits = lm_head(hidden_states)

    assert logits.shape == (0, 3, config.vocab_size)


def test_maximum_configured_sequence_length() -> None:
    config = small_config(max_seq_len=8)
    lm_head = LMHead(config)
    hidden_states = torch.randn(1, config.max_seq_len, config.d_model)

    logits = lm_head(hidden_states)

    assert logits.shape == (1, config.max_seq_len, config.vocab_size)


def test_sequence_longer_than_configured_maximum_is_supported() -> None:
    config = small_config(max_seq_len=4)
    lm_head = LMHead(config)
    hidden_states = torch.randn(
        1,
        config.max_seq_len + 3,
        config.d_model,
    )

    logits = lm_head(hidden_states)

    assert logits.shape == (
        1,
        config.max_seq_len + 3,
        config.vocab_size,
    )


@pytest.mark.parametrize(
    "shape",
    [
        (8,),
        (2, 8),
        (2, 3, 4, 8),
    ],
)
def test_incorrect_input_rank_rejected(shape: tuple[int, ...]) -> None:
    lm_head = LMHead(small_config())

    with pytest.raises(ValueError, match="rank-3"):
        lm_head(torch.randn(shape))


def test_incorrect_d_model_rejected() -> None:
    lm_head = LMHead(small_config())

    with pytest.raises(ValueError, match="Expected final dimension 8"):
        lm_head(torch.randn(2, 4, 7))


@pytest.mark.parametrize("dtype", [torch.int64, torch.bool])
def test_non_floating_input_rejected(dtype: torch.dtype) -> None:
    lm_head = LMHead(small_config())
    hidden_states = torch.ones(2, 4, 8, dtype=dtype)

    with pytest.raises(ValueError, match="floating-point"):
        lm_head(hidden_states)


def test_empty_sequence_rejected() -> None:
    lm_head = LMHead(small_config())

    with pytest.raises(ValueError, match="positive sequence length"):
        lm_head(torch.empty(2, 0, 8))


def test_fixed_projection_is_deterministic_in_train_and_eval() -> None:
    config = small_config()
    lm_head = LMHead(config)
    with torch.no_grad():
        lm_head.weight.copy_(literal_weight())
    hidden_states = torch.tensor(
        [[[2, -3, 5, 0, 0, 0, 0, 4]]],
        dtype=torch.float32,
    )

    lm_head.train()
    train_first = lm_head(hidden_states)
    train_second = lm_head(hidden_states)

    lm_head.eval()
    eval_first = lm_head(hidden_states)
    eval_second = lm_head(hidden_states)

    assert torch.equal(train_first, train_second)
    assert torch.equal(eval_first, eval_second)
    assert torch.equal(train_first, eval_first)


def cuda_bf16_supported() -> bool:
    """Return whether this host supports CUDA BF16 operations."""

    return torch.cuda.is_available() and torch.cuda.is_bf16_supported()


def run_cuda_reference_and_backward(
    dtype: torch.dtype,
    *,
    rtol: float,
    atol: float,
    fp32_reference: bool,
) -> None:
    """Compare CUDA logits to a functional reference and test gradients."""

    torch.manual_seed(42)
    device = torch.device("cuda")
    config = OmegaConfig()
    lm_head = LMHead(config).to(device=device, dtype=dtype)
    hidden_states = torch.randn(
        2,
        17,
        config.d_model,
        device=device,
        dtype=dtype,
        requires_grad=True,
    )

    logits = lm_head(hidden_states)
    with torch.no_grad():
        if fp32_reference:
            expected = F.linear(
                hidden_states.float(),
                lm_head.weight.float(),
            ).to(dtype)
        else:
            expected = F.linear(hidden_states, lm_head.weight)

    torch.testing.assert_close(logits, expected, rtol=rtol, atol=atol)
    assert logits.shape == (2, 17, config.vocab_size)
    assert logits.dtype == dtype
    assert logits.device == hidden_states.device
    assert torch.isfinite(logits).all()

    target = torch.randn_like(logits)
    (logits * target).sum().backward()

    assert_finite_nonzero_gradients(lm_head, hidden_states)


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA unavailable",
)
def test_cuda_fp32_matches_same_dtype_reference_and_backward() -> None:
    run_cuda_reference_and_backward(
        torch.float32,
        rtol=0.0,
        atol=0.0,
        fp32_reference=False,
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA unavailable",
)
def test_cuda_fp16_matches_fp32_reference_and_backward() -> None:
    run_cuda_reference_and_backward(
        torch.float16,
        rtol=1e-3,
        atol=1e-3,
        fp32_reference=True,
    )


@pytest.mark.skipif(
    not cuda_bf16_supported(),
    reason="CUDA BF16 unavailable",
)
def test_cuda_bf16_matches_fp32_reference_and_backward() -> None:
    run_cuda_reference_and_backward(
        torch.bfloat16,
        rtol=1e-2,
        atol=1e-2,
        fp32_reference=True,
    )
