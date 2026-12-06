"""Tests for OMEGA grouped-query causal self-attention."""

from __future__ import annotations

from typing import Any

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn

import omega.model.attention as attention_module
from omega.model.attention import GroupedQueryCausalSelfAttention
from omega.model.config import OmegaConfig


def reference_rope(
    x: Tensor,
    *,
    theta: float,
    start_pos: int,
) -> Tensor:
    """Apply the adjacent-pair RoPE convention independently in FP32."""

    head_dim = x.shape[-1]
    dimension_indices = torch.arange(
        0,
        head_dim,
        2,
        device=x.device,
        dtype=torch.float32,
    )
    inverse_frequencies = theta ** (-dimension_indices / head_dim)
    positions = torch.arange(
        start_pos,
        start_pos + x.shape[-2],
        device=x.device,
        dtype=torch.float32,
    )
    frequencies = torch.outer(positions, inverse_frequencies)
    cos = frequencies.cos().unsqueeze(0).unsqueeze(0)
    sin = frequencies.sin().unsqueeze(0).unsqueeze(0)

    x_float = x.float()
    even = x_float[..., 0::2]
    odd = x_float[..., 1::2]
    rotated = torch.stack(
        (
            even * cos - odd * sin,
            even * sin + odd * cos,
        ),
        dim=-1,
    ).flatten(-2)

    return rotated.to(x.dtype)


def reference_attention(
    attention: GroupedQueryCausalSelfAttention,
    x: Tensor,
    *,
    start_pos: int = 0,
) -> Tensor:
    """Compute GQA explicitly without production attention or SDPA."""

    batch_size, sequence_length, _ = x.shape

    query = F.linear(x, attention.q_proj.weight).view(
        batch_size,
        sequence_length,
        attention.n_heads,
        attention.head_dim,
    )
    key = F.linear(x, attention.k_proj.weight).view(
        batch_size,
        sequence_length,
        attention.n_kv_heads,
        attention.head_dim,
    )
    value = F.linear(x, attention.v_proj.weight).view(
        batch_size,
        sequence_length,
        attention.n_kv_heads,
        attention.head_dim,
    )

    query = query.transpose(1, 2)
    key = key.transpose(1, 2)
    value = value.transpose(1, 2)

    query = reference_rope(
        query,
        theta=attention.rotary_embedding.theta,
        start_pos=start_pos,
    )
    key = reference_rope(
        key,
        theta=attention.rotary_embedding.theta,
        start_pos=start_pos,
    )

    query_groups = attention.n_heads // attention.n_kv_heads
    expanded_key = key.repeat_interleave(query_groups, dim=1)
    expanded_value = value.repeat_interleave(query_groups, dim=1)

    scores = torch.matmul(
        query.float(),
        expanded_key.float().transpose(-2, -1),
    )
    scores = scores * attention.attention_scale

    causal_mask = torch.ones(
        sequence_length,
        sequence_length,
        device=x.device,
        dtype=torch.bool,
    ).tril()
    scores = scores.masked_fill(
        causal_mask.logical_not(),
        float("-inf"),
    )

    probabilities = torch.softmax(scores, dim=-1)
    head_output = torch.matmul(
        probabilities,
        expanded_value.float(),
    ).to(x.dtype)
    merged = head_output.transpose(1, 2).contiguous().view(
        batch_size,
        sequence_length,
        attention.n_heads * attention.head_dim,
    )

    return F.linear(merged, attention.out_proj.weight)


def assert_finite_nonzero_gradients(
    attention: GroupedQueryCausalSelfAttention,
    x: Tensor,
) -> None:
    """Assert finite, nonzero gradients through all attention projections."""

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert x.grad.abs().sum() > 0

    for projection in (
        attention.q_proj,
        attention.k_proj,
        attention.v_proj,
        attention.out_proj,
    ):
        assert projection.weight.grad is not None
        assert torch.isfinite(projection.weight.grad).all()
        assert projection.weight.grad.abs().sum() > 0


def test_output_shape() -> None:
    attention = GroupedQueryCausalSelfAttention(OmegaConfig())
    x = torch.randn(2, 7, 256)

    output = attention(x)

    assert output.shape == (2, 7, 256)


def test_projection_dimensions_and_biases() -> None:
    attention = GroupedQueryCausalSelfAttention(OmegaConfig())

    assert attention.q_proj.in_features == 256
    assert attention.q_proj.out_features == 256
    assert attention.k_proj.in_features == 256
    assert attention.k_proj.out_features == 64
    assert attention.v_proj.in_features == 256
    assert attention.v_proj.out_features == 64
    assert attention.out_proj.in_features == 256
    assert attention.out_proj.out_features == 256

    assert attention.q_proj.bias is None
    assert attention.k_proj.bias is None
    assert attention.v_proj.bias is None
    assert attention.out_proj.bias is None


def test_internal_qkv_head_shapes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attention = GroupedQueryCausalSelfAttention(OmegaConfig())
    original_attend = attention._attend
    captured: dict[str, Any] = {}

    def recording_attend(
        query: Tensor,
        key: Tensor,
        value: Tensor,
        *,
        attn_mask: Tensor | None = None,
        is_causal: bool,
    ) -> Tensor:
        captured["query_shape"] = query.shape
        captured["key_shape"] = key.shape
        captured["value_shape"] = value.shape
        captured["attn_mask"] = attn_mask
        captured["is_causal"] = is_causal
        return original_attend(
            query,
            key,
            value,
            attn_mask=attn_mask,
            is_causal=is_causal,
        )

    monkeypatch.setattr(attention, "_attend", recording_attend)

    attention(torch.randn(2, 5, 256))

    assert captured["query_shape"] == torch.Size((2, 8, 5, 32))
    assert captured["key_shape"] == torch.Size((2, 2, 5, 32))
    assert captured["value_shape"] == torch.Size((2, 2, 5, 32))
    assert captured["attn_mask"] is None
    assert captured["is_causal"] is True


def test_default_gqa_head_mapping_uses_contiguous_query_groups() -> None:
    config = OmegaConfig(dropout=0.0)
    attention = GroupedQueryCausalSelfAttention(config).eval()

    with torch.no_grad():
        attention.q_proj.weight.zero_()
        attention.k_proj.weight.zero_()
        attention.v_proj.weight.zero_()
        attention.v_proj.weight[:, : config.kv_dim].copy_(
            torch.eye(config.kv_dim)
        )
        attention.out_proj.weight.copy_(torch.eye(config.d_model))

    x = torch.arange(
        1,
        config.d_model + 1,
        dtype=torch.float32,
    ).view(1, 1, config.d_model)

    output = attention(x)

    kv_head_zero = x[..., : config.head_dim]
    kv_head_one = x[..., config.head_dim : config.kv_dim]
    expected = torch.cat(
        [kv_head_zero] * config.query_groups
        + [kv_head_one] * config.query_groups,
        dim=-1,
    )

    torch.testing.assert_close(output, expected, rtol=0.0, atol=0.0)


def test_matches_explicit_fp32_reference() -> None:
    torch.manual_seed(42)
    attention = GroupedQueryCausalSelfAttention(
        OmegaConfig(dropout=0.0)
    ).eval()
    x = torch.randn(2, 9, 256)

    actual = attention(x)
    expected = reference_attention(attention, x)

    torch.testing.assert_close(
        actual,
        expected,
        rtol=1e-5,
        atol=1e-6,
    )


def test_causality_has_no_future_token_leakage() -> None:
    torch.manual_seed(42)
    attention = GroupedQueryCausalSelfAttention(
        OmegaConfig(dropout=0.0)
    ).eval()
    original = torch.randn(2, 6, 256)
    modified = original.clone()
    modified[:, 3:, :] = -original[:, 3:, :] + 100.0

    original_output = attention(original)
    modified_output = attention(modified)

    torch.testing.assert_close(
        original_output[:, :3, :],
        modified_output[:, :3, :],
        rtol=1e-6,
        atol=1e-6,
    )
    suffix_change = (
        original_output[:, 3:, :] - modified_output[:, 3:, :]
    ).abs()
    assert suffix_change.max() > 1e-2


def test_nonzero_start_pos_matches_explicit_reference() -> None:
    torch.manual_seed(42)
    attention = GroupedQueryCausalSelfAttention(
        OmegaConfig(dropout=0.0)
    ).eval()
    x = torch.randn(2, 7, 256)

    actual = attention(x, start_pos=11)
    expected = reference_attention(attention, x, start_pos=11)

    torch.testing.assert_close(
        actual,
        expected,
        rtol=1e-5,
        atol=1e-6,
    )


def test_start_pos_propagates_to_query_and_key_rope() -> None:
    attention = GroupedQueryCausalSelfAttention(OmegaConfig()).eval()
    positions: list[int] = []
    input_shapes: list[torch.Size] = []

    def record_rope_call(
        _module: nn.Module,
        args: tuple[Tensor, ...],
        kwargs: dict[str, Any],
    ) -> None:
        positions.append(kwargs["start_pos"])
        input_shapes.append(args[0].shape)

    handle = attention.rotary_embedding.register_forward_pre_hook(
        record_rope_call,
        with_kwargs=True,
    )
    try:
        attention(torch.randn(2, 5, 256), start_pos=13)
    finally:
        handle.remove()

    assert positions == [13, 13]
    assert input_shapes == [
        torch.Size((2, 8, 5, 32)),
        torch.Size((2, 2, 5, 32)),
    ]


def test_cpu_gradients_are_finite_and_reach_all_projections() -> None:
    torch.manual_seed(42)
    attention = GroupedQueryCausalSelfAttention(
        OmegaConfig(dropout=0.0)
    )
    x = torch.randn(2, 8, 256, requires_grad=True)

    output = attention(x)
    target = torch.randn_like(output)
    (output * target).sum().backward()

    assert torch.isfinite(output).all()
    assert_finite_nonzero_gradients(attention, x)


def test_maximum_configured_sequence_length() -> None:
    config = OmegaConfig(dropout=0.0)
    attention = GroupedQueryCausalSelfAttention(config).eval()
    x = torch.randn(1, config.max_seq_len, config.d_model)

    with torch.no_grad():
        output = attention(x)

    assert output.shape == x.shape
    assert torch.isfinite(output).all()


def test_exact_positional_cache_boundary() -> None:
    config = OmegaConfig(dropout=0.0)
    attention = GroupedQueryCausalSelfAttention(config).eval()
    x = torch.randn(1, 3, config.d_model)

    output = attention(
        x,
        start_pos=config.max_seq_len - x.shape[1],
    )

    assert output.shape == x.shape
    assert torch.isfinite(output).all()


@pytest.mark.parametrize(
    "shape",
    [
        (2, 256),
        (2, 3, 4, 256),
    ],
)
def test_incorrect_input_rank_rejected(shape: tuple[int, ...]) -> None:
    attention = GroupedQueryCausalSelfAttention(OmegaConfig())

    with pytest.raises(ValueError, match="rank-3"):
        attention(torch.randn(*shape))


def test_incorrect_d_model_rejected() -> None:
    attention = GroupedQueryCausalSelfAttention(OmegaConfig())

    with pytest.raises(ValueError, match="Expected final dimension 256"):
        attention(torch.randn(2, 4, 255))


def test_non_floating_input_rejected() -> None:
    attention = GroupedQueryCausalSelfAttention(OmegaConfig())

    with pytest.raises(ValueError, match="floating-point"):
        attention(torch.ones(2, 4, 256, dtype=torch.int64))


def test_empty_sequence_rejected() -> None:
    attention = GroupedQueryCausalSelfAttention(OmegaConfig())

    with pytest.raises(ValueError, match="positive sequence length"):
        attention(torch.empty(2, 0, 256))


def test_sdpa_receives_train_and_eval_dropout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dropout = 0.25
    attention = GroupedQueryCausalSelfAttention(
        OmegaConfig(dropout=dropout)
    )
    original_sdpa = attention_module.scaled_dot_product_attention
    received_dropout: list[float] = []

    def recording_sdpa(
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attn_mask: Tensor | None = None,
        dropout_p: float = 0.0,
        is_causal: bool = False,
        scale: float | None = None,
        enable_gqa: bool = False,
    ) -> Tensor:
        received_dropout.append(dropout_p)
        return original_sdpa(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
            enable_gqa=enable_gqa,
        )

    monkeypatch.setattr(
        attention_module,
        "scaled_dot_product_attention",
        recording_sdpa,
    )
    x = torch.randn(2, 6, 256)

    attention.train()
    attention(x)
    attention.eval()
    attention(x)

    assert received_dropout == [dropout, 0.0]


def test_zero_dropout_is_deterministic_in_train_and_eval() -> None:
    torch.manual_seed(42)
    attention = GroupedQueryCausalSelfAttention(
        OmegaConfig(dropout=0.0)
    )
    x = torch.randn(2, 7, 256)

    attention.train()
    train_first = attention(x)
    train_second = attention(x)

    attention.eval()
    eval_first = attention(x)
    eval_second = attention(x)

    torch.testing.assert_close(
        train_first,
        train_second,
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        eval_first,
        eval_second,
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        train_first,
        eval_first,
        rtol=0.0,
        atol=0.0,
    )


def cuda_bf16_supported() -> bool:
    """Return whether this host supports CUDA BF16 operations."""

    return torch.cuda.is_available() and torch.cuda.is_bf16_supported()


def run_cuda_reference_and_backward(
    dtype: torch.dtype,
    *,
    rtol: float,
    atol: float,
) -> None:
    """Compare a CUDA attention pass to the reference and test gradients."""

    torch.manual_seed(42)
    device = torch.device("cuda")
    attention = GroupedQueryCausalSelfAttention(
        OmegaConfig(dropout=0.0)
    ).to(device=device, dtype=dtype)
    attention.eval()
    x = torch.randn(
        2,
        17,
        256,
        device=device,
        dtype=dtype,
        requires_grad=True,
    )

    actual = attention(x, start_pos=7)
    with torch.no_grad():
        expected = reference_attention(
            attention,
            x,
            start_pos=7,
        )

    torch.testing.assert_close(
        actual,
        expected,
        rtol=rtol,
        atol=atol,
    )
    assert torch.isfinite(actual).all()

    target = torch.randn_like(actual)
    (actual.float() * target.float()).sum().backward()
    assert_finite_nonzero_gradients(attention, x)


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA unavailable",
)
def test_cuda_fp16_matches_reference_and_backward() -> None:
    run_cuda_reference_and_backward(
        torch.float16,
        rtol=3e-3,
        atol=3e-3,
    )


@pytest.mark.skipif(
    not cuda_bf16_supported(),
    reason="CUDA BF16 unavailable",
)
def test_cuda_bf16_matches_reference_and_backward() -> None:
    run_cuda_reference_and_backward(
        torch.bfloat16,
        rtol=2e-2,
        atol=2e-2,
    )
