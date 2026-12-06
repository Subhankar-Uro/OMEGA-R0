"""Tests for OMEGA rotary position embeddings."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from omega.model.rope import (
    RotaryEmbedding,
    apply_rotary_embedding,
    build_rope_cache,
)


def reference_rope(
    x: torch.Tensor,
    *,
    theta: float = 10_000.0,
    start_pos: int = 0,
) -> torch.Tensor:
    """Apply adjacent-pair RoPE directly in FP32."""

    head_dim = x.shape[-1]
    indices = torch.arange(0, head_dim, 2, dtype=torch.float32)
    inverse_frequencies = theta ** (-indices / head_dim)
    positions = torch.arange(
        start_pos,
        start_pos + x.shape[-2],
        dtype=torch.float32,
    )
    frequencies = torch.outer(positions, inverse_frequencies).to(x.device)
    cos = frequencies.cos().unsqueeze(0).unsqueeze(0)
    sin = frequencies.sin().unsqueeze(0).unsqueeze(0)

    x_float = x.float()
    even = x_float[..., 0::2]
    odd = x_float[..., 1::2]
    rotated = torch.stack(
        (even * cos - odd * sin, even * sin + odd * cos),
        dim=-1,
    ).flatten(-2)
    return rotated.to(x.dtype)


def test_cache_shape_and_reference_values() -> None:
    cos, sin = build_rope_cache(head_dim=8, max_seq_len=6, theta=100.0)
    indices = torch.arange(0, 8, 2, dtype=torch.float32)
    frequencies = torch.outer(
        torch.arange(6, dtype=torch.float32),
        100.0 ** (-indices / 8),
    )

    assert cos.shape == (6, 4)
    assert sin.shape == (6, 4)
    assert cos.dtype == torch.float32
    assert sin.dtype == torch.float32
    torch.testing.assert_close(cos, frequencies.cos())
    torch.testing.assert_close(sin, frequencies.sin())


def test_position_zero_is_identity() -> None:
    rope = RotaryEmbedding(head_dim=8, max_seq_len=1)
    x = torch.randn(2, 3, 1, 8)

    torch.testing.assert_close(rope(x), x)


def test_matches_direct_fp32_reference_and_preserves_norm() -> None:
    torch.manual_seed(42)
    rope = RotaryEmbedding(head_dim=8, max_seq_len=16)
    x = torch.randn(2, 4, 5, 8)
    actual = rope(x, start_pos=3)
    expected = reference_rope(x, start_pos=3)

    assert actual.shape == x.shape
    assert actual.dtype == x.dtype
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        actual.float().norm(dim=-1),
        x.float().norm(dim=-1),
        rtol=1e-5,
        atol=1e-6,
    )


@pytest.mark.parametrize("heads", [8, 2])
def test_supports_query_and_kv_head_counts(heads: int) -> None:
    rope = RotaryEmbedding(head_dim=8, max_seq_len=8)
    x = torch.randn(2, heads, 6, 8)

    torch.testing.assert_close(rope(x), reference_rope(x))


def test_nonzero_start_pos_and_chunked_calls_match_full_sequence() -> None:
    torch.manual_seed(42)
    rope = RotaryEmbedding(head_dim=8, max_seq_len=12)
    x = torch.randn(2, 4, 12, 8)
    full = rope(x)
    chunked = torch.cat(
        (
            rope(x[..., :5, :], start_pos=0),
            rope(x[..., 5:9, :], start_pos=5),
            rope(x[..., 9:, :], start_pos=9),
        ),
        dim=-2,
    )

    torch.testing.assert_close(full, chunked)
    torch.testing.assert_close(
        rope(x[..., 5:9, :], start_pos=5),
        reference_rope(x[..., 5:9, :], start_pos=5),
    )


def test_exact_final_cache_boundary_is_valid() -> None:
    rope = RotaryEmbedding(head_dim=8, max_seq_len=8)
    x = torch.randn(2, 3, 3, 8)

    torch.testing.assert_close(
        rope(x, start_pos=5),
        reference_rope(x, start_pos=5),
    )


def test_cache_overflow_rejected() -> None:
    rope = RotaryEmbedding(head_dim=8, max_seq_len=8)

    with pytest.raises(ValueError, match="exceed RoPE cache"):
        rope(torch.randn(2, 3, 4, 8), start_pos=5)


def test_negative_start_pos_rejected() -> None:
    rope = RotaryEmbedding(head_dim=8, max_seq_len=8)
    x = torch.randn(2, 3, 4, 8)

    with pytest.raises(ValueError, match="start_pos"):
        rope(x, start_pos=-1)


@pytest.mark.parametrize("start_pos", [1.5, True])
def test_non_integer_start_pos_rejected(start_pos: Any) -> None:
    rope = RotaryEmbedding(head_dim=8, max_seq_len=8)
    x = torch.randn(2, 3, 4, 8)

    with pytest.raises(TypeError, match="start_pos"):
        rope(x, start_pos=start_pos)


@pytest.mark.parametrize(
    "x,cos,sin,error",
    [
        (
            torch.randn(2, 3, 8),
            torch.empty(4, 4),
            torch.empty(4, 4),
            "rank-4",
        ),
        (
            torch.empty(2, 3, 4, 0),
            torch.empty(4, 0),
            torch.empty(4, 0),
            "positive head dimension",
        ),
        (
            torch.randn(2, 3, 4, 7),
            torch.empty(4, 4),
            torch.empty(4, 4),
            "even head dimension",
        ),
        (
            torch.randn(2, 3, 4, 8),
            torch.empty(4, 4, 1),
            torch.empty(4, 4, 1),
            "rank 2",
        ),
        (
            torch.randn(2, 3, 4, 8),
            torch.empty(4, 4),
            torch.empty(5, 4),
            "identical shapes",
        ),
        (
            torch.randn(2, 3, 4, 8),
            torch.empty(4, 3),
            torch.empty(4, 3),
            "does not match input",
        ),
    ],
)
def test_malformed_inputs_and_caches_rejected(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    error: str,
) -> None:
    with pytest.raises(ValueError, match=error):
        apply_rotary_embedding(x, cos, sin)


def test_non_floating_input_rejected() -> None:
    rope = RotaryEmbedding(head_dim=8, max_seq_len=4)

    with pytest.raises(ValueError, match="floating-point"):
        rope(torch.ones(2, 3, 4, 8, dtype=torch.int64))


def test_cpu_gradient_propagation() -> None:
    rope = RotaryEmbedding(head_dim=8, max_seq_len=6)
    x = torch.randn(2, 3, 6, 8, requires_grad=True)

    rope(x).square().mean().backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_authoritative_fp32_cache_recovers_after_dtype_conversion(
    dtype: torch.dtype,
) -> None:
    rope = RotaryEmbedding(head_dim=8, max_seq_len=32).to(dtype=dtype)
    assert rope.cos_cached.dtype == dtype
    assert rope.sin_cached.dtype == dtype
    x = torch.randn(2, 3, 8, 8, dtype=dtype)

    actual = rope(x, start_pos=17)
    expected = reference_rope(x, start_pos=17)

    assert rope.cos_cached.dtype == torch.float32
    assert rope.sin_cached.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


def cuda_bf16_supported() -> bool:
    """Return whether this host supports CUDA BF16 operations."""

    return torch.cuda.is_available() and torch.cuda.is_bf16_supported()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_fp16_forward_and_backward() -> None:
    device = torch.device("cuda")
    rope = RotaryEmbedding(head_dim=32, max_seq_len=64).to(
        device=device,
        dtype=torch.float16,
    )
    x = torch.randn(
        2,
        8,
        32,
        32,
        device=device,
        dtype=torch.float16,
        requires_grad=True,
    )

    actual = rope(x, start_pos=16)
    expected = reference_rope(x, start_pos=16)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
    actual.float().square().mean().backward()

    assert actual.dtype == torch.float16
    assert actual.device == x.device
    assert rope.cos_cached.dtype == torch.float32
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


@pytest.mark.skipif(not cuda_bf16_supported(), reason="CUDA BF16 unavailable")
def test_cuda_bf16_forward_and_backward() -> None:
    device = torch.device("cuda")
    rope = RotaryEmbedding(head_dim=32, max_seq_len=64).to(
        device=device,
        dtype=torch.bfloat16,
    )
    x = torch.randn(
        2,
        8,
        32,
        32,
        device=device,
        dtype=torch.bfloat16,
        requires_grad=True,
    )

    actual = rope(x, start_pos=16)
    expected = reference_rope(x, start_pos=16)
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
    actual.float().square().mean().backward()

    assert actual.dtype == torch.bfloat16
    assert actual.device == x.device
    assert rope.cos_cached.dtype == torch.float32
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
