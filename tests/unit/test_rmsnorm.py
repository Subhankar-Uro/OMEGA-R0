"""Tests for OMEGA RMSNorm."""

from __future__ import annotations

import pytest
import torch

from omega.model.rmsnorm import RMSNorm


def reference_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Straightforward FP32 RMSNorm reference implementation."""

    input_dtype = x.dtype

    x_float = x.float()
    weight_float = weight.float()

    rms = torch.sqrt(
        x_float.pow(2).mean(
            dim=-1,
            keepdim=True,
        )
        + eps
    )

    output = (x_float / rms) * weight_float

    return output.to(input_dtype)


def test_shape_preserved() -> None:
    norm = RMSNorm(dim=64)

    x = torch.randn(2, 16, 64)

    y = norm(x)

    assert y.shape == x.shape


def test_matches_reference_cpu() -> None:
    torch.manual_seed(42)

    norm = RMSNorm(dim=64)

    x = torch.randn(
        4,
        8,
        64,
        dtype=torch.float32,
    )

    actual = norm(x)

    expected = reference_rmsnorm(
        x,
        norm.weight,
        norm.eps,
    )

    torch.testing.assert_close(
        actual,
        expected,
        rtol=1e-5,
        atol=1e-6,
    )


def test_gradient_flows() -> None:
    torch.manual_seed(42)

    norm = RMSNorm(dim=64)

    x = torch.randn(
        4,
        8,
        64,
        requires_grad=True,
    )

    y = norm(x)
    loss = y.square().mean()

    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    assert norm.weight.grad is not None
    assert torch.isfinite(norm.weight.grad).all()


def test_invalid_dimension_rejected() -> None:
    with pytest.raises(ValueError):
        RMSNorm(dim=0)


def test_wrong_input_dimension_rejected() -> None:
    norm = RMSNorm(dim=64)

    x = torch.randn(2, 16, 32)

    with pytest.raises(ValueError):
        norm(x)


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA unavailable",
)
def test_matches_reference_cuda_fp16() -> None:
    torch.manual_seed(42)

    device = torch.device("cuda")

    norm = RMSNorm(dim=256).to(
        device=device,
        dtype=torch.float16,
    )

    x = torch.randn(
        8,
        128,
        256,
        device=device,
        dtype=torch.float16,
    )

    actual = norm(x)

    expected = reference_rmsnorm(
        x,
        norm.weight,
        norm.eps,
    )

    torch.testing.assert_close(
        actual,
        expected,
        rtol=2e-3,
        atol=2e-3,
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA unavailable",
)
def test_cuda_backward_fp16() -> None:
    torch.manual_seed(42)

    device = torch.device("cuda")

    norm = RMSNorm(dim=256).to(
        device=device,
        dtype=torch.float16,
    )

    x = torch.randn(
        4,
        64,
        256,
        device=device,
        dtype=torch.float16,
        requires_grad=True,
    )

    y = norm(x)
    loss = y.float().square().mean()

    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    assert norm.weight.grad is not None
    assert torch.isfinite(norm.weight.grad).all()
