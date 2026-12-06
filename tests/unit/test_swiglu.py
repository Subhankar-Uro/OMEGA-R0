"""Tests for the OMEGA SwiGLU feed-forward network."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

from omega.model.config import OmegaConfig
from omega.model.swiglu import SwiGLU


def reference_swiglu(
    x: Tensor,
    gate_weight: Tensor,
    up_weight: Tensor,
    down_weight: Tensor,
) -> Tensor:
    """Compute SwiGLU independently with functional PyTorch operations."""

    gate = F.linear(x, gate_weight)
    up = F.linear(x, up_weight)
    hidden = F.silu(gate) * up
    return F.linear(hidden, down_weight)


def assert_finite_nonzero_gradients(
    swiglu: SwiGLU,
    x: Tensor,
) -> None:
    """Assert finite, nonzero gradients through all SwiGLU projections."""

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert x.grad.abs().sum() > 0

    for projection in (
        swiglu.gate_proj,
        swiglu.up_proj,
        swiglu.down_proj,
    ):
        assert projection.weight.grad is not None
        assert torch.isfinite(projection.weight.grad).all()
        assert projection.weight.grad.abs().sum() > 0


def test_output_shape() -> None:
    swiglu = SwiGLU(OmegaConfig())
    x = torch.randn(2, 7, 256)

    output = swiglu(x)

    assert output.shape == (2, 7, 256)


def test_projection_dimensions_weight_shapes_and_biases() -> None:
    swiglu = SwiGLU(OmegaConfig())

    assert swiglu.d_model == 256
    assert swiglu.ffn_hidden_size == 1024

    assert swiglu.gate_proj.in_features == 256
    assert swiglu.gate_proj.out_features == 1024
    assert swiglu.gate_proj.weight.shape == (1024, 256)
    assert swiglu.gate_proj.bias is None

    assert swiglu.up_proj.in_features == 256
    assert swiglu.up_proj.out_features == 1024
    assert swiglu.up_proj.weight.shape == (1024, 256)
    assert swiglu.up_proj.bias is None

    assert swiglu.down_proj.in_features == 1024
    assert swiglu.down_proj.out_features == 256
    assert swiglu.down_proj.weight.shape == (256, 1024)
    assert swiglu.down_proj.bias is None


def test_default_parameter_count() -> None:
    swiglu = SwiGLU(OmegaConfig())

    gate_parameters = sum(
        parameter.numel()
        for parameter in swiglu.gate_proj.parameters()
    )
    up_parameters = sum(
        parameter.numel()
        for parameter in swiglu.up_proj.parameters()
    )
    down_parameters = sum(
        parameter.numel()
        for parameter in swiglu.down_proj.parameters()
    )
    total_parameters = sum(
        parameter.numel()
        for parameter in swiglu.parameters()
    )

    assert gate_parameters == 262_144
    assert up_parameters == 262_144
    assert down_parameters == 262_144
    assert total_parameters == 786_432


def test_matches_exact_cpu_fp32_functional_reference() -> None:
    torch.manual_seed(42)
    swiglu = SwiGLU(OmegaConfig())
    x = torch.randn(2, 9, 256)

    actual = swiglu(x)
    expected = reference_swiglu(
        x,
        swiglu.gate_proj.weight,
        swiglu.up_proj.weight,
        swiglu.down_proj.weight,
    )

    torch.testing.assert_close(
        actual,
        expected,
        rtol=0.0,
        atol=0.0,
    )


def test_gate_and_up_roles_follow_intended_convention() -> None:
    config = OmegaConfig(
        d_model=8,
        n_heads=2,
        n_kv_heads=1,
        ffn_hidden_size=4,
    )
    swiglu = SwiGLU(config)

    with torch.no_grad():
        swiglu.gate_proj.weight.zero_()
        swiglu.up_proj.weight.zero_()
        swiglu.down_proj.weight.zero_()

        swiglu.gate_proj.weight[0, 0] = 1.0
        swiglu.up_proj.weight[0, 0] = 2.0
        swiglu.down_proj.weight[0, 0] = 1.0

    x = torch.zeros(1, 1, config.d_model)
    x[0, 0, 0] = 1.0

    actual = swiglu(x)
    expected = reference_swiglu(
        x,
        swiglu.gate_proj.weight,
        swiglu.up_proj.weight,
        swiglu.down_proj.weight,
    )
    reversed_hidden = (
        F.silu(F.linear(x, swiglu.up_proj.weight))
        * F.linear(x, swiglu.gate_proj.weight)
    )
    reversed_output = F.linear(
        reversed_hidden,
        swiglu.down_proj.weight,
    )

    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
    assert (actual - reversed_output).abs().max() > 0.1


def test_is_deterministic_and_train_eval_equivalent() -> None:
    torch.manual_seed(42)
    swiglu = SwiGLU(OmegaConfig())
    x = torch.randn(2, 7, 256)

    swiglu.train()
    train_first = swiglu(x)
    train_second = swiglu(x)

    swiglu.eval()
    eval_first = swiglu(x)
    eval_second = swiglu(x)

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


def test_cpu_output_and_gradients_are_finite_and_nonzero() -> None:
    torch.manual_seed(42)
    swiglu = SwiGLU(OmegaConfig())
    x = torch.randn(2, 8, 256, requires_grad=True)

    output = swiglu(x)
    target = torch.randn_like(output)
    (output * target).sum().backward()

    assert torch.isfinite(output).all()
    assert_finite_nonzero_gradients(swiglu, x)


def test_batch_size_one() -> None:
    config = OmegaConfig()
    swiglu = SwiGLU(config)
    x = torch.randn(1, 7, config.d_model)

    output = swiglu(x)

    assert output.shape == x.shape


def test_sequence_length_one() -> None:
    config = OmegaConfig()
    swiglu = SwiGLU(config)
    x = torch.randn(2, 1, config.d_model)

    output = swiglu(x)

    assert output.shape == x.shape


def test_single_batch_single_token() -> None:
    config = OmegaConfig()
    swiglu = SwiGLU(config)
    x = torch.randn(1, 1, config.d_model)

    output = swiglu(x)

    assert output.shape == x.shape
    assert torch.isfinite(output).all()


def test_maximum_configured_sequence_length() -> None:
    config = OmegaConfig()
    swiglu = SwiGLU(config)
    x = torch.randn(1, config.max_seq_len, config.d_model)

    with torch.no_grad():
        output = swiglu(x)

    assert output.shape == x.shape
    assert torch.isfinite(output).all()


def test_sequence_longer_than_configured_maximum_is_supported() -> None:
    config = OmegaConfig(max_seq_len=4)
    swiglu = SwiGLU(config)
    x = torch.randn(1, 5, config.d_model)

    output = swiglu(x)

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
    swiglu = SwiGLU(OmegaConfig())

    with pytest.raises(ValueError, match="rank-3"):
        swiglu(torch.randn(*shape))


def test_incorrect_d_model_rejected() -> None:
    swiglu = SwiGLU(OmegaConfig())

    with pytest.raises(ValueError, match="Expected final dimension 256"):
        swiglu(torch.randn(2, 4, 255))


def test_non_floating_input_rejected() -> None:
    swiglu = SwiGLU(OmegaConfig())

    with pytest.raises(ValueError, match="floating-point"):
        swiglu(torch.ones(2, 4, 256, dtype=torch.int64))


def test_empty_sequence_rejected() -> None:
    swiglu = SwiGLU(OmegaConfig())

    with pytest.raises(ValueError, match="positive sequence length"):
        swiglu(torch.empty(2, 0, 256))


def cuda_bf16_supported() -> bool:
    """Return whether this host supports CUDA BF16 operations."""

    return torch.cuda.is_available() and torch.cuda.is_bf16_supported()


def run_cuda_reference_and_backward(
    dtype: torch.dtype,
    *,
    rtol: float,
    atol: float,
) -> None:
    """Compare reduced precision to an FP32 reference and test gradients."""

    torch.manual_seed(42)
    device = torch.device("cuda")
    config = OmegaConfig()
    swiglu = SwiGLU(config).to(device=device, dtype=dtype)
    x = torch.randn(
        2,
        17,
        config.d_model,
        device=device,
        dtype=dtype,
        requires_grad=True,
    )

    actual = swiglu(x)
    with torch.no_grad():
        expected = reference_swiglu(
            x.float(),
            swiglu.gate_proj.weight.float(),
            swiglu.up_proj.weight.float(),
            swiglu.down_proj.weight.float(),
        ).to(dtype)

    torch.testing.assert_close(
        actual,
        expected,
        rtol=rtol,
        atol=atol,
    )
    assert actual.shape == x.shape
    assert actual.dtype == dtype
    assert actual.device == x.device
    assert torch.isfinite(actual).all()

    target = torch.randn_like(actual)
    (actual.float() * target.float()).sum().backward()

    assert_finite_nonzero_gradients(swiglu, x)


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA unavailable",
)
def test_cuda_fp16_matches_fp32_reference_and_backward() -> None:
    run_cuda_reference_and_backward(
        torch.float16,
        rtol=3e-3,
        atol=3e-3,
    )


@pytest.mark.skipif(
    not cuda_bf16_supported(),
    reason="CUDA BF16 unavailable",
)
def test_cuda_bf16_matches_fp32_reference_and_backward() -> None:
    run_cuda_reference_and_backward(
        torch.bfloat16,
        rtol=2e-2,
        atol=2e-2,
    )
