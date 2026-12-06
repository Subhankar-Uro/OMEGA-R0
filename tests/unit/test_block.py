"""Tests for the OMEGA pre-normalized Transformer block."""

from __future__ import annotations

from typing import Any

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from omega.model.attention import GroupedQueryCausalSelfAttention
from omega.model.block import TransformerBlock
from omega.model.config import OmegaConfig
from omega.model.rmsnorm import RMSNorm
from omega.model.swiglu import SwiGLU


def reference_rmsnorm(
    x: Tensor,
    weight: Tensor,
    eps: float,
) -> Tensor:
    """Compute RMSNorm independently with FP32 statistics."""

    input_dtype = x.dtype
    x_float = x.float()
    weight_float = weight.float()
    rms_inverse = torch.rsqrt(
        x_float.pow(2).mean(dim=-1, keepdim=True) + eps
    )
    return (x_float * rms_inverse * weight_float).to(input_dtype)


def reference_rope(
    x: Tensor,
    *,
    theta: float,
    start_pos: int,
) -> Tensor:
    """Apply the adjacent-pair RoPE convention independently."""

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
    start_pos: int,
) -> Tensor:
    """Compute grouped-query causal attention without production forwards."""

    batch_size, sequence_length, _ = x.shape
    query = F.linear(
        x,
        attention.q_proj.weight.to(dtype=x.dtype),
    ).view(
        batch_size,
        sequence_length,
        attention.n_heads,
        attention.head_dim,
    )
    key = F.linear(
        x,
        attention.k_proj.weight.to(dtype=x.dtype),
    ).view(
        batch_size,
        sequence_length,
        attention.n_kv_heads,
        attention.head_dim,
    )
    value = F.linear(
        x,
        attention.v_proj.weight.to(dtype=x.dtype),
    ).view(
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

    return F.linear(
        merged,
        attention.out_proj.weight.to(dtype=x.dtype),
    )


def reference_swiglu(
    swiglu: SwiGLU,
    x: Tensor,
) -> Tensor:
    """Compute SwiGLU independently with functional operations."""

    gate = F.linear(
        x,
        swiglu.gate_proj.weight.to(dtype=x.dtype),
    )
    up = F.linear(
        x,
        swiglu.up_proj.weight.to(dtype=x.dtype),
    )
    hidden = F.silu(gate) * up
    return F.linear(
        hidden,
        swiglu.down_proj.weight.to(dtype=x.dtype),
    )


def reference_block(
    block: TransformerBlock,
    x: Tensor,
    *,
    start_pos: int,
) -> Tensor:
    """Compute the complete pre-norm block without production forwards."""

    attention_input = reference_rmsnorm(
        x,
        block.attention_norm.weight,
        block.attention_norm.eps,
    )
    attention_output = reference_attention(
        block.attention,
        attention_input,
        start_pos=start_pos,
    )
    hidden = x + attention_output
    ffn_input = reference_rmsnorm(
        hidden,
        block.ffn_norm.weight,
        block.ffn_norm.eps,
    )
    ffn_output = reference_swiglu(block.swiglu, ffn_input)
    return hidden + ffn_output


def assert_finite_nonzero_gradients(
    block: TransformerBlock,
    x: Tensor,
) -> None:
    """Require finite, nonzero gradients through every block parameter."""

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert x.grad.abs().sum() > 0

    expected_parameters = {
        "attention_norm.weight",
        "attention.q_proj.weight",
        "attention.k_proj.weight",
        "attention.v_proj.weight",
        "attention.out_proj.weight",
        "ffn_norm.weight",
        "swiglu.gate_proj.weight",
        "swiglu.up_proj.weight",
        "swiglu.down_proj.weight",
    }
    named_parameters = dict(block.named_parameters())

    assert set(named_parameters) == expected_parameters
    for parameter in named_parameters.values():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0


def test_output_shape() -> None:
    block = TransformerBlock(OmegaConfig())
    x = torch.randn(2, 7, 256)

    output = block(x)

    assert output.shape == x.shape


def test_exact_component_structure_and_dimensions() -> None:
    config = OmegaConfig()
    block = TransformerBlock(config)

    assert isinstance(block.attention_norm, RMSNorm)
    assert isinstance(block.ffn_norm, RMSNorm)
    assert block.attention_norm is not block.ffn_norm
    assert sum(
        isinstance(module, RMSNorm)
        for module in block.modules()
    ) == 2
    assert block.attention_norm.dim == config.d_model
    assert block.ffn_norm.dim == config.d_model
    assert block.attention_norm.eps == config.rms_norm_eps
    assert block.ffn_norm.eps == config.rms_norm_eps

    assert isinstance(
        block.attention,
        GroupedQueryCausalSelfAttention,
    )
    assert block.attention.d_model == config.d_model
    assert block.attention.n_heads == config.n_heads
    assert block.attention.n_kv_heads == config.n_kv_heads
    assert block.attention.head_dim == config.head_dim

    assert isinstance(block.swiglu, SwiGLU)
    assert block.swiglu.d_model == config.d_model
    assert block.swiglu.ffn_hidden_size == config.ffn_hidden_size

    assert not any(
        isinstance(module, nn.Dropout)
        for module in block.modules()
    )


def test_default_parameter_counts() -> None:
    config = OmegaConfig()
    block = TransformerBlock(config)

    attention_parameters = sum(
        parameter.numel()
        for parameter in block.attention.parameters()
    )
    swiglu_parameters = sum(
        parameter.numel()
        for parameter in block.swiglu.parameters()
    )
    norm_parameters = (
        block.attention_norm.weight.numel()
        + block.ffn_norm.weight.numel()
    )
    block_parameters = sum(
        parameter.numel()
        for parameter in block.parameters()
    )

    assert attention_parameters == 163_840
    assert swiglu_parameters == 786_432
    assert norm_parameters == 512
    assert block_parameters == 950_784
    assert block_parameters * config.n_layers == 5_704_704


def test_matches_independent_cpu_fp32_reference() -> None:
    torch.manual_seed(42)
    block = TransformerBlock(OmegaConfig(dropout=0.0)).eval()
    x = torch.randn(2, 9, 256, dtype=torch.float32)

    actual = block(x, start_pos=7)
    expected = reference_block(block, x, start_pos=7)

    torch.testing.assert_close(
        actual,
        expected,
        rtol=1e-5,
        atol=1e-6,
    )


def test_exact_residual_ordering_and_dataflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = OmegaConfig(dropout=0.0)
    block = TransformerBlock(config)
    x = torch.randn(1, 3, config.d_model)
    attention_norm_output = x * 2.0 + 1.0
    attention_output = torch.full_like(x, 0.25)
    hidden = x + attention_output
    ffn_norm_output = hidden * 3.0 - 2.0
    ffn_output = torch.full_like(x, -0.5)
    calls: list[str] = []

    def attention_norm_forward(value: Tensor) -> Tensor:
        calls.append("attention_norm")
        assert value is x
        return attention_norm_output

    def attention_forward(
        value: Tensor,
        *,
        start_pos: int = 0,
    ) -> Tensor:
        calls.append("attention")
        assert value is attention_norm_output
        assert start_pos == 19
        return attention_output

    def ffn_norm_forward(value: Tensor) -> Tensor:
        calls.append("ffn_norm")
        torch.testing.assert_close(value, hidden, rtol=0.0, atol=0.0)
        return ffn_norm_output

    def swiglu_forward(value: Tensor) -> Tensor:
        calls.append("swiglu")
        assert value is ffn_norm_output
        return ffn_output

    monkeypatch.setattr(
        block.attention_norm,
        "forward",
        attention_norm_forward,
    )
    monkeypatch.setattr(
        block.attention,
        "forward",
        attention_forward,
    )
    monkeypatch.setattr(
        block.ffn_norm,
        "forward",
        ffn_norm_forward,
    )
    monkeypatch.setattr(
        block.swiglu,
        "forward",
        swiglu_forward,
    )

    output = block(x, start_pos=19)

    assert calls == [
        "attention_norm",
        "attention",
        "ffn_norm",
        "swiglu",
    ]
    torch.testing.assert_close(
        output,
        hidden + ffn_output,
        rtol=0.0,
        atol=0.0,
    )


def test_zero_attention_branch_preserves_first_residual() -> None:
    torch.manual_seed(42)
    config = OmegaConfig(dropout=0.0)
    block = TransformerBlock(config).eval()
    x = torch.randn(2, 5, config.d_model)
    ffn_norm_inputs: list[Tensor] = []

    with torch.no_grad():
        block.attention.out_proj.weight.zero_()

    def record_ffn_norm_input(
        _module: nn.Module,
        args: tuple[Tensor, ...],
    ) -> None:
        ffn_norm_inputs.append(args[0].detach().clone())

    handle = block.ffn_norm.register_forward_pre_hook(
        record_ffn_norm_input
    )
    try:
        block(x)
    finally:
        handle.remove()

    assert len(ffn_norm_inputs) == 1
    assert torch.equal(ffn_norm_inputs[0], x)


def test_zero_ffn_branch_preserves_attention_residual() -> None:
    torch.manual_seed(42)
    config = OmegaConfig(dropout=0.0)
    block = TransformerBlock(config).eval()
    x = torch.randn(2, 5, config.d_model)
    attention_outputs: list[Tensor] = []

    with torch.no_grad():
        block.swiglu.down_proj.weight.zero_()

    def record_attention_output(
        _module: nn.Module,
        _args: tuple[Tensor, ...],
        output: Tensor,
    ) -> None:
        attention_outputs.append(output.detach().clone())

    handle = block.attention.register_forward_hook(
        record_attention_output
    )
    try:
        output = block(x)
    finally:
        handle.remove()

    assert len(attention_outputs) == 1
    expected = x + attention_outputs[0]
    assert torch.equal(output, expected)


def test_zero_attention_and_ffn_branches_are_exact_identity() -> None:
    torch.manual_seed(42)
    config = OmegaConfig(dropout=0.0)
    block = TransformerBlock(config).eval()
    x = torch.randn(2, 5, config.d_model)

    with torch.no_grad():
        block.attention.out_proj.weight.zero_()
        block.swiglu.down_proj.weight.zero_()

    output = block(x)

    assert torch.equal(output, x)


def test_start_pos_is_forwarded_unchanged_to_attention() -> None:
    config = OmegaConfig(dropout=0.0)
    block = TransformerBlock(config).eval()
    positions: list[int] = []

    def record_attention_call(
        _module: nn.Module,
        _args: tuple[Tensor, ...],
        kwargs: dict[str, Any],
    ) -> None:
        positions.append(kwargs["start_pos"])

    handle = block.attention.register_forward_pre_hook(
        record_attention_call,
        with_kwargs=True,
    )
    try:
        block(torch.randn(2, 5, config.d_model), start_pos=13)
    finally:
        handle.remove()

    assert positions == [13]


def test_cpu_output_and_all_gradients_are_finite_and_nonzero() -> None:
    torch.manual_seed(42)
    config = OmegaConfig(dropout=0.0)
    block = TransformerBlock(config)
    x = torch.randn(
        2,
        8,
        config.d_model,
        requires_grad=True,
    )

    output = block(x)
    target = torch.randn_like(output)
    (output * target).sum().backward()

    assert torch.isfinite(output).all()
    assert_finite_nonzero_gradients(block, x)


@pytest.mark.parametrize(
    "shape",
    [
        (1, 7, 256),
        (2, 1, 256),
        (1, 1, 256),
    ],
)
def test_batch_and_sequence_boundary_shapes(
    shape: tuple[int, int, int],
) -> None:
    block = TransformerBlock(OmegaConfig())
    x = torch.randn(*shape)

    output = block(x)

    assert output.shape == x.shape
    assert torch.isfinite(output).all()


def test_maximum_configured_sequence_length() -> None:
    config = OmegaConfig(dropout=0.0)
    block = TransformerBlock(config).eval()
    x = torch.randn(1, config.max_seq_len, config.d_model)

    with torch.no_grad():
        output = block(x)

    assert output.shape == x.shape
    assert torch.isfinite(output).all()


def test_exact_rope_positional_cache_boundary() -> None:
    config = OmegaConfig(max_seq_len=8, dropout=0.0)
    block = TransformerBlock(config).eval()
    x = torch.randn(1, 3, config.d_model)

    output = block(x, start_pos=5)

    assert output.shape == x.shape
    assert torch.isfinite(output).all()


@pytest.mark.parametrize(
    "shape",
    [
        (256,),
        (2, 256),
        (2, 3, 4, 256),
    ],
)
def test_incorrect_input_rank_rejected(
    shape: tuple[int, ...],
) -> None:
    block = TransformerBlock(OmegaConfig())

    with pytest.raises(ValueError, match="TransformerBlock.*rank-3"):
        block(torch.randn(*shape))


def test_incorrect_d_model_error_propagates() -> None:
    block = TransformerBlock(OmegaConfig())

    with pytest.raises(ValueError, match="Expected final dimension 256"):
        block(torch.randn(2, 4, 255))


def test_non_floating_input_error_propagates() -> None:
    block = TransformerBlock(OmegaConfig())

    with pytest.raises(ValueError, match="floating-point"):
        block(torch.ones(2, 4, 256, dtype=torch.int64))


def test_empty_sequence_error_propagates() -> None:
    block = TransformerBlock(OmegaConfig())

    with pytest.raises(ValueError, match="positive sequence length"):
        block(torch.empty(2, 0, 256))


def test_negative_start_pos_error_propagates() -> None:
    block = TransformerBlock(OmegaConfig())

    with pytest.raises(ValueError, match="start_pos"):
        block(torch.randn(2, 4, 256), start_pos=-1)


@pytest.mark.parametrize("start_pos", [1.5, True])
def test_non_integer_start_pos_error_propagates(
    start_pos: Any,
) -> None:
    block = TransformerBlock(OmegaConfig())

    with pytest.raises(TypeError, match="start_pos"):
        block(torch.randn(2, 4, 256), start_pos=start_pos)


def test_rope_cache_overflow_error_propagates() -> None:
    config = OmegaConfig(max_seq_len=8)
    block = TransformerBlock(config)

    with pytest.raises(ValueError, match="exceed RoPE cache"):
        block(
            torch.randn(2, 4, config.d_model),
            start_pos=5,
        )


def test_zero_dropout_is_deterministic_in_train_and_eval() -> None:
    torch.manual_seed(42)
    config = OmegaConfig(dropout=0.0)
    block = TransformerBlock(config)
    x = torch.randn(2, 7, config.d_model)

    block.train()
    train_first = block(x)
    train_second = block(x)

    block.eval()
    eval_first = block(x)
    eval_second = block(x)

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
    """Compare a reduced-precision block to FP32 and test gradients."""

    torch.manual_seed(42)
    device = torch.device("cuda")
    config = OmegaConfig(dropout=0.0)
    block = TransformerBlock(config).to(
        device=device,
        dtype=dtype,
    )
    block.eval()
    x = torch.randn(
        2,
        17,
        config.d_model,
        device=device,
        dtype=dtype,
        requires_grad=True,
    )

    actual = block(x, start_pos=7)
    with torch.no_grad():
        expected = reference_block(
            block,
            x.detach().float(),
            start_pos=7,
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

    assert_finite_nonzero_gradients(block, x)


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA unavailable",
)
def test_cuda_fp16_matches_fp32_reference_and_backward() -> None:
    run_cuda_reference_and_backward(
        torch.float16,
        rtol=5e-3,
        atol=5e-3,
    )


@pytest.mark.skipif(
    not cuda_bf16_supported(),
    reason="CUDA BF16 unavailable",
)
def test_cuda_bf16_matches_fp32_reference_and_backward() -> None:
    run_cuda_reference_and_backward(
        torch.bfloat16,
        rtol=3e-2,
        atol=3e-2,
    )
