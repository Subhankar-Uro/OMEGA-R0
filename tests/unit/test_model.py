"""Tests for the complete OMEGA-R0-A decoder language model."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from omega.model.block import TransformerBlock
from omega.model.config import OmegaConfig
from omega.model.embedding import TokenEmbedding
from omega.model.lm_head import LMHead
from omega.model.model import OmegaDecoderLM
from omega.model.rmsnorm import RMSNorm


def small_config(
    *,
    tie_word_embeddings: bool = True,
    n_layers: int = 2,
    initializer_std: float = 0.02,
) -> OmegaConfig:
    """Return a small valid complete-model configuration."""

    return OmegaConfig(
        vocab_size=11,
        max_seq_len=8,
        d_model=8,
        n_layers=n_layers,
        n_heads=2,
        n_kv_heads=1,
        ffn_hidden_size=16,
        dropout=0.0,
        initializer_std=initializer_std,
        tie_word_embeddings=tie_word_embeddings,
    )


def reference_rmsnorm(
    x: Tensor,
    weight: Tensor,
    eps: float,
) -> Tensor:
    """Compute RMSNorm independently with FP32 statistics."""

    input_dtype = x.dtype
    x_float = x.float()
    rms_inverse = torch.rsqrt(
        x_float.pow(2).mean(dim=-1, keepdim=True) + eps
    )
    return (x_float * rms_inverse * weight.float()).to(input_dtype)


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
    block: TransformerBlock,
    x: Tensor,
    *,
    start_pos: int,
) -> Tensor:
    """Compute grouped-query causal attention without production forwards."""

    attention = block.attention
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

    query = reference_rope(
        query.transpose(1, 2),
        theta=attention.rotary_embedding.theta,
        start_pos=start_pos,
    )
    key = reference_rope(
        key.transpose(1, 2),
        theta=attention.rotary_embedding.theta,
        start_pos=start_pos,
    )
    value = value.transpose(1, 2)

    query_groups = attention.n_heads // attention.n_kv_heads
    key = key.repeat_interleave(query_groups, dim=1)
    value = value.repeat_interleave(query_groups, dim=1)

    scores = torch.matmul(
        query.float(),
        key.float().transpose(-2, -1),
    ) * attention.attention_scale
    causal_mask = torch.ones(
        sequence_length,
        sequence_length,
        device=x.device,
        dtype=torch.bool,
    ).tril()
    scores = scores.masked_fill(~causal_mask, float("-inf"))
    probabilities = torch.softmax(scores, dim=-1)
    head_output = torch.matmul(
        probabilities,
        value.float(),
    ).to(x.dtype)
    merged = head_output.transpose(1, 2).contiguous().view(
        batch_size,
        sequence_length,
        attention.n_heads * attention.head_dim,
    )
    return F.linear(merged, attention.out_proj.weight)


def reference_swiglu(block: TransformerBlock, x: Tensor) -> Tensor:
    """Compute the block's SwiGLU branch independently."""

    gate = F.linear(x, block.swiglu.gate_proj.weight)
    up = F.linear(x, block.swiglu.up_proj.weight)
    hidden = F.silu(gate) * up
    return F.linear(hidden, block.swiglu.down_proj.weight)


def reference_block(
    block: TransformerBlock,
    x: Tensor,
    *,
    start_pos: int,
) -> Tensor:
    """Compute one complete pre-norm block independently."""

    attention_input = reference_rmsnorm(
        x,
        block.attention_norm.weight,
        block.attention_norm.eps,
    )
    attention_output = reference_attention(
        block,
        attention_input,
        start_pos=start_pos,
    )
    hidden = x + attention_output
    ffn_input = reference_rmsnorm(
        hidden,
        block.ffn_norm.weight,
        block.ffn_norm.eps,
    )
    return hidden + reference_swiglu(block, ffn_input)


def reference_model_with_trace(
    model: OmegaDecoderLM,
    token_ids: Tensor,
    *,
    start_pos: int,
) -> tuple[Tensor, list[Tensor], Tensor, Tensor]:
    """Compute complete-model outputs without production forward methods."""

    embedding_output = F.embedding(
        token_ids,
        model.token_embedding.weight,
    )
    hidden = embedding_output
    block_outputs: list[Tensor] = []

    for block in model.blocks:
        hidden = reference_block(
            block,
            hidden,
            start_pos=start_pos,
        )
        block_outputs.append(hidden)

    final_norm_output = reference_rmsnorm(
        hidden,
        model.final_norm.weight,
        model.final_norm.eps,
    )
    logits = F.linear(final_norm_output, model.lm_head.weight)
    return embedding_output, block_outputs, final_norm_output, logits


def set_controlled_parameters(model: OmegaDecoderLM) -> None:
    """Set deterministic nontrivial parameters for integration tests."""

    with torch.no_grad():
        for index, parameter in enumerate(model.parameters()):
            values = torch.linspace(
                -0.15,
                0.15,
                parameter.numel(),
                dtype=parameter.dtype,
                device=parameter.device,
            ).reshape_as(parameter)
            parameter.copy_(values + index * 0.001)

        for index, module in enumerate(
            module
            for module in model.modules()
            if isinstance(module, RMSNorm)
        ):
            module.weight.copy_(
                torch.linspace(
                    0.6 + index * 0.05,
                    1.4 + index * 0.05,
                    module.weight.numel(),
                    dtype=module.weight.dtype,
                    device=module.weight.device,
                )
            )


def assert_all_parameter_gradients(model: OmegaDecoderLM) -> None:
    """Require a finite, nonzero gradient for every unique parameter."""

    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name


def test_exact_structure_and_raw_logit_shape() -> None:
    config = small_config()
    model = OmegaDecoderLM(config)
    token_ids = torch.tensor([[1, 4, 2], [3, 0, 7]], dtype=torch.int64)

    logits = model(token_ids)

    assert model.config is config
    assert isinstance(model.token_embedding, TokenEmbedding)
    assert isinstance(model.blocks, nn.ModuleList)
    assert len(model.blocks) == config.n_layers
    assert all(isinstance(block, TransformerBlock) for block in model.blocks)
    assert isinstance(model.final_norm, RMSNorm)
    assert model.final_norm.dim == config.d_model
    assert model.final_norm.eps == config.rms_norm_eps
    assert isinstance(model.lm_head, LMHead)
    assert isinstance(logits, Tensor)
    assert logits.shape == (2, 3, config.vocab_size)
    assert logits.dtype == model.token_embedding.weight.dtype


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_preserves_embedding_input_dtype_contract(dtype: torch.dtype) -> None:
    model = OmegaDecoderLM(small_config())
    token_ids = torch.tensor([[0, 3, 7]], dtype=dtype)

    logits = model(token_ids)

    assert logits.shape == (1, 3, model.config.vocab_size)


def test_token_validation_is_delegated_to_embedding() -> None:
    model = OmegaDecoderLM(small_config())

    with pytest.raises(ValueError, match="TokenEmbedding.*rank-2"):
        model(torch.zeros(2, 3, 1, dtype=torch.int64))

    with pytest.raises(ValueError, match="torch.int32 or torch.int64"):
        model(torch.zeros(2, 3, dtype=torch.float32))


def test_context_boundary_and_start_pos_validation() -> None:
    model = OmegaDecoderLM(small_config())
    token_ids = torch.tensor([[1, 2, 3]], dtype=torch.int64)

    logits = model(token_ids, start_pos=5)
    assert logits.shape == (1, 3, model.config.vocab_size)

    with pytest.raises(ValueError, match="context exceeds max_seq_len"):
        model(token_ids, start_pos=6)

    with pytest.raises(ValueError, match="non-negative"):
        model(token_ids, start_pos=-1)


@pytest.mark.parametrize("start_pos", [True, 1.5])
def test_non_integer_start_pos_rejected(start_pos: Any) -> None:
    model = OmegaDecoderLM(small_config())
    token_ids = torch.tensor([[1, 2]], dtype=torch.int64)

    with pytest.raises(TypeError, match="start_pos must be an integer"):
        model(token_ids, start_pos=start_pos)


def test_tied_weight_identity_traversal_and_mutation() -> None:
    model = OmegaDecoderLM(small_config(tie_word_embeddings=True))
    shared_weight = model.token_embedding.weight

    assert model.lm_head.weight is shared_weight
    assert sum(parameter is shared_weight for parameter in model.parameters()) == 1

    all_named_parameters = dict(
        model.named_parameters(remove_duplicate=False)
    )
    assert (
        all_named_parameters["token_embedding.embedding.weight"]
        is shared_weight
    )
    assert all_named_parameters["lm_head.projection.weight"] is shared_weight

    optimizer_style_parameters = list(model.parameters())
    assert sum(
        parameter is shared_weight
        for parameter in optimizer_style_parameters
    ) == 1

    with torch.no_grad():
        model.token_embedding.weight[0, 0] = 17.0
    assert model.lm_head.weight[0, 0].item() == 17.0

    with torch.no_grad():
        model.lm_head.weight[1, 1] = -23.0
    assert model.token_embedding.weight[1, 1].item() == -23.0


def test_untied_weights_are_distinct_and_mutate_independently() -> None:
    model = OmegaDecoderLM(small_config(tie_word_embeddings=False))
    embedding_weight = model.token_embedding.weight
    lm_head_weight = model.lm_head.weight
    lm_head_before = lm_head_weight.detach().clone()

    assert embedding_weight is not lm_head_weight
    assert sum(
        parameter is embedding_weight
        for parameter in model.parameters()
    ) == 1
    assert sum(
        parameter is lm_head_weight
        for parameter in model.parameters()
    ) == 1

    with torch.no_grad():
        embedding_weight[0, 0] = 31.0
    assert torch.equal(lm_head_weight, lm_head_before)


def test_default_unique_parameter_counts() -> None:
    tied_model = OmegaDecoderLM(OmegaConfig(tie_word_embeddings=True))
    untied_model = OmegaDecoderLM(OmegaConfig(tie_word_embeddings=False))

    tied_parameters = list(tied_model.parameters())
    untied_parameters = list(untied_model.parameters())
    tied_count = sum(parameter.numel() for parameter in tied_parameters)
    untied_count = sum(parameter.numel() for parameter in untied_parameters)

    assert len(tied_parameters) == 56
    assert len({id(parameter) for parameter in tied_parameters}) == 56
    assert tied_count == 9_899_264

    assert len(untied_parameters) == 57
    assert len({id(parameter) for parameter in untied_parameters}) == 57
    assert untied_count == 14_093_568
    assert untied_count - tied_count == 4_194_304


def test_model_policy_initializes_each_live_parameter_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    initializer_std = 0.123
    config = small_config(
        tie_word_embeddings=True,
        initializer_std=initializer_std,
    )
    residual_std = initializer_std / math.sqrt(2 * config.n_layers)
    normal_calls: list[tuple[int, float, float]] = []
    ones_calls: list[int] = []
    original_normal = nn.init.normal_
    original_ones = nn.init.ones_

    def recording_normal(
        tensor: Tensor,
        mean: float = 0.0,
        std: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        normal_calls.append((id(tensor), mean, std))
        return original_normal(
            tensor,
            mean=mean,
            std=std,
            generator=generator,
        )

    def recording_ones(tensor: Tensor) -> Tensor:
        ones_calls.append(id(tensor))
        return original_ones(tensor)

    monkeypatch.setattr(nn.init, "normal_", recording_normal)
    monkeypatch.setattr(nn.init, "ones_", recording_ones)

    model = OmegaDecoderLM(config)

    norm_ids = {
        id(module.weight)
        for module in model.modules()
        if isinstance(module, RMSNorm)
    }
    residual_ids = {
        id(projection.weight)
        for block in model.blocks
        for projection in (
            block.attention.out_proj,
            block.swiglu.down_proj,
        )
    }
    calls_by_id: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for parameter_id, mean, std in normal_calls:
        calls_by_id[parameter_id].append((mean, std))

    final_parameter_ids = {id(parameter) for parameter in model.parameters()}
    policy_initialized_ids: set[int] = set()

    for parameter in model.parameters():
        parameter_id = id(parameter)
        if parameter_id in norm_ids:
            assert ones_calls.count(parameter_id) == 1
            policy_initialized_ids.add(parameter_id)
            continue

        expected_std = (
            residual_std
            if parameter_id in residual_ids
            else initializer_std
        )
        matching_calls = [
            call
            for call in calls_by_id[parameter_id]
            if call == (0.0, expected_std)
        ]
        assert len(matching_calls) == 1
        policy_initialized_ids.add(parameter_id)

    assert policy_initialized_ids == final_parameter_ids
    shared_id = id(model.token_embedding.weight)
    assert calls_by_id[shared_id].count((0.0, initializer_std)) == 1
    assert model.lm_head.weight is model.token_embedding.weight


def test_same_seed_tied_and_untied_common_parameters_match() -> None:
    seed = 314159
    torch.manual_seed(seed)
    tied_model = OmegaDecoderLM(
        small_config(tie_word_embeddings=True)
    )
    torch.manual_seed(seed)
    untied_model = OmegaDecoderLM(
        small_config(tie_word_embeddings=False)
    )

    untied_parameters = dict(untied_model.named_parameters())
    for name, tied_parameter in tied_model.named_parameters():
        assert name in untied_parameters
        assert torch.equal(tied_parameter, untied_parameters[name]), name

    assert torch.equal(
        tied_model.token_embedding.weight,
        untied_model.token_embedding.weight,
    )


def test_same_seed_equivalent_tied_models_match_all_state_values() -> None:
    seed = 271828
    torch.manual_seed(seed)
    first = OmegaDecoderLM(small_config(tie_word_embeddings=True))
    torch.manual_seed(seed)
    second = OmegaDecoderLM(small_config(tie_word_embeddings=True))

    first_state = first.state_dict()
    second_state = second.state_dict()
    assert first_state.keys() == second_state.keys()
    for key in first_state:
        assert torch.equal(first_state[key], second_state[key]), key


def test_block_order_start_pos_and_final_norm_dataflow() -> None:
    config = small_config(n_layers=2)
    model = OmegaDecoderLM(config)
    events: list[str] = []
    positions: list[int] = []
    handles: list[torch.utils.hooks.RemovableHandle] = []

    for index, block in enumerate(model.blocks):
        def record_block(
            _module: nn.Module,
            _args: tuple[Tensor, ...],
            kwargs: dict[str, Any],
            *,
            block_index: int = index,
        ) -> None:
            events.append(f"block_{block_index}")
            positions.append(kwargs["start_pos"])

        handles.append(
            block.register_forward_pre_hook(record_block, with_kwargs=True)
        )

    def record_final_norm(
        _module: nn.Module,
        _args: tuple[Tensor, ...],
    ) -> None:
        events.append("final_norm")

    def record_lm_head(
        _module: nn.Module,
        _args: tuple[Tensor, ...],
    ) -> None:
        events.append("lm_head")

    handles.append(model.final_norm.register_forward_pre_hook(record_final_norm))
    handles.append(model.lm_head.register_forward_pre_hook(record_lm_head))

    try:
        model(torch.tensor([[1, 2, 3]], dtype=torch.int64), start_pos=4)
    finally:
        for handle in handles:
            handle.remove()

    assert events == ["block_0", "block_1", "final_norm", "lm_head"]
    assert positions == [4, 4]


def test_controlled_complete_model_matches_independent_reference() -> None:
    torch.manual_seed(42)
    model = OmegaDecoderLM(small_config()).eval()
    set_controlled_parameters(model)
    token_ids = torch.tensor(
        [[1, 4, 2, 8], [3, 0, 7, 5]],
        dtype=torch.int64,
    )
    start_pos = 2
    captured: dict[str, Tensor] = {}
    events: list[str] = []
    handles: list[torch.utils.hooks.RemovableHandle] = []

    def capture(name: str) -> Any:
        def hook(
            _module: nn.Module,
            _args: tuple[Tensor, ...],
            output: Tensor,
        ) -> None:
            events.append(name)
            captured[name] = output.detach().clone()

        return hook

    handles.append(
        model.token_embedding.register_forward_hook(capture("embedding"))
    )
    for index, block in enumerate(model.blocks):
        handles.append(block.register_forward_hook(capture(f"block_{index}")))
    handles.append(model.final_norm.register_forward_hook(capture("final_norm")))
    handles.append(model.lm_head.register_forward_hook(capture("lm_head")))

    try:
        actual_logits = model(token_ids, start_pos=start_pos)
    finally:
        for handle in handles:
            handle.remove()

    (
        expected_embedding,
        expected_blocks,
        expected_final_norm,
        expected_logits,
    ) = reference_model_with_trace(
        model,
        token_ids,
        start_pos=start_pos,
    )

    assert events == [
        "embedding",
        "block_0",
        "block_1",
        "final_norm",
        "lm_head",
    ]
    torch.testing.assert_close(
        captured["embedding"],
        expected_embedding,
        rtol=0.0,
        atol=0.0,
    )
    for index, expected_block in enumerate(expected_blocks):
        torch.testing.assert_close(
            captured[f"block_{index}"],
            expected_block,
            rtol=1e-5,
            atol=1e-6,
        )
    torch.testing.assert_close(
        captured["final_norm"],
        expected_final_norm,
        rtol=1e-5,
        atol=1e-6,
    )
    torch.testing.assert_close(
        captured["lm_head"],
        expected_logits,
        rtol=1e-5,
        atol=1e-6,
    )
    torch.testing.assert_close(
        actual_logits,
        expected_logits,
        rtol=1e-5,
        atol=1e-6,
    )
    assert not torch.equal(model.final_norm.weight, torch.ones_like(
        model.final_norm.weight
    ))


@pytest.mark.parametrize("tie_word_embeddings", [True, False])
def test_every_live_parameter_receives_finite_nonzero_gradient(
    tie_word_embeddings: bool,
) -> None:
    torch.manual_seed(101)
    model = OmegaDecoderLM(
        small_config(tie_word_embeddings=tie_word_embeddings)
    )
    token_ids = torch.tensor(
        [[1, 2, 1, 5], [3, 4, 7, 2]],
        dtype=torch.int64,
    )
    target = torch.randn(2, 4, model.config.vocab_size)

    logits = model(token_ids, start_pos=2)
    (logits * target).sum().backward()

    assert torch.isfinite(logits).all()
    assert_all_parameter_gradients(model)


def test_tied_gradient_equals_sum_of_untied_vocabulary_gradients() -> None:
    torch.manual_seed(123)
    tied_model = OmegaDecoderLM(
        small_config(tie_word_embeddings=True)
    ).double()
    untied_model = OmegaDecoderLM(
        small_config(tie_word_embeddings=False)
    ).double()
    untied_model.load_state_dict(tied_model.state_dict(), assign=False)
    token_ids = torch.tensor(
        [[1, 2, 1, 5], [3, 4, 7, 2]],
        dtype=torch.int64,
    )
    target = torch.randn(
        2,
        4,
        tied_model.config.vocab_size,
        dtype=torch.float64,
    )

    tied_logits = tied_model(token_ids, start_pos=2)
    untied_logits = untied_model(token_ids, start_pos=2)
    torch.testing.assert_close(
        tied_logits,
        untied_logits,
        rtol=0.0,
        atol=0.0,
    )

    (tied_logits * target).sum().backward()
    (untied_logits * target).sum().backward()

    tied_gradient = tied_model.token_embedding.weight.grad
    embedding_gradient = untied_model.token_embedding.weight.grad
    lm_head_gradient = untied_model.lm_head.weight.grad
    assert tied_gradient is not None
    assert embedding_gradient is not None
    assert lm_head_gradient is not None
    assert embedding_gradient.abs().sum() > 0
    assert lm_head_gradient.abs().sum() > 0
    torch.testing.assert_close(
        tied_gradient,
        embedding_gradient + lm_head_gradient,
        rtol=1e-10,
        atol=1e-12,
    )


def expected_state_keys(config: OmegaConfig) -> set[str]:
    """Return the complete model's logical persistent state keys."""

    keys = {"token_embedding.embedding.weight"}
    block_suffixes = (
        "attention_norm.weight",
        "attention.q_proj.weight",
        "attention.k_proj.weight",
        "attention.v_proj.weight",
        "attention.out_proj.weight",
        "ffn_norm.weight",
        "swiglu.gate_proj.weight",
        "swiglu.up_proj.weight",
        "swiglu.down_proj.weight",
    )
    for index in range(config.n_layers):
        keys.update(
            f"blocks.{index}.{suffix}"
            for suffix in block_suffixes
        )
    keys.update({"final_norm.weight", "lm_head.projection.weight"})
    return keys


def test_tied_state_dict_has_both_logical_vocabulary_keys() -> None:
    model = OmegaDecoderLM(small_config(tie_word_embeddings=True))
    state = model.state_dict()

    assert set(state) == expected_state_keys(model.config)
    assert "token_embedding.embedding.weight" in state
    assert "lm_head.projection.weight" in state
    assert state[
        "token_embedding.embedding.weight"
    ].untyped_storage().data_ptr() == state[
        "lm_head.projection.weight"
    ].untyped_storage().data_ptr()
    assert not any("cos_cached" in key or "sin_cached" in key for key in state)
    assert sum(value.numel() for value in state.values()) > sum(
        parameter.numel() for parameter in model.parameters()
    )


@pytest.mark.parametrize("tie_word_embeddings", [True, False])
def test_in_memory_state_dict_round_trip_preserves_alias_policy_and_logits(
    tie_word_embeddings: bool,
) -> None:
    config = small_config(tie_word_embeddings=tie_word_embeddings)
    torch.manual_seed(41)
    source = OmegaDecoderLM(config).eval()
    torch.manual_seed(99)
    target = OmegaDecoderLM(config).eval()
    token_ids = torch.tensor([[1, 4, 2, 8]], dtype=torch.int64)

    result = target.load_state_dict(source.state_dict(), assign=False)

    assert result.missing_keys == []
    assert result.unexpected_keys == []
    if tie_word_embeddings:
        assert target.lm_head.weight is target.token_embedding.weight
    else:
        assert target.lm_head.weight is not target.token_embedding.weight
        assert torch.equal(target.lm_head.weight, source.lm_head.weight)
        assert torch.equal(
            target.token_embedding.weight,
            source.token_embedding.weight,
        )
    torch.testing.assert_close(
        target(token_ids, start_pos=2),
        source(token_ids, start_pos=2),
        rtol=0.0,
        atol=0.0,
    )


def test_tied_identity_survives_cpu_dtype_conversion() -> None:
    model = OmegaDecoderLM(small_config(tie_word_embeddings=True))

    model.to(dtype=torch.float16)

    assert model.lm_head.weight is model.token_embedding.weight
    assert model.token_embedding.weight.dtype == torch.float16
    assert sum(
        parameter is model.token_embedding.weight
        for parameter in model.parameters()
    ) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_tied_identity_survives_cuda_device_and_dtype_conversions() -> None:
    model = OmegaDecoderLM(small_config(tie_word_embeddings=True))

    model.to("cuda")
    assert model.lm_head.weight is model.token_embedding.weight
    assert model.token_embedding.weight.device.type == "cuda"

    model.to(dtype=torch.float16)
    assert model.lm_head.weight is model.token_embedding.weight
    assert model.token_embedding.weight.dtype == torch.float16

    if torch.cuda.is_bf16_supported():
        model.to(dtype=torch.bfloat16)
        assert model.lm_head.weight is model.token_embedding.weight
        assert model.token_embedding.weight.dtype == torch.bfloat16


def test_zero_dropout_is_deterministic_in_train_and_eval() -> None:
    torch.manual_seed(42)
    model = OmegaDecoderLM(small_config()).float()
    token_ids = torch.tensor([[1, 4, 2, 8]], dtype=torch.int64)

    model.train()
    train_first = model(token_ids, start_pos=2)
    train_second = model(token_ids, start_pos=2)

    model.eval()
    eval_first = model(token_ids, start_pos=2)
    eval_second = model(token_ids, start_pos=2)

    assert torch.equal(train_first, train_second)
    assert torch.equal(eval_first, eval_second)
    assert torch.equal(train_first, eval_first)


def cuda_bf16_supported() -> bool:
    """Return whether this host supports CUDA BF16 operations."""

    return torch.cuda.is_available() and torch.cuda.is_bf16_supported()


def run_small_cuda_model(dtype: torch.dtype) -> None:
    """Check a small tied CUDA model forward, backward, and aliasing."""

    torch.manual_seed(42)
    device = torch.device("cuda")
    model = OmegaDecoderLM(small_config()).to(
        device=device,
        dtype=dtype,
    )
    token_ids = torch.tensor(
        [[1, 2, 1, 5], [3, 4, 7, 2]],
        device=device,
        dtype=torch.int64,
    )

    assert model.lm_head.weight is model.token_embedding.weight
    logits = model(token_ids, start_pos=2)
    assert logits.shape == (2, 4, model.config.vocab_size)
    assert logits.dtype == dtype
    assert logits.device == token_ids.device
    assert torch.isfinite(logits).all()

    target = torch.randn_like(logits)
    (logits.float() * target.float()).sum().backward()
    assert_all_parameter_gradients(model)
    assert model.lm_head.weight is model.token_embedding.weight


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_fp32_complete_model_forward_backward_and_tying() -> None:
    run_small_cuda_model(torch.float32)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_fp16_complete_model_forward_backward_and_tying() -> None:
    run_small_cuda_model(torch.float16)


@pytest.mark.skipif(not cuda_bf16_supported(), reason="CUDA BF16 unavailable")
def test_cuda_bf16_complete_model_forward_backward_and_tying() -> None:
    run_small_cuda_model(torch.bfloat16)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_default_model_cuda_fp16_smoke() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda")
    model = OmegaDecoderLM(OmegaConfig()).to(
        device=device,
        dtype=torch.float16,
    )
    token_ids = torch.tensor(
        [[1, 2, 3, 4]],
        device=device,
        dtype=torch.int64,
    )

    logits = model(token_ids)

    assert logits.shape == (1, 4, model.config.vocab_size)
    assert logits.dtype == torch.float16
    assert logits.device == token_ids.device
    assert torch.isfinite(logits).all()
    assert model.lm_head.weight is model.token_embedding.weight

    target = torch.randn_like(logits)
    (logits.float() * target.float()).sum().backward()

    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
    assert model.lm_head.weight is model.token_embedding.weight
