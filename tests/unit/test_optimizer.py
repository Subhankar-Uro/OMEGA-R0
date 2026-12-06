"""Tests for the OMEGA-R0-A AdamW construction policy."""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError
from typing import Any

import pytest
import torch
from torch import Tensor, nn

from omega.model.config import OmegaConfig
from omega.model.model import OmegaDecoderLM
from omega.training.optimizer import AdamWConfig, build_adamw
from omega.training.step import train_step


def small_config(*, tie_word_embeddings: bool = True) -> OmegaConfig:
    """Return a small valid configuration for optimizer integration tests."""

    return OmegaConfig(
        vocab_size=17,
        max_seq_len=12,
        d_model=16,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        ffn_hidden_size=32,
        dropout=0.0,
        tie_word_embeddings=tie_word_embeddings,
    )


def fixed_token_ids(*, device: torch.device | str = "cpu") -> Tensor:
    """Return a deterministic nontrivial next-token batch."""

    return torch.tensor(
        [
            [1, 5, 2, 8, 3, 13],
            [4, 7, 9, 6, 11, 10],
        ],
        device=device,
        dtype=torch.int64,
    )


def optimizer_parameters(optimizer: torch.optim.Optimizer) -> list[nn.Parameter]:
    """Flatten optimizer groups without changing their ordering."""

    return [
        parameter
        for group in optimizer.param_groups
        for parameter in group["params"]
    ]


def semantic_parameters(
    model: OmegaDecoderLM,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Return the specified semantic discoveries, including tied aliases."""

    decay = [model.token_embedding.weight]
    no_decay: list[nn.Parameter] = []

    for block in model.blocks:
        no_decay.extend(
            [
                block.attention_norm.weight,
                block.ffn_norm.weight,
            ]
        )
        decay.extend(
            [
                block.attention.q_proj.weight,
                block.attention.k_proj.weight,
                block.attention.v_proj.weight,
                block.attention.out_proj.weight,
                block.swiglu.gate_proj.weight,
                block.swiglu.up_proj.weight,
                block.swiglu.down_proj.weight,
            ]
        )

    no_decay.append(model.final_norm.weight)
    decay.append(model.lm_head.weight)
    return decay, no_decay


def unique_ids(parameters: list[nn.Parameter]) -> set[int]:
    """Return identity membership for a parameter collection."""

    return {id(parameter) for parameter in parameters}


def assert_group_policy(
    model: OmegaDecoderLM,
    optimizer: torch.optim.AdamW,
    *,
    weight_decay: float,
) -> None:
    """Require exact semantic coverage and native order within both groups."""

    semantic_decay, semantic_no_decay = semantic_parameters(model)
    decay_ids = unique_ids(semantic_decay)
    no_decay_ids = unique_ids(semantic_no_decay)
    expected_decay = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) in decay_ids
    ]
    expected_no_decay = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) in no_decay_ids
    ]
    expected_groups = []
    if expected_decay:
        expected_groups.append((expected_decay, weight_decay))
    if expected_no_decay:
        expected_groups.append((expected_no_decay, 0.0))

    assert len(optimizer.param_groups) == len(expected_groups)
    for group, (expected_parameters, expected_weight_decay) in zip(
        optimizer.param_groups,
        expected_groups,
        strict=True,
    ):
        assert group["params"] == expected_parameters
        assert group["weight_decay"] == expected_weight_decay

    grouped_parameters = optimizer_parameters(optimizer)
    grouped_ids = [id(parameter) for parameter in grouped_parameters]
    trainable_ids = {
        id(parameter)
        for parameter in model.parameters()
        if parameter.requires_grad
    }
    assert len(grouped_ids) == len(set(grouped_ids))
    assert set(grouped_ids) == trainable_ids


def test_adamw_config_requires_explicit_lr_and_has_provisional_defaults() -> None:
    with pytest.raises(TypeError, match="required positional argument: 'lr'"):
        AdamWConfig()  # type: ignore[call-arg]

    config = AdamWConfig(lr=3e-4)

    assert config.lr == 3e-4
    assert config.betas == (0.9, 0.95)
    assert config.eps == 1e-5
    assert config.weight_decay == 0.1
    assert not hasattr(config, "__dict__")
    with pytest.raises(FrozenInstanceError):
        config.lr = 1e-3  # type: ignore[misc]


@pytest.mark.parametrize(
    ("kwargs", "exception", "match"),
    [
        ({"lr": "1e-3"}, TypeError, "lr"),
        ({"lr": True}, TypeError, "lr"),
        ({"lr": 0.0}, ValueError, "lr"),
        ({"lr": -1e-3}, ValueError, "lr"),
        ({"lr": math.inf}, ValueError, "lr"),
        ({"lr": math.nan}, ValueError, "lr"),
        ({"lr": 1e-3, "betas": [0.9, 0.95]}, TypeError, "betas"),
        ({"lr": 1e-3, "betas": (0.9,)}, ValueError, "exactly two"),
        ({"lr": 1e-3, "betas": (0.9, 0.95, 0.99)}, ValueError, "exactly two"),
        ({"lr": 1e-3, "betas": (True, 0.95)}, TypeError, r"betas\[0\]"),
        ({"lr": 1e-3, "betas": (0.9, "0.95")}, TypeError, r"betas\[1\]"),
        ({"lr": 1e-3, "betas": (-0.1, 0.95)}, ValueError, r"betas\[0\]"),
        ({"lr": 1e-3, "betas": (0.9, 1.0)}, ValueError, r"betas\[1\]"),
        ({"lr": 1e-3, "betas": (math.nan, 0.95)}, ValueError, r"betas\[0\]"),
        ({"lr": 1e-3, "betas": (0.9, math.inf)}, ValueError, r"betas\[1\]"),
        ({"lr": 1e-3, "eps": "1e-5"}, TypeError, "eps"),
        ({"lr": 1e-3, "eps": False}, TypeError, "eps"),
        ({"lr": 1e-3, "eps": 0.0}, ValueError, "eps"),
        ({"lr": 1e-3, "eps": -1e-5}, ValueError, "eps"),
        ({"lr": 1e-3, "eps": math.inf}, ValueError, "eps"),
        ({"lr": 1e-3, "weight_decay": "0.1"}, TypeError, "weight_decay"),
        ({"lr": 1e-3, "weight_decay": True}, TypeError, "weight_decay"),
        ({"lr": 1e-3, "weight_decay": -0.1}, ValueError, "weight_decay"),
        ({"lr": 1e-3, "weight_decay": math.nan}, ValueError, "weight_decay"),
    ],
)
def test_adamw_config_rejects_invalid_values(
    kwargs: dict[str, Any],
    exception: type[Exception],
    match: str,
) -> None:
    with pytest.raises(exception, match=match):
        AdamWConfig(**kwargs)


def test_adamw_config_accepts_integer_numeric_values_and_boundary_betas() -> None:
    config = AdamWConfig(
        lr=1,
        betas=(0, 0.999),
        eps=1,
        weight_decay=0,
    )

    assert config == AdamWConfig(
        lr=1,
        betas=(0, 0.999),
        eps=1,
        weight_decay=0,
    )


def test_build_adamw_rejects_incorrect_argument_types() -> None:
    model = OmegaDecoderLM(small_config())
    config = AdamWConfig(lr=1e-3)

    with pytest.raises(TypeError, match="model must be an OmegaDecoderLM"):
        build_adamw(nn.Linear(2, 2), config)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="config must be an AdamWConfig"):
        build_adamw(model, object())  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("tie_word_embeddings", "decay_objects", "decay_elements", "total_objects", "total_elements"),
    [
        (True, 43, 9_895_936, 56, 9_899_264),
        (False, 44, 14_090_240, 57, 14_093_568),
    ],
)
def test_default_model_has_exact_parameter_regression_counts(
    tie_word_embeddings: bool,
    decay_objects: int,
    decay_elements: int,
    total_objects: int,
    total_elements: int,
) -> None:
    model = OmegaDecoderLM(
        OmegaConfig(tie_word_embeddings=tie_word_embeddings)
    )
    optimizer = build_adamw(model, AdamWConfig(lr=3e-4))
    decay = optimizer.param_groups[0]["params"]
    no_decay = optimizer.param_groups[1]["params"]

    assert len(decay) == decay_objects
    assert sum(parameter.numel() for parameter in decay) == decay_elements
    assert len(no_decay) == 13
    assert sum(parameter.numel() for parameter in no_decay) == 3_328
    assert len(decay) + len(no_decay) == total_objects
    assert sum(parameter.numel() for parameter in decay + no_decay) == total_elements
    assert_group_policy(model, optimizer, weight_decay=0.1)


@pytest.mark.parametrize("tie_word_embeddings", [True, False])
def test_matrix_and_rmsnorm_membership_is_exhaustive_and_ordered(
    tie_word_embeddings: bool,
) -> None:
    model = OmegaDecoderLM(
        OmegaConfig(tie_word_embeddings=tie_word_embeddings)
    )
    optimizer = build_adamw(
        model,
        AdamWConfig(
            lr=2e-4,
            betas=(0.8, 0.9),
            eps=2e-6,
            weight_decay=0.25,
        ),
    )
    decay = optimizer.param_groups[0]["params"]
    no_decay = optimizer.param_groups[1]["params"]
    semantic_decay, semantic_no_decay = semantic_parameters(model)

    assert unique_ids(decay) == unique_ids(semantic_decay)
    assert unique_ids(no_decay) == unique_ids(semantic_no_decay)
    assert len(no_decay) == 13
    assert all(
        sum(parameter is candidate for candidate in no_decay) == 1
        for parameter in semantic_no_decay
    )
    assert all(
        sum(parameter is candidate for candidate in decay) == 1
        for parameter in semantic_decay
    )
    assert sum(parameter is model.token_embedding.weight for parameter in decay) == 1
    assert sum(parameter is model.lm_head.weight for parameter in decay) == 1
    assert optimizer.param_groups[0]["lr"] == 2e-4
    assert optimizer.param_groups[0]["betas"] == (0.8, 0.9)
    assert optimizer.param_groups[0]["eps"] == 2e-6
    assert optimizer.param_groups[0]["weight_decay"] == 0.25
    assert optimizer.param_groups[1]["weight_decay"] == 0.0
    assert_group_policy(model, optimizer, weight_decay=0.25)


def test_tied_same_decay_alias_is_discovered_once_in_final_membership() -> None:
    model = OmegaDecoderLM(small_config(tie_word_embeddings=True))
    optimizer = build_adamw(model, AdamWConfig(lr=1e-3))
    shared = model.token_embedding.weight

    assert model.lm_head.weight is shared
    assert sum(parameter is shared for parameter in optimizer_parameters(optimizer)) == 1
    assert_group_policy(model, optimizer, weight_decay=0.1)


@pytest.mark.parametrize("configured_tie", [True, False])
def test_build_rejects_tie_configuration_identity_mismatch(
    configured_tie: bool,
) -> None:
    model = OmegaDecoderLM(
        small_config(tie_word_embeddings=configured_tie)
    )
    if configured_tie:
        model.lm_head.projection.weight = nn.Parameter(
            model.lm_head.weight.detach().clone()
        )
    else:
        model.lm_head.projection.weight = model.token_embedding.weight

    with pytest.raises(RuntimeError, match="tie_word_embeddings"):
        build_adamw(model, AdamWConfig(lr=1e-3))


def test_unknown_trainable_parameter_fails_complete_coverage() -> None:
    model = OmegaDecoderLM(small_config())
    model.register_parameter("unexpected_parameter", nn.Parameter(torch.ones(3)))

    with pytest.raises(RuntimeError, match="unknown trainable parameter"):
        build_adamw(model, AdamWConfig(lr=1e-3))


def test_conflicting_semantic_owner_classification_is_rejected() -> None:
    model = OmegaDecoderLM(small_config())
    conflicting = model.blocks[0].attention.q_proj.weight
    model.final_norm.weight = conflicting

    with pytest.raises(RuntimeError, match="classification overlap"):
        build_adamw(model, AdamWConfig(lr=1e-3))


def test_individually_frozen_decay_norm_and_tied_vocabulary_are_excluded() -> None:
    model = OmegaDecoderLM(small_config(tie_word_embeddings=True))
    frozen = [
        model.blocks[0].attention.q_proj.weight,
        model.blocks[0].attention_norm.weight,
        model.token_embedding.weight,
    ]
    for parameter in frozen:
        parameter.requires_grad_(False)

    optimizer = build_adamw(model, AdamWConfig(lr=1e-3))
    grouped = optimizer_parameters(optimizer)

    assert model.lm_head.weight is model.token_embedding.weight
    assert all(
        all(parameter is not candidate for candidate in grouped)
        for parameter in frozen
    )
    assert_group_policy(model, optimizer, weight_decay=0.1)


@pytest.mark.parametrize("frozen_category", ["decay", "no_decay"])
def test_selective_freezing_omits_the_empty_category(
    frozen_category: str,
) -> None:
    model = OmegaDecoderLM(small_config())
    decay, no_decay = semantic_parameters(model)
    selected = decay if frozen_category == "decay" else no_decay
    for parameter in selected:
        parameter.requires_grad_(False)

    optimizer = build_adamw(model, AdamWConfig(lr=1e-3, weight_decay=0.2))

    assert len(optimizer.param_groups) == 1
    expected_weight_decay = 0.0 if frozen_category == "decay" else 0.2
    assert optimizer.param_groups[0]["weight_decay"] == expected_weight_decay
    assert_group_policy(model, optimizer, weight_decay=0.2)


def test_all_frozen_model_raises_project_level_error() -> None:
    model = OmegaDecoderLM(small_config())
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    with pytest.raises(ValueError, match="at least one trainable OMEGA model parameter"):
        build_adamw(model, AdamWConfig(lr=1e-3))


def test_construction_is_non_mutating_rng_preserving_and_state_free() -> None:
    torch.manual_seed(400)
    model = OmegaDecoderLM(small_config())
    model.eval()
    parameters_before = list(model.parameters())
    identities_before = [id(parameter) for parameter in parameters_before]
    values_before = [parameter.detach().clone() for parameter in parameters_before]
    shared_before = model.token_embedding.weight
    rng_before = torch.random.get_rng_state().clone()

    optimizer = build_adamw(model, AdamWConfig(lr=1e-3))

    assert model.training is False
    assert [id(parameter) for parameter in model.parameters()] == identities_before
    for parameter, value_before in zip(
        model.parameters(),
        values_before,
        strict=True,
    ):
        assert torch.equal(parameter, value_before)
    assert model.token_embedding.weight is shared_before
    assert model.lm_head.weight is shared_before
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    assert len(optimizer.state) == 0


def test_sequential_construction_has_identical_order_and_group_structure() -> None:
    model = OmegaDecoderLM(small_config())
    config = AdamWConfig(lr=7e-4, weight_decay=0.3)

    optimizer1 = build_adamw(model, config)
    optimizer2 = build_adamw(model, config)

    assert [
        [id(parameter) for parameter in group["params"]]
        for group in optimizer1.param_groups
    ] == [
        [id(parameter) for parameter in group["params"]]
        for group in optimizer2.param_groups
    ]
    assert [group["weight_decay"] for group in optimizer1.param_groups] == [
        0.3,
        0.0,
    ]
    assert [group["weight_decay"] for group in optimizer2.param_groups] == [
        0.3,
        0.0,
    ]
    assert len(optimizer1.state) == 0
    assert len(optimizer2.state) == 0


def test_zero_gradients_apply_decay_only_to_matrix() -> None:
    model = OmegaDecoderLM(small_config())
    lr = 0.05
    weight_decay = 0.2
    optimizer = build_adamw(
        model,
        AdamWConfig(lr=lr, weight_decay=weight_decay),
    )
    matrix = model.blocks[0].attention.q_proj.weight
    norm = model.blocks[0].attention_norm.weight

    with torch.no_grad():
        matrix.fill_(2.0)
        norm.fill_(3.0)
    matrix_before = matrix.detach().clone()
    norm_before = norm.detach().clone()
    matrix.grad = torch.zeros_like(matrix)
    norm.grad = torch.zeros_like(norm)

    optimizer.step()

    expected_matrix = matrix_before * (1.0 - lr * weight_decay)
    assert torch.allclose(matrix, expected_matrix, rtol=1e-6, atol=1e-7)
    assert torch.equal(norm, norm_before)


def test_no_decay_rmsnorm_remains_optimizable() -> None:
    model = OmegaDecoderLM(small_config())
    optimizer = build_adamw(
        model,
        AdamWConfig(lr=0.05, weight_decay=0.2),
    )
    norm = model.blocks[0].attention_norm.weight
    with torch.no_grad():
        norm.fill_(3.0)
    norm_before = norm.detach().clone()
    norm.grad = torch.full_like(norm, 0.25)

    optimizer.step()

    assert not torch.equal(norm, norm_before)
    assert torch.isfinite(norm).all()
    assert norm in optimizer.state


def test_tied_train_step_updates_once_and_creates_one_shared_state() -> None:
    model = OmegaDecoderLM(small_config(tie_word_embeddings=True))
    optimizer = build_adamw(model, AdamWConfig(lr=1e-3))
    shared = model.token_embedding.weight
    before = shared.detach().clone()

    result = train_step(model, optimizer, fixed_token_ids())

    assert math.isfinite(result.loss)
    assert math.isfinite(result.grad_norm)
    assert result.grad_norm > 0.0
    assert not torch.equal(shared, before)
    assert torch.isfinite(shared).all()
    assert model.token_embedding.weight is shared
    assert model.lm_head.weight is shared
    assert sum(parameter is shared for parameter in optimizer_parameters(optimizer)) == 1
    assert sum(parameter is shared for parameter in optimizer.state) == 1
    assert shared in optimizer.state
    assert len(optimizer.state) == len(optimizer_parameters(optimizer))


def test_untied_train_step_creates_independent_vocabulary_states() -> None:
    model = OmegaDecoderLM(small_config(tie_word_embeddings=False))
    optimizer = build_adamw(model, AdamWConfig(lr=1e-3))
    embedding = model.token_embedding.weight
    head = model.lm_head.weight
    embedding_before = embedding.detach().clone()
    head_before = head.detach().clone()

    result = train_step(model, optimizer, fixed_token_ids())

    assert math.isfinite(result.loss)
    assert math.isfinite(result.grad_norm)
    assert embedding is not head
    assert embedding in optimizer.state
    assert head in optimizer.state
    assert optimizer.state[embedding] is not optimizer.state[head]
    assert optimizer.state[embedding]["exp_avg"] is not optimizer.state[head]["exp_avg"]
    assert not torch.equal(embedding, embedding_before)
    assert not torch.equal(head, head_before)


def test_state_dict_round_trip_restores_groups_and_moments() -> None:
    config = small_config(tie_word_embeddings=True)
    adamw_config = AdamWConfig(
        lr=6e-4,
        betas=(0.85, 0.97),
        eps=3e-6,
        weight_decay=0.12,
    )
    model = OmegaDecoderLM(config)
    optimizer = build_adamw(model, adamw_config)
    train_step(model, optimizer, fixed_token_ids())
    state = optimizer.state_dict()

    model2 = OmegaDecoderLM(config)
    optimizer2 = build_adamw(
        model2,
        AdamWConfig(lr=1e-2, weight_decay=0.0),
    )
    optimizer2.load_state_dict(state)

    assert len(optimizer2.param_groups) == len(optimizer.param_groups) == 2
    assert [group["weight_decay"] for group in optimizer2.param_groups] == [
        0.12,
        0.0,
    ]
    assert [group["lr"] for group in optimizer2.param_groups] == [6e-4, 6e-4]
    assert [group["betas"] for group in optimizer2.param_groups] == [
        (0.85, 0.97),
        (0.85, 0.97),
    ]
    assert [group["eps"] for group in optimizer2.param_groups] == [3e-6, 3e-6]
    assert len(optimizer2.state) == len(optimizer.state)
    original_state = optimizer.state[model.token_embedding.weight]
    restored_state = optimizer2.state[model2.token_embedding.weight]
    assert torch.equal(restored_state["exp_avg"], original_state["exp_avg"])
    assert torch.equal(restored_state["exp_avg_sq"], original_state["exp_avg_sq"])
    assert torch.equal(restored_state["step"], original_state["step"])
    assert_group_policy(model2, optimizer2, weight_decay=0.12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_fp32_grouped_adamw_train_step() -> None:
    device = torch.device("cuda")
    model = OmegaDecoderLM(small_config()).to(device=device, dtype=torch.float32)
    optimizer = build_adamw(model, AdamWConfig(lr=1e-3))
    shared = model.token_embedding.weight
    before = shared.detach().clone()

    result = train_step(model, optimizer, fixed_token_ids(device=device))

    assert math.isfinite(result.loss)
    assert math.isfinite(result.grad_norm)
    assert result.grad_norm > 0.0
    assert len(optimizer.param_groups) == 2
    assert not torch.equal(shared, before)
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
    assert model.token_embedding.weight is shared
    assert model.lm_head.weight is shared
    assert shared in optimizer.state
    state = optimizer.state[shared]
    assert state["exp_avg"].device.type == "cuda"
    assert state["exp_avg"].dtype == torch.float32
    assert state["exp_avg_sq"].device.type == "cuda"
    assert state["exp_avg_sq"].dtype == torch.float32
