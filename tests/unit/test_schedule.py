"""Tests for the OMEGA-R0-A prediction-token LR schedule."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from dataclasses import FrozenInstanceError
from itertools import pairwise
from typing import Any

import pytest
import torch
from torch import Tensor, nn

from omega.model.config import OmegaConfig
from omega.model.model import OmegaDecoderLM
from omega.training.batch import TrainingBatch
from omega.training.optimizer import AdamWConfig, build_adamw
from omega.training.schedule import (
    LRScheduleConfig,
    TokenLRScheduler,
    lr_multiplier_at_tokens,
)
from omega.training.step import train_step


def small_config() -> OmegaConfig:
    """Return a small deterministic model configuration."""

    return OmegaConfig(
        vocab_size=32,
        max_seq_len=8,
        d_model=16,
        n_layers=1,
        n_heads=4,
        n_kv_heads=2,
        ffn_hidden_size=32,
        dropout=0.0,
        tie_word_embeddings=True,
    )


def fixed_batch() -> TrainingBatch:
    """Return a valid batch with eight supervised prediction targets."""

    return TrainingBatch(
        torch.tensor(
            [
                [1, 5, 2, 8, 3],
                [4, 7, 9, 6, 11],
            ],
            dtype=torch.int64,
        )
    )


def clone_parameters(model: nn.Module) -> tuple[Tensor, ...]:
    """Clone model parameters without autograd history."""

    return tuple(parameter.detach().clone() for parameter in model.parameters())


def assert_parameters_equal(
    model: nn.Module,
    expected: tuple[Tensor, ...],
) -> None:
    """Assert exact model-parameter equality."""

    for parameter, saved in zip(model.parameters(), expected, strict=True):
        assert torch.equal(parameter, saved)


def assert_nested_equal(actual: object, expected: object) -> None:
    """Compare nested optimizer state while handling tensors exactly."""

    if isinstance(expected, Tensor):
        assert isinstance(actual, Tensor)
        assert torch.equal(actual, expected)
    elif isinstance(expected, dict):
        assert isinstance(actual, dict)
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_nested_equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert isinstance(actual, type(expected))
        assert len(actual) == len(expected)
        for actual_item, expected_item in zip(actual, expected, strict=True):
            assert_nested_equal(actual_item, expected_item)
    else:
        assert actual == expected


def group_parameter_signature(
    optimizer: torch.optim.Optimizer,
) -> tuple[tuple[int, ...], ...]:
    """Return ordered parameter identities for every optimizer group."""

    return tuple(
        tuple(id(parameter) for parameter in group["params"])
        for group in optimizer.param_groups
    )


def test_config_requires_explicit_token_budgets_and_is_frozen() -> None:
    with pytest.raises(TypeError, match="required positional argument"):
        LRScheduleConfig()  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="required positional argument"):
        LRScheduleConfig(100)  # type: ignore[call-arg]

    config = LRScheduleConfig(
        warmup_prediction_tokens=100,
        total_prediction_tokens=1000,
    )

    assert config.warmup_prediction_tokens == 100
    assert config.total_prediction_tokens == 1000
    assert config.min_lr_ratio == 0.1
    assert not hasattr(config, "__dict__")
    with pytest.raises(FrozenInstanceError):
        config.min_lr_ratio = 0.2  # type: ignore[misc]


@pytest.mark.parametrize(
    ("kwargs", "exception", "match"),
    [
        (
            {
                "warmup_prediction_tokens": True,
                "total_prediction_tokens": 100,
            },
            TypeError,
            "warmup_prediction_tokens",
        ),
        (
            {
                "warmup_prediction_tokens": 1.0,
                "total_prediction_tokens": 100,
            },
            TypeError,
            "warmup_prediction_tokens",
        ),
        (
            {
                "warmup_prediction_tokens": -1,
                "total_prediction_tokens": 100,
            },
            ValueError,
            "warmup_prediction_tokens",
        ),
        (
            {
                "warmup_prediction_tokens": 0,
                "total_prediction_tokens": False,
            },
            TypeError,
            "total_prediction_tokens",
        ),
        (
            {
                "warmup_prediction_tokens": 0,
                "total_prediction_tokens": 100.0,
            },
            TypeError,
            "total_prediction_tokens",
        ),
        (
            {
                "warmup_prediction_tokens": 0,
                "total_prediction_tokens": 0,
            },
            ValueError,
            "total_prediction_tokens",
        ),
        (
            {
                "warmup_prediction_tokens": 0,
                "total_prediction_tokens": -1,
            },
            ValueError,
            "total_prediction_tokens",
        ),
        (
            {
                "warmup_prediction_tokens": 100,
                "total_prediction_tokens": 100,
            },
            ValueError,
            "less than",
        ),
        (
            {
                "warmup_prediction_tokens": 101,
                "total_prediction_tokens": 100,
            },
            ValueError,
            "less than",
        ),
        (
            {
                "warmup_prediction_tokens": 0,
                "total_prediction_tokens": 100,
                "min_lr_ratio": True,
            },
            TypeError,
            "min_lr_ratio",
        ),
        (
            {
                "warmup_prediction_tokens": 0,
                "total_prediction_tokens": 100,
                "min_lr_ratio": "0.1",
            },
            TypeError,
            "min_lr_ratio",
        ),
        (
            {
                "warmup_prediction_tokens": 0,
                "total_prediction_tokens": 100,
                "min_lr_ratio": -0.1,
            },
            ValueError,
            "min_lr_ratio",
        ),
        (
            {
                "warmup_prediction_tokens": 0,
                "total_prediction_tokens": 100,
                "min_lr_ratio": 1.1,
            },
            ValueError,
            "min_lr_ratio",
        ),
        (
            {
                "warmup_prediction_tokens": 0,
                "total_prediction_tokens": 100,
                "min_lr_ratio": math.inf,
            },
            ValueError,
            "min_lr_ratio",
        ),
        (
            {
                "warmup_prediction_tokens": 0,
                "total_prediction_tokens": 100,
                "min_lr_ratio": math.nan,
            },
            ValueError,
            "min_lr_ratio",
        ),
    ],
)
def test_config_rejects_invalid_values(
    kwargs: dict[str, Any],
    exception: type[Exception],
    match: str,
) -> None:
    with pytest.raises(exception, match=match):
        LRScheduleConfig(**kwargs)


def test_config_accepts_zero_warmup_and_ratio_boundaries() -> None:
    assert LRScheduleConfig(0, 1, 0).min_lr_ratio == 0
    assert LRScheduleConfig(0, 1, 1).min_lr_ratio == 1


@pytest.mark.parametrize(
    ("progress", "exception"),
    [
        (True, TypeError),
        (False, TypeError),
        (1.0, TypeError),
        ("1", TypeError),
        (-1, ValueError),
    ],
)
def test_multiplier_rejects_invalid_progress(
    progress: object,
    exception: type[Exception],
) -> None:
    config = LRScheduleConfig(10, 100)

    with pytest.raises(exception, match="trained_prediction_tokens"):
        lr_multiplier_at_tokens(progress, config)  # type: ignore[arg-type]


def test_multiplier_rejects_incorrect_config_type() -> None:
    with pytest.raises(TypeError, match="LRScheduleConfig"):
        lr_multiplier_at_tokens(0, object())  # type: ignore[arg-type]


def test_independent_reference_boundaries() -> None:
    config = LRScheduleConfig(100, 1000, 0.1)
    independently_calculated = {
        0: 0.0,
        25: 0.25,
        50: 0.5,
        100: 1.0,
        550: 0.55,
        1000: 0.1,
        1250: 0.1,
    }

    for progress, expected in independently_calculated.items():
        assert lr_multiplier_at_tokens(progress, config) == pytest.approx(
            expected,
            rel=1e-14,
            abs=1e-14,
        )


def test_zero_warmup_starts_at_peak_and_decays_immediately() -> None:
    config = LRScheduleConfig(0, 100, 0.1)
    quarter_expected = 0.1 + 0.45 * (1.0 + math.cos(math.pi / 4.0))

    assert lr_multiplier_at_tokens(0, config) == 1.0
    assert lr_multiplier_at_tokens(25, config) == pytest.approx(
        quarter_expected
    )
    assert lr_multiplier_at_tokens(100, config) == 0.1


@pytest.mark.parametrize("min_ratio", [0.0, 1.0])
def test_minimum_ratio_boundaries(min_ratio: float) -> None:
    config = LRScheduleConfig(10, 100, min_ratio)

    assert lr_multiplier_at_tokens(10, config) == 1.0
    assert lr_multiplier_at_tokens(100, config) == min_ratio
    assert lr_multiplier_at_tokens(10_000, config) == min_ratio

    if min_ratio == 0.0:
        assert 0.0 < lr_multiplier_at_tokens(99, config) < 1.0
    else:
        assert lr_multiplier_at_tokens(50, config) == 1.0


def test_schedule_is_monotonic_non_negative_and_continuous() -> None:
    warmup = 100
    total = 1000
    min_ratio = 0.1
    config = LRScheduleConfig(warmup, total, min_ratio)
    values = [
        lr_multiplier_at_tokens(progress, config)
        for progress in range(total + 201)
    ]

    assert all(value >= 0.0 for value in values)
    assert all(
        left <= right
        for left, right in pairwise(values[: warmup + 1])
    )
    assert all(
        left >= right
        for left, right in pairwise(values[warmup : total + 1])
    )
    assert values[warmup] == 1.0
    assert values[total] == min_ratio
    assert all(value == min_ratio for value in values[total:])

    warmup_endpoint = warmup / warmup
    cosine_start = min_ratio + 0.5 * (1.0 - min_ratio) * (
        1.0 + math.cos(0.0)
    )
    cosine_endpoint = min_ratio + 0.5 * (1.0 - min_ratio) * (
        1.0 + math.cos(math.pi)
    )
    assert warmup_endpoint == cosine_start == values[warmup]
    assert cosine_endpoint == pytest.approx(values[total], abs=1e-16)


def make_two_group_optimizer() -> tuple[
    torch.optim.AdamW,
    nn.Parameter,
    nn.Parameter,
]:
    """Build two groups with distinct base LRs and optimizer settings."""

    first = nn.Parameter(torch.tensor([1.0, -2.0]))
    second = nn.Parameter(torch.tensor([3.0, -4.0]))
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [first],
                "lr": 1.0,
                "weight_decay": 0.25,
            },
            {
                "params": [second],
                "lr": 0.25,
                "weight_decay": 0.0,
            },
        ],
        betas=(0.8, 0.9),
        eps=2e-6,
    )
    return optimizer, first, second


def test_constructor_validates_types_group_count_progress_and_group_lrs() -> None:
    config = LRScheduleConfig(10, 100)
    parameter = nn.Parameter(torch.ones(1))
    optimizer = torch.optim.SGD([parameter], lr=0.1)

    with pytest.raises(TypeError, match="torch.optim.Optimizer"):
        TokenLRScheduler(object(), config)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="LRScheduleConfig"):
        TokenLRScheduler(optimizer, object())  # type: ignore[arg-type]

    for invalid in (True, 1.0, "1"):
        with pytest.raises(TypeError, match="trained_prediction_tokens"):
            TokenLRScheduler(
                optimizer,
                config,
                trained_prediction_tokens=invalid,  # type: ignore[arg-type]
            )
    with pytest.raises(ValueError, match="trained_prediction_tokens"):
        TokenLRScheduler(optimizer, config, trained_prediction_tokens=-1)

    empty_optimizer = torch.optim.SGD([parameter], lr=0.1)
    empty_optimizer.param_groups.clear()
    with pytest.raises(ValueError, match="at least one"):
        TokenLRScheduler(empty_optimizer, config)


@pytest.mark.parametrize(
    ("learning_rate", "exception"),
    [
        (True, TypeError),
        ("0.1", TypeError),
        (torch.tensor(0.1), TypeError),
        (-0.1, ValueError),
        (math.inf, ValueError),
        (math.nan, ValueError),
    ],
)
def test_constructor_rejects_invalid_group_learning_rates(
    learning_rate: object,
    exception: type[Exception],
) -> None:
    parameter = nn.Parameter(torch.ones(1))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    optimizer.param_groups[0]["lr"] = learning_rate

    with pytest.raises(exception, match=r"param_groups\[0\].*lr"):
        TokenLRScheduler(optimizer, LRScheduleConfig(10, 100))


def test_constructor_applies_durable_coordinate_and_exposes_idle_state() -> None:
    optimizer, _, _ = make_two_group_optimizer()
    config = LRScheduleConfig(100, 1000, 0.1)

    scheduler = TokenLRScheduler(optimizer, config)

    assert scheduler.trained_prediction_tokens == 0
    assert scheduler.pending_prediction_count is None
    assert scheduler.scheduled_prediction_tokens == 0
    assert scheduler.lr_multiplier == 0.0
    assert scheduler.base_learning_rates == (1.0, 0.25)
    assert scheduler.learning_rates == (0.0, 0.0)
    assert tuple(group["lr"] for group in optimizer.param_groups) == (0.0, 0.0)


def test_zero_warmup_constructor_keeps_base_learning_rates() -> None:
    optimizer, _, _ = make_two_group_optimizer()

    scheduler = TokenLRScheduler(
        optimizer,
        LRScheduleConfig(0, 100, 0.1),
    )

    assert scheduler.lr_multiplier == 1.0
    assert scheduler.learning_rates == scheduler.base_learning_rates


def test_prepare_uses_endpoint_and_commit_makes_progress_durable() -> None:
    optimizer, _, _ = make_two_group_optimizer()
    config = LRScheduleConfig(100, 1000, 0.1)
    scheduler = TokenLRScheduler(optimizer, config)

    scheduler.prepare_update(25)

    assert scheduler.trained_prediction_tokens == 0
    assert scheduler.pending_prediction_count == 25
    assert scheduler.scheduled_prediction_tokens == 25
    assert scheduler.lr_multiplier == 0.25
    assert scheduler.learning_rates == (0.25, 0.0625)

    scheduler.commit_update()

    assert scheduler.trained_prediction_tokens == 25
    assert scheduler.pending_prediction_count is None
    assert scheduler.scheduled_prediction_tokens == 25
    assert scheduler.lr_multiplier == 0.25
    assert scheduler.learning_rates == (0.25, 0.0625)


def test_cancel_restores_durable_coordinate_and_scheduler_is_reusable() -> None:
    optimizer, _, _ = make_two_group_optimizer()
    config = LRScheduleConfig(100, 1000, 0.1)
    scheduler = TokenLRScheduler(
        optimizer,
        config,
        trained_prediction_tokens=20,
    )

    scheduler.prepare_update(30)
    assert scheduler.learning_rates == (0.5, 0.125)

    scheduler.cancel_update()

    assert scheduler.trained_prediction_tokens == 20
    assert scheduler.pending_prediction_count is None
    assert scheduler.scheduled_prediction_tokens == 20
    assert scheduler.lr_multiplier == 0.2
    assert scheduler.learning_rates == (0.2, 0.05)

    scheduler.prepare_update(5)
    scheduler.commit_update()
    assert scheduler.trained_prediction_tokens == 25


@pytest.mark.parametrize(
    ("prediction_count", "exception"),
    [
        (True, TypeError),
        (False, TypeError),
        (1.0, TypeError),
        ("1", TypeError),
        (0, ValueError),
        (-1, ValueError),
    ],
)
def test_prepare_rejects_invalid_prediction_count(
    prediction_count: object,
    exception: type[Exception],
) -> None:
    optimizer, _, _ = make_two_group_optimizer()
    scheduler = TokenLRScheduler(optimizer, LRScheduleConfig(10, 100))

    with pytest.raises(exception, match="prediction_count"):
        scheduler.prepare_update(prediction_count)  # type: ignore[arg-type]

    assert scheduler.pending_prediction_count is None
    assert scheduler.trained_prediction_tokens == 0


def test_state_machine_rejects_invalid_transitions() -> None:
    optimizer, _, _ = make_two_group_optimizer()
    scheduler = TokenLRScheduler(optimizer, LRScheduleConfig(10, 100))

    with pytest.raises(RuntimeError, match="no update is pending"):
        scheduler.commit_update()
    with pytest.raises(RuntimeError, match="no update is pending"):
        scheduler.cancel_update()

    scheduler.prepare_update(5)
    with pytest.raises(RuntimeError, match="another update is pending"):
        scheduler.prepare_update(5)

    assert scheduler.pending_prediction_count == 5
    assert scheduler.trained_prediction_tokens == 0


def test_multiple_groups_preserve_base_ratio_and_non_lr_settings() -> None:
    optimizer, _, _ = make_two_group_optimizer()
    optimizer_identity = id(optimizer)
    parameter_signature = group_parameter_signature(optimizer)
    non_lr_settings = [
        (
            group["weight_decay"],
            group["betas"],
            group["eps"],
        )
        for group in optimizer.param_groups
    ]
    scheduler = TokenLRScheduler(optimizer, LRScheduleConfig(100, 1000))

    scheduler.prepare_update(40)

    assert id(optimizer) == optimizer_identity
    assert scheduler.learning_rates == (0.4, 0.1)
    assert scheduler.learning_rates[0] / scheduler.learning_rates[1] == 4.0
    assert group_parameter_signature(optimizer) == parameter_signature
    assert [
        (
            group["weight_decay"],
            group["betas"],
            group["eps"],
        )
        for group in optimizer.param_groups
    ] == non_lr_settings


def test_equivalent_endpoint_partitions_reach_identical_lr() -> None:
    config = LRScheduleConfig(100, 1000, 0.1)
    first_optimizer, _, _ = make_two_group_optimizer()
    second_optimizer, _, _ = make_two_group_optimizer()
    small_batches = TokenLRScheduler(first_optimizer, config)
    large_batches = TokenLRScheduler(second_optimizer, config)

    for prediction_count in (25, 25, 25, 25):
        small_batches.prepare_update(prediction_count)
        small_batches.commit_update()
    for prediction_count in (50, 50):
        large_batches.prepare_update(prediction_count)
        large_batches.commit_update()

    assert small_batches.trained_prediction_tokens == 100
    assert large_batches.trained_prediction_tokens == 100
    assert small_batches.lr_multiplier == large_batches.lr_multiplier == 1.0
    assert small_batches.learning_rates == large_batches.learning_rates


def test_completion_is_clamped_without_restart_or_increase() -> None:
    optimizer, _, _ = make_two_group_optimizer()
    scheduler = TokenLRScheduler(
        optimizer,
        LRScheduleConfig(10, 100, 0.1),
        trained_prediction_tokens=100,
    )

    assert scheduler.learning_rates == pytest.approx((0.1, 0.025))
    for prediction_count in (1, 100, 10_000):
        scheduler.prepare_update(prediction_count)
        assert scheduler.lr_multiplier == 0.1
        assert scheduler.learning_rates == pytest.approx((0.1, 0.025))
        scheduler.commit_update()


def test_schedule_only_operations_do_not_consume_rng_or_mutate_parameters() -> None:
    optimizer, first, second = make_two_group_optimizer()
    parameters_before = (first.detach().clone(), second.detach().clone())
    optimizer_state_before = copy.deepcopy(optimizer.state_dict())
    rng_before = torch.random.get_rng_state().clone()
    scheduler = TokenLRScheduler(optimizer, LRScheduleConfig(10, 100))

    scheduler.prepare_update(5)
    scheduler.cancel_update()
    state = scheduler.state_dict()
    scheduler.load_state_dict(state)

    assert torch.equal(torch.random.get_rng_state(), rng_before)
    assert torch.equal(first, parameters_before[0])
    assert torch.equal(second, parameters_before[1])
    assert optimizer.state == {}
    optimizer_state_after = optimizer.state_dict()
    assert optimizer_state_after["state"] == optimizer_state_before["state"]
    assert group_parameter_signature(optimizer) == (
        (id(first),),
        (id(second),),
    )


def _new_group_optimizer() -> tuple[torch.optim.SGD, list[nn.Parameter]]:
    parameters = [
        nn.Parameter(torch.tensor([float(index)]))
        for index in range(1, 4)
    ]
    optimizer = torch.optim.SGD(
        [
            {"params": parameters[:2], "lr": 0.1},
            {"params": parameters[2:], "lr": 0.2},
        ]
    )
    return optimizer, parameters


@pytest.mark.parametrize(
    "mutation",
    [
        lambda optimizer, parameters: optimizer.param_groups.append(
            {"params": [parameters[0]], "lr": 0.1}
        ),
        lambda optimizer, parameters: optimizer.param_groups.pop(),
        lambda optimizer, parameters: optimizer.param_groups.reverse(),
        lambda optimizer, parameters: optimizer.param_groups[0]["params"].reverse(),
        lambda optimizer, parameters: optimizer.param_groups[0]["params"].__setitem__(
            0,
            nn.Parameter(torch.tensor([9.0])),
        ),
    ],
    ids=[
        "added-group",
        "removed-group",
        "reordered-groups",
        "reordered-parameters",
        "replaced-parameter",
    ],
)
def test_group_structure_changes_are_rejected(
    mutation: Callable[[torch.optim.Optimizer, list[nn.Parameter]], object],
) -> None:
    optimizer, parameters = _new_group_optimizer()
    scheduler = TokenLRScheduler(optimizer, LRScheduleConfig(10, 100))

    mutation(optimizer, parameters)

    with pytest.raises(RuntimeError, match="parameter-group structure changed"):
        scheduler.prepare_update(1)


def test_replacing_group_dictionary_with_same_parameters_is_compatible() -> None:
    optimizer, _ = _new_group_optimizer()
    scheduler = TokenLRScheduler(optimizer, LRScheduleConfig(10, 100))
    original_group_id = id(optimizer.param_groups[0])

    optimizer.param_groups[0] = dict(optimizer.param_groups[0])
    scheduler.prepare_update(5)
    scheduler.commit_update()

    assert id(optimizer.param_groups[0]) != original_group_id
    assert scheduler.trained_prediction_tokens == 5


def test_training_batch_and_real_train_step_advance_exact_prediction_counts() -> None:
    torch.manual_seed(801)
    model = OmegaDecoderLM(small_config())
    optimizer = build_adamw(model, AdamWConfig(lr=1e-3))
    optimizer_identity = id(optimizer)
    batch = fixed_batch()
    assert batch.prediction_count == batch.batch_size * (batch.block_length - 1)
    assert batch.prediction_count == 8
    assert batch.raw_token_count == 10
    scheduler = TokenLRScheduler(
        optimizer,
        LRScheduleConfig(16, 64, 0.1),
    )
    shared_weight = model.token_embedding.weight
    parameters_before = clone_parameters(model)
    group_signature = group_parameter_signature(optimizer)
    group_weight_decays = tuple(
        group["weight_decay"] for group in optimizer.param_groups
    )

    scheduler.prepare_update(batch.prediction_count)
    assert scheduler.lr_multiplier == 0.5
    assert scheduler.learning_rates == pytest.approx((5e-4, 5e-4))
    first_result = train_step(model, optimizer, batch.token_ids)
    scheduler.commit_update()

    representative = shared_weight
    first_state = optimizer.state[representative]
    first_state_identity = id(first_state)
    first_exp_avg_identity = id(first_state["exp_avg"])
    first_step = float(first_state["step"].item())
    after_first = clone_parameters(model)

    scheduler.prepare_update(batch.prediction_count)
    assert scheduler.scheduled_prediction_tokens == 16
    assert scheduler.lr_multiplier == 1.0
    assert scheduler.learning_rates == pytest.approx((1e-3, 1e-3))
    second_result = train_step(model, optimizer, batch.token_ids)
    scheduler.commit_update()

    second_state = optimizer.state[representative]
    assert math.isfinite(first_result.loss)
    assert math.isfinite(second_result.loss)
    assert scheduler.trained_prediction_tokens == 2 * batch.prediction_count
    assert scheduler.trained_prediction_tokens == 16
    assert id(optimizer) == optimizer_identity
    assert id(second_state) == first_state_identity
    assert id(second_state["exp_avg"]) == first_exp_avg_identity
    assert float(second_state["step"].item()) == first_step + 1.0
    assert first_step == 1.0
    assert any(
        not torch.equal(parameter, saved)
        for parameter, saved in zip(
            model.parameters(),
            parameters_before,
            strict=True,
        )
    )
    assert any(
        not torch.equal(parameter, saved)
        for parameter, saved in zip(
            model.parameters(),
            after_first,
            strict=True,
        )
    )
    assert group_parameter_signature(optimizer) == group_signature
    assert tuple(
        group["weight_decay"] for group in optimizer.param_groups
    ) == group_weight_decays
    assert model.token_embedding.weight is shared_weight
    assert model.lm_head.weight is shared_weight


def test_failed_train_step_can_cancel_without_progress_or_optimizer_mutation() -> None:
    torch.manual_seed(802)
    model = OmegaDecoderLM(small_config())
    optimizer = build_adamw(model, AdamWConfig(lr=1e-3))
    batch = fixed_batch()
    scheduler = TokenLRScheduler(
        optimizer,
        LRScheduleConfig(16, 64, 0.1),
    )

    scheduler.prepare_update(batch.prediction_count)
    train_step(model, optimizer, batch.token_ids)
    scheduler.commit_update()
    durable_tokens = scheduler.trained_prediction_tokens
    durable_learning_rates = scheduler.learning_rates
    parameters_before = clone_parameters(model)
    optimizer_state_before = copy.deepcopy(optimizer.state_dict())

    scheduler.prepare_update(batch.prediction_count)
    with pytest.raises(ValueError, match="rank-2"):
        train_step(
            model,
            optimizer,
            torch.tensor([1, 2, 3], dtype=torch.int64),
        )
    scheduler.cancel_update()

    assert scheduler.trained_prediction_tokens == durable_tokens
    assert scheduler.pending_prediction_count is None
    assert scheduler.scheduled_prediction_tokens == durable_tokens
    assert scheduler.learning_rates == durable_learning_rates
    assert_parameters_equal(model, parameters_before)
    assert_nested_equal(optimizer.state_dict(), optimizer_state_before)

    scheduler.prepare_update(1)
    scheduler.cancel_update()
    assert scheduler.trained_prediction_tokens == durable_tokens


def test_state_dict_is_minimal_independent_and_idle_only() -> None:
    optimizer, _, _ = make_two_group_optimizer()
    scheduler = TokenLRScheduler(
        optimizer,
        LRScheduleConfig(10, 100),
        trained_prediction_tokens=7,
    )

    state = scheduler.state_dict()

    assert state == {"trained_prediction_tokens": 7}
    assert list(state) == ["trained_prediction_tokens"]
    state["trained_prediction_tokens"] = 9
    assert scheduler.trained_prediction_tokens == 7

    scheduler.prepare_update(1)
    with pytest.raises(RuntimeError, match="while an update is pending"):
        scheduler.state_dict()
    with pytest.raises(RuntimeError, match="while an update is pending"):
        scheduler.load_state_dict({"trained_prediction_tokens": 0})


@pytest.mark.parametrize(
    ("state", "exception", "match"),
    [
        (None, TypeError, "mapping"),
        ([], TypeError, "mapping"),
        ({}, ValueError, "exactly"),
        ({"trained_prediction_tokens": 1, "extra": 2}, ValueError, "exactly"),
        ({"wrong": 1}, ValueError, "exactly"),
        ({"trained_prediction_tokens": True}, TypeError, "trained_prediction_tokens"),
        ({"trained_prediction_tokens": 1.0}, TypeError, "trained_prediction_tokens"),
        ({"trained_prediction_tokens": -1}, ValueError, "trained_prediction_tokens"),
    ],
)
def test_load_state_dict_rejects_malformed_state(
    state: object,
    exception: type[Exception],
    match: str,
) -> None:
    optimizer, _, _ = make_two_group_optimizer()
    scheduler = TokenLRScheduler(optimizer, LRScheduleConfig(10, 100))

    with pytest.raises(exception, match=match):
        scheduler.load_state_dict(state)  # type: ignore[arg-type]

    assert scheduler.trained_prediction_tokens == 0
    assert scheduler.pending_prediction_count is None


def test_load_state_above_total_clamps_using_captured_bases() -> None:
    optimizer, _, _ = make_two_group_optimizer()
    scheduler = TokenLRScheduler(
        optimizer,
        LRScheduleConfig(10, 100, 0.1),
    )
    optimizer.param_groups[0]["lr"] = 99.0
    optimizer.param_groups[1]["lr"] = 88.0

    scheduler.load_state_dict({"trained_prediction_tokens": 1000})

    assert scheduler.trained_prediction_tokens == 1000
    assert scheduler.scheduled_prediction_tokens == 1000
    assert scheduler.pending_prediction_count is None
    assert scheduler.lr_multiplier == 0.1
    assert scheduler.base_learning_rates == (1.0, 0.25)
    assert scheduler.learning_rates == pytest.approx((0.1, 0.025))


def test_resume_order_restores_moments_progress_lr_and_remains_trainable() -> None:
    torch.manual_seed(803)
    config = small_config()
    schedule_config = LRScheduleConfig(16, 64, 0.1)
    batch = fixed_batch()
    source_model = OmegaDecoderLM(config)
    source_optimizer = build_adamw(source_model, AdamWConfig(lr=1e-3))
    source_scheduler = TokenLRScheduler(source_optimizer, schedule_config)

    for _ in range(2):
        source_scheduler.prepare_update(batch.prediction_count)
        train_step(source_model, source_optimizer, batch.token_ids)
        source_scheduler.commit_update()

    model_state = copy.deepcopy(source_model.state_dict())
    optimizer_state = copy.deepcopy(source_optimizer.state_dict())
    scheduler_state = source_scheduler.state_dict()
    source_representative = source_model.token_embedding.weight
    source_step = float(
        source_optimizer.state[source_representative]["step"].item()
    )

    restored_model = OmegaDecoderLM(config)
    restored_model.load_state_dict(model_state)
    restored_optimizer = build_adamw(
        restored_model,
        AdamWConfig(lr=1e-3),
    )
    restored_scheduler = TokenLRScheduler(
        restored_optimizer,
        schedule_config,
    )
    captured_bases = restored_scheduler.base_learning_rates
    group_dict_ids_before_load = tuple(
        id(group) for group in restored_optimizer.param_groups
    )

    restored_optimizer.load_state_dict(optimizer_state)
    group_dict_ids_after_load = tuple(
        id(group) for group in restored_optimizer.param_groups
    )
    for group in restored_optimizer.param_groups:
        group["lr"] = 0.123
    restored_scheduler.load_state_dict(scheduler_state)

    restored_representative = restored_model.token_embedding.weight
    restored_state = restored_optimizer.state[restored_representative]
    assert captured_bases == (1e-3, 1e-3)
    assert restored_scheduler.base_learning_rates == captured_bases
    assert restored_scheduler.trained_prediction_tokens == 16
    assert restored_scheduler.lr_multiplier == 1.0
    assert restored_scheduler.learning_rates == pytest.approx((1e-3, 1e-3))
    assert float(restored_state["step"].item()) == source_step == 2.0
    assert torch.equal(
        restored_state["exp_avg"],
        source_optimizer.state[source_representative]["exp_avg"],
    )
    assert group_dict_ids_after_load != group_dict_ids_before_load
    assert group_parameter_signature(restored_optimizer) == tuple(
        tuple(id(parameter) for parameter in group["params"])
        for group in restored_optimizer.param_groups
    )

    restored_scheduler.prepare_update(batch.prediction_count)
    train_step(restored_model, restored_optimizer, batch.token_ids)
    restored_scheduler.commit_update()

    assert restored_scheduler.trained_prediction_tokens == 24
    assert float(restored_state["step"].item()) == 3.0
    assert restored_model.token_embedding.weight is restored_model.lm_head.weight


def test_identical_scheduler_transitions_are_deterministic() -> None:
    first_optimizer, _, _ = make_two_group_optimizer()
    second_optimizer, _, _ = make_two_group_optimizer()
    config = LRScheduleConfig(100, 1000, 0.1)
    rng_before = torch.random.get_rng_state().clone()
    first = TokenLRScheduler(first_optimizer, config)
    second = TokenLRScheduler(second_optimizer, config)

    first_values: list[tuple[int, float, tuple[float, ...]]] = []
    second_values: list[tuple[int, float, tuple[float, ...]]] = []
    for scheduler, values in (
        (first, first_values),
        (second, second_values),
    ):
        for count in (7, 13, 80, 400, 600):
            scheduler.prepare_update(count)
            values.append(
                (
                    scheduler.scheduled_prediction_tokens,
                    scheduler.lr_multiplier,
                    scheduler.learning_rates,
                )
            )
            scheduler.commit_update()

    assert first_values == second_values
    assert first.state_dict() == second.state_dict()
    assert torch.equal(torch.random.get_rng_state(), rng_before)
