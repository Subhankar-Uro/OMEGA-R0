"""Tests for one atomic OMEGA optimization step."""

from __future__ import annotations

import copy
import math
from dataclasses import FrozenInstanceError
from typing import Any
from unittest import mock

import pytest
import torch
from torch import Tensor

import omega.training.step as step_module
from omega.model.config import OmegaConfig
from omega.model.model import OmegaDecoderLM
from omega.training.step import TrainStepResult, train_step


def small_config() -> OmegaConfig:
    """Return a small tied model configuration for optimizer tests."""

    return OmegaConfig(
        vocab_size=17,
        max_seq_len=12,
        d_model=16,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        ffn_hidden_size=32,
        dropout=0.0,
        tie_word_embeddings=True,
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


def clone_parameters(model: OmegaDecoderLM) -> list[Tensor]:
    """Clone every unique model parameter in traversal order."""

    return [parameter.detach().clone() for parameter in model.parameters()]


def assert_parameters_match(
    model: OmegaDecoderLM,
    expected: list[Tensor],
) -> None:
    """Require all current parameters to equal saved values."""

    parameters = list(model.parameters())
    assert len(parameters) == len(expected)
    for parameter, saved_parameter in zip(
        parameters,
        expected,
        strict=True,
    ):
        assert torch.equal(parameter, saved_parameter)


def assert_nested_equal(actual: Any, expected: Any) -> None:
    """Compare nested optimizer state while handling tensors exactly."""

    if isinstance(expected, Tensor):
        assert isinstance(actual, Tensor)
        assert torch.equal(actual, expected)
    elif isinstance(expected, dict):
        assert isinstance(actual, dict)
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_nested_equal(actual[key], expected[key])
    elif isinstance(expected, list):
        assert isinstance(actual, list)
        assert len(actual) == len(expected)
        for actual_item, expected_item in zip(
            actual,
            expected,
            strict=True,
        ):
            assert_nested_equal(actual_item, expected_item)
    elif isinstance(expected, tuple):
        assert isinstance(actual, tuple)
        assert len(actual) == len(expected)
        for actual_item, expected_item in zip(
            actual,
            expected,
            strict=True,
        ):
            assert_nested_equal(actual_item, expected_item)
    else:
        assert actual == expected


def manual_gradient_norm(parameters: list[Tensor]) -> float:
    """Compute a global L2 norm independently with FP64 accumulation."""

    squared_norms = []
    for parameter in parameters:
        gradient = parameter.grad
        if gradient is not None:
            squared_norms.append(
                float(gradient.detach().double().square().sum().item())
            )
    return math.sqrt(math.fsum(squared_norms))


def make_adamw(
    model: OmegaDecoderLM,
    *,
    lr: float = 1e-3,
) -> torch.optim.AdamW:
    """Construct an explicit test optimizer without production policy."""

    return torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        betas=(0.9, 0.95),
        eps=1e-5,
        weight_decay=0.0,
    )


def test_cpu_fp32_step_updates_parameters_and_returns_detached_metrics() -> None:
    torch.manual_seed(101)
    model = OmegaDecoderLM(small_config()).float()
    optimizer = make_adamw(model)
    before = clone_parameters(model)
    shared_weight = model.token_embedding.weight

    assert model.lm_head.weight is shared_weight

    result = train_step(
        model,
        optimizer,
        fixed_token_ids(),
        start_pos=3,
    )

    parameters = list(model.parameters())
    changed = [
        not torch.equal(parameter, saved_parameter)
        for parameter, saved_parameter in zip(
            parameters,
            before,
            strict=True,
        )
    ]
    assert isinstance(result, TrainStepResult)
    assert isinstance(result.loss, float)
    assert isinstance(result.grad_norm, float)
    assert isinstance(result.was_clipped, bool)
    assert isinstance(result.optimizer_step_applied, bool)
    assert math.isfinite(result.loss)
    assert result.loss > 0.0
    assert math.isfinite(result.grad_norm)
    assert result.grad_norm > 0.0
    assert result.was_clipped is False
    assert result.optimizer_step_applied is True
    assert any(changed)
    assert all(torch.isfinite(parameter).all() for parameter in parameters)
    assert model.token_embedding.weight is shared_weight
    assert model.lm_head.weight is shared_weight
    assert not hasattr(result, "__dict__")
    with pytest.raises(FrozenInstanceError):
        result.loss = 0.0  # type: ignore[misc]


def test_result_defaults_to_applied_for_source_compatibility() -> None:
    result = TrainStepResult(
        loss=1.0,
        grad_norm=2.0,
        was_clipped=False,
    )

    assert result.optimizer_step_applied is True


def test_tied_parameter_occurs_once_and_has_one_adamw_state_entry() -> None:
    torch.manual_seed(102)
    model = OmegaDecoderLM(small_config())
    optimizer = make_adamw(model)
    shared_weight = model.token_embedding.weight
    shared_before = shared_weight.detach().clone()

    optimizer_parameters = [
        parameter
        for group in optimizer.param_groups
        for parameter in group["params"]
    ]
    assert sum(parameter is shared_weight for parameter in optimizer_parameters) == 1

    train_step(model, optimizer, fixed_token_ids())

    assert model.token_embedding.weight is shared_weight
    assert model.lm_head.weight is shared_weight
    assert not torch.equal(shared_weight, shared_before)
    assert shared_weight in optimizer.state
    assert len(
        [parameter for parameter in optimizer.state if parameter is shared_weight]
    ) == 1


def test_adamw_state_persists_and_advances_across_two_steps() -> None:
    torch.manual_seed(103)
    model = OmegaDecoderLM(small_config())
    optimizer = make_adamw(model)
    optimizer_identity = id(optimizer)
    representative = model.token_embedding.weight

    first_result = train_step(model, optimizer, fixed_token_ids())
    after_first = clone_parameters(model)
    first_state = optimizer.state[representative]
    first_state_identity = id(first_state)
    first_exp_avg_identity = id(first_state["exp_avg"])
    first_step = float(first_state["step"].item())

    assert first_result.grad_norm > 0.0
    assert optimizer.state
    assert {"step", "exp_avg", "exp_avg_sq"}.issubset(first_state)
    assert first_state["exp_avg"].shape == representative.shape
    assert first_state["exp_avg_sq"].shape == representative.shape

    second_result = train_step(model, optimizer, fixed_token_ids())
    second_state = optimizer.state[representative]
    changed_again = [
        not torch.equal(parameter, saved_parameter)
        for parameter, saved_parameter in zip(
            model.parameters(),
            after_first,
            strict=True,
        )
    ]

    assert id(optimizer) == optimizer_identity
    assert id(second_state) == first_state_identity
    assert id(second_state["exp_avg"]) == first_exp_avg_identity
    assert float(second_state["step"].item()) == first_step + 1.0
    assert second_result.grad_norm > 0.0
    assert any(changed_again)


def test_stale_optimizer_gradients_are_not_accumulated() -> None:
    torch.manual_seed(104)
    stale_model = OmegaDecoderLM(small_config())
    clean_model = OmegaDecoderLM(small_config())
    clean_model.load_state_dict(stale_model.state_dict())
    stale_optimizer = make_adamw(stale_model)
    clean_optimizer = make_adamw(clean_model)

    for index, parameter in enumerate(stale_model.parameters(), start=1):
        parameter.grad = torch.full_like(parameter, float(index))

    stale_result = train_step(
        stale_model,
        stale_optimizer,
        fixed_token_ids(),
        start_pos=2,
    )
    clean_result = train_step(
        clean_model,
        clean_optimizer,
        fixed_token_ids(),
        start_pos=2,
    )

    assert stale_result == clean_result
    for stale_parameter, clean_parameter in zip(
        stale_model.parameters(),
        clean_model.parameters(),
        strict=True,
    ):
        assert torch.equal(stale_parameter, clean_parameter)
        assert stale_parameter.grad is not None
        assert clean_parameter.grad is not None
        assert torch.equal(stale_parameter.grad, clean_parameter.grad)


def test_reported_norm_uses_optimizer_owned_gradient_tensors() -> None:
    torch.manual_seed(105)
    model = OmegaDecoderLM(small_config())
    shared_weight = model.token_embedding.weight
    optimizer = torch.optim.SGD([shared_weight], lr=1e-3)

    result = train_step(model, optimizer, fixed_token_ids())

    assert shared_weight.grad is not None
    assert any(
        parameter.grad is not None
        for parameter in model.parameters()
        if parameter is not shared_weight
    )
    expected_norm = manual_gradient_norm([shared_weight])
    assert result.grad_norm == pytest.approx(
        expected_norm,
        rel=1e-6,
        abs=1e-7,
    )


def test_gradient_clipping_reports_pre_clip_norm_and_limits_gradients() -> None:
    torch.manual_seed(106)
    model = OmegaDecoderLM(small_config())
    optimizer = make_adamw(model)
    threshold = 0.05

    result = train_step(
        model,
        optimizer,
        fixed_token_ids(),
        max_grad_norm=threshold,
    )
    update_parameters = [
        parameter
        for group in optimizer.param_groups
        for parameter in group["params"]
        if parameter.requires_grad and parameter.grad is not None
    ]
    post_clip_norm = manual_gradient_norm(update_parameters)

    assert result.was_clipped is True
    assert result.grad_norm > threshold
    assert post_clip_norm <= threshold + 1e-6


def test_high_clipping_threshold_does_not_report_clipping() -> None:
    torch.manual_seed(107)
    model = OmegaDecoderLM(small_config())
    optimizer = make_adamw(model)

    result = train_step(
        model,
        optimizer,
        fixed_token_ids(),
        max_grad_norm=1_000_000,
    )

    assert result.grad_norm < 1_000_000.0
    assert result.was_clipped is False


def test_frozen_optimizer_owned_parameter_is_excluded_and_unchanged() -> None:
    torch.manual_seed(108)
    model = OmegaDecoderLM(small_config())
    frozen_parameter = model.final_norm.weight
    frozen_parameter.requires_grad_(False)
    optimizer = make_adamw(model)
    frozen_before = frozen_parameter.detach().clone()
    other_before = {
        id(parameter): parameter.detach().clone()
        for parameter in model.parameters()
        if parameter is not frozen_parameter
    }

    result = train_step(model, optimizer, fixed_token_ids())
    included_parameters = [
        parameter
        for group in optimizer.param_groups
        for parameter in group["params"]
        if parameter.requires_grad and parameter.grad is not None
    ]
    expected_norm = manual_gradient_norm(included_parameters)

    assert torch.equal(frozen_parameter, frozen_before)
    assert frozen_parameter.grad is None
    assert all(parameter is not frozen_parameter for parameter in included_parameters)
    assert result.grad_norm == pytest.approx(expected_norm, rel=1e-6, abs=1e-7)
    assert any(
        not torch.equal(parameter, other_before[id(parameter)])
        for parameter in model.parameters()
        if parameter is not frozen_parameter
    )


@pytest.mark.parametrize("training", [True, False])
def test_train_step_preserves_incoming_model_mode(training: bool) -> None:
    torch.manual_seed(109)
    model = OmegaDecoderLM(small_config())
    model.train(training)
    optimizer = make_adamw(model)

    train_step(model, optimizer, fixed_token_ids())

    assert model.training is training


def test_successful_step_runs_backward_and_optimizer_step_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(110)
    model = OmegaDecoderLM(small_config())
    optimizer = make_adamw(model)
    original_objective = step_module.next_token_loss
    backward_hook_calls = 0

    def recording_objective(
        objective_model: OmegaDecoderLM,
        token_ids: Tensor,
        *,
        start_pos: int = 0,
    ) -> Tensor:
        loss = original_objective(
            objective_model,
            token_ids,
            start_pos=start_pos,
        )

        def record_backward(gradient: Tensor) -> Tensor:
            nonlocal backward_hook_calls
            backward_hook_calls += 1
            return gradient

        loss.register_hook(record_backward)
        return loss

    monkeypatch.setattr(step_module, "next_token_loss", recording_objective)
    with mock.patch.object(
        optimizer,
        "step",
        wraps=optimizer.step,
    ) as step_spy:
        train_step(model, optimizer, fixed_token_ids())

    assert backward_hook_calls == 1
    assert step_spy.call_count == 1


@pytest.mark.parametrize(
    "invalid_max_grad_norm",
    [True, False, "1.0", torch.tensor(1.0), object()],
    ids=["true", "false", "string", "tensor", "object"],
)
def test_invalid_max_grad_norm_type_has_no_side_effects(
    invalid_max_grad_norm: object,
) -> None:
    torch.manual_seed(111)
    model = OmegaDecoderLM(small_config())
    optimizer = make_adamw(model)
    for parameter in model.parameters():
        parameter.grad = torch.full_like(parameter, 2.0)
    parameters_before = clone_parameters(model)
    gradients_before = [
        parameter.grad.detach().clone()
        for parameter in model.parameters()
        if parameter.grad is not None
    ]
    state_before = copy.deepcopy(optimizer.state_dict())

    with (
        mock.patch.object(
            optimizer,
            "zero_grad",
            wraps=optimizer.zero_grad,
        ) as zero_grad_spy,
        mock.patch.object(
            optimizer,
            "step",
            wraps=optimizer.step,
        ) as step_spy,
        mock.patch.object(
            step_module,
            "next_token_loss",
            wraps=step_module.next_token_loss,
        ) as objective_spy,
        pytest.raises(TypeError, match="max_grad_norm"),
    ):
        train_step(
            model,
            optimizer,
            fixed_token_ids(),
            max_grad_norm=invalid_max_grad_norm,  # type: ignore[arg-type]
        )

    assert zero_grad_spy.call_count == 0
    assert objective_spy.call_count == 0
    assert step_spy.call_count == 0
    assert_parameters_match(model, parameters_before)
    current_gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.grad is not None
    ]
    assert len(current_gradients) == len(gradients_before)
    for current, expected in zip(
        current_gradients,
        gradients_before,
        strict=True,
    ):
        assert torch.equal(current, expected)
    assert_nested_equal(optimizer.state_dict(), state_before)


@pytest.mark.parametrize(
    "invalid_max_grad_norm",
    [0.0, -1.0, float("inf"), float("-inf"), float("nan")],
    ids=["zero", "negative", "positive_inf", "negative_inf", "nan"],
)
def test_invalid_max_grad_norm_value_has_no_side_effects(
    invalid_max_grad_norm: float,
) -> None:
    torch.manual_seed(112)
    model = OmegaDecoderLM(small_config())
    optimizer = make_adamw(model)
    for parameter in model.parameters():
        parameter.grad = torch.full_like(parameter, 3.0)
    parameters_before = clone_parameters(model)
    gradients_before = [
        parameter.grad.detach().clone()
        for parameter in model.parameters()
        if parameter.grad is not None
    ]
    state_before = copy.deepcopy(optimizer.state_dict())

    with (
        mock.patch.object(
            optimizer,
            "zero_grad",
            wraps=optimizer.zero_grad,
        ) as zero_grad_spy,
        mock.patch.object(
            optimizer,
            "step",
            wraps=optimizer.step,
        ) as step_spy,
        mock.patch.object(
            step_module,
            "next_token_loss",
            wraps=step_module.next_token_loss,
        ) as objective_spy,
        pytest.raises(ValueError, match="max_grad_norm"),
    ):
        train_step(
            model,
            optimizer,
            fixed_token_ids(),
            max_grad_norm=invalid_max_grad_norm,
        )

    assert zero_grad_spy.call_count == 0
    assert objective_spy.call_count == 0
    assert step_spy.call_count == 0
    assert_parameters_match(model, parameters_before)
    current_gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.grad is not None
    ]
    for current, expected in zip(
        current_gradients,
        gradients_before,
        strict=True,
    ):
        assert torch.equal(current, expected)
    assert_nested_equal(optimizer.state_dict(), state_before)


def test_objective_exception_does_not_step_or_mutate_parameters() -> None:
    torch.manual_seed(113)
    model = OmegaDecoderLM(small_config())
    optimizer = make_adamw(model)
    parameters_before = clone_parameters(model)
    state_before = copy.deepcopy(optimizer.state_dict())
    invalid_token_ids = torch.tensor([1, 2, 3], dtype=torch.int64)

    with (
        mock.patch.object(
            optimizer,
            "step",
            wraps=optimizer.step,
        ) as step_spy,
        pytest.raises(ValueError, match="rank-2"),
    ):
        train_step(model, optimizer, invalid_token_ids)

    assert step_spy.call_count == 0
    assert_parameters_match(model, parameters_before)
    assert_nested_equal(optimizer.state_dict(), state_before)


def test_nonfinite_loss_is_rejected_before_backward_and_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(114)
    model = OmegaDecoderLM(small_config())
    optimizer = make_adamw(model)
    parameters_before = clone_parameters(model)
    state_before = copy.deepcopy(optimizer.state_dict())
    backward_hook_calls = 0

    def nonfinite_objective(
        objective_model: OmegaDecoderLM,
        _token_ids: Tensor,
        *,
        start_pos: int = 0,
    ) -> Tensor:
        del start_pos
        loss = objective_model.token_embedding.weight.sum() * 0.0
        loss = loss + torch.tensor(float("inf"), device=loss.device)

        def record_backward(gradient: Tensor) -> Tensor:
            nonlocal backward_hook_calls
            backward_hook_calls += 1
            return gradient

        loss.register_hook(record_backward)
        return loss

    monkeypatch.setattr(step_module, "next_token_loss", nonfinite_objective)
    with (
        mock.patch.object(
            optimizer,
            "step",
            wraps=optimizer.step,
        ) as step_spy,
        pytest.raises(FloatingPointError, match="finite loss"),
    ):
        train_step(model, optimizer, fixed_token_ids())

    assert backward_hook_calls == 0
    assert step_spy.call_count == 0
    assert_parameters_match(model, parameters_before)
    assert_nested_equal(optimizer.state_dict(), state_before)
    assert all(parameter.grad is None for parameter in model.parameters())


@pytest.mark.parametrize("max_grad_norm", [None, 1.0])
def test_nonfinite_gradient_is_rejected_before_step(
    max_grad_norm: float | None,
) -> None:
    torch.manual_seed(115)
    model = OmegaDecoderLM(small_config())
    optimizer = make_adamw(model)
    parameters_before = clone_parameters(model)
    state_before = copy.deepcopy(optimizer.state_dict())
    shared_weight = model.token_embedding.weight
    handle = shared_weight.register_hook(
        lambda gradient: torch.full_like(gradient, float("inf"))
    )

    try:
        with (
            mock.patch.object(
                optimizer,
                "step",
                wraps=optimizer.step,
            ) as step_spy,
            pytest.raises(RuntimeError, match="non-finite"),
        ):
            train_step(
                model,
                optimizer,
                fixed_token_ids(),
                max_grad_norm=max_grad_norm,
            )
    finally:
        handle.remove()

    assert step_spy.call_count == 0
    assert shared_weight.grad is not None
    assert not torch.isfinite(shared_weight.grad).all()
    assert_parameters_match(model, parameters_before)
    assert_nested_equal(optimizer.state_dict(), state_before)


def test_optimizer_with_no_gradient_bearing_parameters_fails_without_step() -> None:
    torch.manual_seed(116)
    model = OmegaDecoderLM(small_config())
    unrelated_model = OmegaDecoderLM(small_config())
    optimizer = make_adamw(unrelated_model)
    model_before = clone_parameters(model)
    unrelated_before = clone_parameters(unrelated_model)
    state_before = copy.deepcopy(optimizer.state_dict())

    with (
        mock.patch.object(
            optimizer,
            "step",
            wraps=optimizer.step,
        ) as step_spy,
        pytest.raises(RuntimeError, match="no optimizer-owned"),
    ):
        train_step(model, optimizer, fixed_token_ids())

    assert step_spy.call_count == 0
    assert any(parameter.grad is not None for parameter in model.parameters())
    assert all(parameter.grad is None for parameter in unrelated_model.parameters())
    assert_parameters_match(model, model_before)
    assert_parameters_match(unrelated_model, unrelated_before)
    assert_nested_equal(optimizer.state_dict(), state_before)


def test_cpu_fp32_independent_steps_are_exactly_deterministic() -> None:
    seed = 117
    torch.manual_seed(seed)
    first_model = OmegaDecoderLM(small_config())
    torch.manual_seed(seed)
    second_model = OmegaDecoderLM(small_config())
    first_optimizer = make_adamw(first_model)
    second_optimizer = make_adamw(second_model)

    first_result = train_step(
        first_model,
        first_optimizer,
        fixed_token_ids(),
        start_pos=2,
        max_grad_norm=1.0,
    )
    second_result = train_step(
        second_model,
        second_optimizer,
        fixed_token_ids(),
        start_pos=2,
        max_grad_norm=1.0,
    )

    assert first_result == second_result
    for first_parameter, second_parameter in zip(
        first_model.parameters(),
        second_model.parameters(),
        strict=True,
    ):
        assert torch.equal(first_parameter, second_parameter)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_fp32_optimizer_update_contract() -> None:
    torch.manual_seed(118)
    device = torch.device("cuda")
    model = OmegaDecoderLM(small_config()).to(
        device=device,
        dtype=torch.float32,
    )
    optimizer = make_adamw(model)
    before = clone_parameters(model)
    shared_weight = model.token_embedding.weight

    result = train_step(
        model,
        optimizer,
        fixed_token_ids(device=device),
        start_pos=2,
        max_grad_norm=1.0,
    )
    parameters = list(model.parameters())

    assert math.isfinite(result.loss)
    assert math.isfinite(result.grad_norm)
    assert result.grad_norm > 0.0
    assert any(
        not torch.equal(parameter, saved_parameter)
        for parameter, saved_parameter in zip(
            parameters,
            before,
            strict=True,
        )
    )
    assert all(parameter.device.type == "cuda" for parameter in parameters)
    assert all(torch.isfinite(parameter).all() for parameter in parameters)
    assert model.token_embedding.weight is shared_weight
    assert model.lm_head.weight is shared_weight
    assert shared_weight in optimizer.state
    assert optimizer.state[shared_weight]["exp_avg"].device.type == "cuda"
