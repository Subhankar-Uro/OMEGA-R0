"""Tests for CUDA automatic mixed-precision OMEGA training."""

from __future__ import annotations

import copy
import math
from contextlib import nullcontext
from dataclasses import FrozenInstanceError
from typing import Any
from unittest import mock

import pytest
import torch
from torch import Tensor

import omega.training.step as step_module
from omega.model.config import OmegaConfig
from omega.model.model import OmegaDecoderLM
from omega.training.batch import TrainingBatch
from omega.training.objective import next_token_loss
from omega.training.optimizer import AdamWConfig, build_adamw
from omega.training.precision import CudaAMPConfig
from omega.training.schedule import LRScheduleConfig, TokenLRScheduler
from omega.training.step import train_step


def small_config() -> OmegaConfig:
    """Return a small tied model suitable for real CUDA updates."""

    return OmegaConfig(
        vocab_size=32,
        max_seq_len=16,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        ffn_hidden_size=128,
        dropout=0.0,
        tie_word_embeddings=True,
    )


def fixed_batch(device: torch.device | str = "cpu") -> TrainingBatch:
    """Return the controlled two-sequence next-token batch."""

    return TrainingBatch(
        torch.tensor(
            [
                [1, 5, 2, 8, 3, 13, 4, 11, 6],
                [7, 14, 9, 18, 10, 21, 12, 25, 15],
            ],
            device=device,
            dtype=torch.int64,
        )
    )


def require_cuda_amp(dtype: torch.dtype) -> None:
    """Skip a real AMP test only when its CUDA capability is unavailable."""

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA BF16 unavailable")


def scaler_for(dtype: torch.dtype) -> torch.amp.GradScaler | None:
    """Return persistent state only for CUDA FP16."""

    if dtype == torch.float16:
        return torch.amp.GradScaler("cuda")
    return None


def clone_parameters(model: OmegaDecoderLM) -> tuple[Tensor, ...]:
    """Clone all unique model parameters."""

    return tuple(parameter.detach().clone() for parameter in model.parameters())


def assert_parameters_equal(
    model: OmegaDecoderLM,
    expected: tuple[Tensor, ...],
) -> None:
    """Require exact equality with a saved parameter snapshot."""

    for parameter, saved in zip(model.parameters(), expected, strict=True):
        assert torch.equal(parameter, saved)


def assert_nested_equal(actual: Any, expected: Any) -> None:
    """Compare nested optimizer state, including tensors, exactly."""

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


def assert_fp32_model_and_adam_state(
    model: OmegaDecoderLM,
    optimizer: torch.optim.AdamW,
) -> None:
    """Require the R0-A FP32 master-parameter and moment policy."""

    assert all(parameter.dtype == torch.float32 for parameter in model.parameters())
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
    for state in optimizer.state.values():
        assert state["exp_avg"].dtype == torch.float32
        assert state["exp_avg_sq"].dtype == torch.float32


def test_cuda_amp_config_is_required_frozen_and_slotted() -> None:
    with pytest.raises(TypeError, match="required positional argument"):
        CudaAMPConfig()  # type: ignore[call-arg]

    bf16 = CudaAMPConfig(torch.bfloat16)
    fp16 = CudaAMPConfig(dtype=torch.float16)

    assert bf16.dtype == torch.bfloat16
    assert fp16.dtype == torch.float16
    assert not hasattr(bf16, "__dict__")
    with pytest.raises(FrozenInstanceError):
        bf16.dtype = torch.float16  # type: ignore[misc]


@pytest.mark.parametrize(
    "invalid_dtype",
    [None, "float16", 16, True, torch.tensor(1.0)],
)
def test_cuda_amp_config_rejects_non_dtype_values(invalid_dtype: object) -> None:
    with pytest.raises(TypeError, match="torch.dtype"):
        CudaAMPConfig(invalid_dtype)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "invalid_dtype",
    [torch.float32, torch.float64, torch.int64, torch.bool],
)
def test_cuda_amp_config_rejects_unsupported_torch_dtypes(
    invalid_dtype: torch.dtype,
) -> None:
    with pytest.raises(ValueError, match="torch.bfloat16 or torch.float16"):
        CudaAMPConfig(invalid_dtype)


def test_scaler_without_amp_is_rejected_before_any_side_effect() -> None:
    model = OmegaDecoderLM(small_config())
    optimizer = build_adamw(model, AdamWConfig(lr=1e-3))
    parameters_before = clone_parameters(model)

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
        pytest.raises(ValueError, match="requires a CudaAMPConfig"),
    ):
        train_step(
            model,
            optimizer,
            fixed_batch().token_ids,
            grad_scaler=object(),  # type: ignore[arg-type]
        )

    assert zero_grad_spy.call_count == 0
    assert step_spy.call_count == 0
    assert_parameters_equal(model, parameters_before)
    assert optimizer.state == {}


def test_amp_scaler_combinations_reject_before_zero_grad() -> None:
    model = OmegaDecoderLM(small_config())
    optimizer = build_adamw(model, AdamWConfig(lr=1e-3))
    tokens = fixed_batch().token_ids

    invalid_cases = (
        (
            CudaAMPConfig(torch.bfloat16),
            object(),
            "BF16 autocast must not use",
        ),
        (
            CudaAMPConfig(torch.float16),
            None,
            "requires a persistent caller-owned",
        ),
        (
            CudaAMPConfig(torch.float16),
            torch.amp.GradScaler("cuda", enabled=False),
            "requires an enabled GradScaler",
        ),
    )

    for amp_config, grad_scaler, message in invalid_cases:
        with (
            # Exercise input validation without entering any CUDA kernel.
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(
                optimizer,
                "zero_grad",
                wraps=optimizer.zero_grad,
            ) as zero_grad_spy,
            pytest.raises(ValueError, match=message),
        ):
            train_step(
                model,
                optimizer,
                tokens,
                amp_config=amp_config,
                grad_scaler=grad_scaler,  # type: ignore[arg-type]
            )
        assert zero_grad_spy.call_count == 0


def test_incorrect_amp_config_type_rejected_before_zero_grad() -> None:
    model = OmegaDecoderLM(small_config())
    optimizer = build_adamw(model, AdamWConfig(lr=1e-3))

    with (
        mock.patch.object(
            optimizer,
            "zero_grad",
            wraps=optimizer.zero_grad,
        ) as zero_grad_spy,
        pytest.raises(TypeError, match="CudaAMPConfig or None"),
    ):
        train_step(
            model,
            optimizer,
            fixed_batch().token_ids,
            amp_config=object(),  # type: ignore[arg-type]
        )

    assert zero_grad_spy.call_count == 0


def test_cpu_amp_is_explicitly_rejected_before_zero_grad() -> None:
    model = OmegaDecoderLM(small_config())
    optimizer = build_adamw(model, AdamWConfig(lr=1e-3))
    parameters_before = clone_parameters(model)

    with (
        mock.patch.object(
            optimizer,
            "zero_grad",
            wraps=optimizer.zero_grad,
        ) as zero_grad_spy,
        pytest.raises(RuntimeError, match="CUDA"),
    ):
        train_step(
            model,
            optimizer,
            fixed_batch().token_ids,
            amp_config=CudaAMPConfig(torch.bfloat16),
        )

    assert zero_grad_spy.call_count == 0
    assert_parameters_equal(model, parameters_before)
    assert optimizer.state == {}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize(
    "invalid_setup",
    ["token-device", "parameter-dtype", "optimizer-device"],
)
def test_cuda_amp_device_and_parameter_policy_rejects_before_zero_grad(
    invalid_setup: str,
) -> None:
    device = torch.device("cuda")
    model = OmegaDecoderLM(small_config()).to(device=device, dtype=torch.float32)
    tokens = fixed_batch(device).token_ids

    if invalid_setup == "parameter-dtype":
        model.to(dtype=torch.float16)
        optimizer: torch.optim.Optimizer = torch.optim.AdamW(model.parameters())
    elif invalid_setup == "optimizer-device":
        optimizer = torch.optim.SGD(
            [torch.nn.Parameter(torch.ones(1, device="cpu"))],
            lr=1e-3,
        )
    else:
        optimizer = build_adamw(model, AdamWConfig(lr=1e-3))
        tokens = tokens.cpu()

    with (
        mock.patch.object(
            optimizer,
            "zero_grad",
            wraps=optimizer.zero_grad,
        ) as zero_grad_spy,
        pytest.raises(RuntimeError, match="CUDA|float32"),
    ):
        train_step(
            model,
            optimizer,
            tokens,
            amp_config=CudaAMPConfig(torch.bfloat16),
        )

    assert zero_grad_spy.call_count == 0


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_real_cuda_amp_component_and_autocast_boundary(dtype: torch.dtype) -> None:
    require_cuda_amp(dtype)
    torch.manual_seed(901)
    device = torch.device("cuda")
    model = OmegaDecoderLM(small_config()).to(device=device, dtype=torch.float32)
    optimizer = build_adamw(model, AdamWConfig(lr=1e-3))
    batch = fixed_batch(device)
    scaler = scaler_for(dtype)
    objective_autocast_states: list[bool] = []
    backward_autocast_states: list[bool] = []
    optimizer_autocast_states: list[bool] = []
    logit_contracts: list[tuple[torch.dtype, tuple[int, ...]]] = []
    original_objective = step_module.next_token_loss

    def recording_objective(
        objective_model: OmegaDecoderLM,
        token_ids: Tensor,
        *,
        start_pos: int = 0,
    ) -> Tensor:
        objective_autocast_states.append(torch.is_autocast_enabled("cuda"))
        loss = original_objective(
            objective_model,
            token_ids,
            start_pos=start_pos,
        )
        loss.register_hook(
            lambda gradient: (
                backward_autocast_states.append(
                    torch.is_autocast_enabled("cuda")
                ),
                gradient,
            )[1]
        )
        return loss

    def record_logits(
        _module: torch.nn.Module,
        _args: tuple[Tensor, ...],
        output: Tensor,
    ) -> None:
        logit_contracts.append((output.dtype, tuple(output.shape)))

    def record_optimizer_step(
        _optimizer: torch.optim.Optimizer,
        _args: tuple[Any, ...],
        _kwargs: dict[str, Any],
    ) -> None:
        optimizer_autocast_states.append(torch.is_autocast_enabled("cuda"))

    logit_handle = model.lm_head.register_forward_hook(record_logits)
    step_handle = optimizer.register_step_pre_hook(record_optimizer_step)
    try:
        with (
            mock.patch.object(
                step_module,
                "next_token_loss",
                recording_objective,
            ),
            mock.patch.object(
                optimizer,
                "zero_grad",
                wraps=optimizer.zero_grad,
            ) as zero_grad_spy,
        ):
            result = train_step(
                model,
                optimizer,
                batch.token_ids,
                max_grad_norm=1.0,
                amp_config=CudaAMPConfig(dtype),
                grad_scaler=scaler,
            )
    finally:
        logit_handle.remove()
        step_handle.remove()

    assert objective_autocast_states == [True]
    zero_grad_spy.assert_called_once_with(set_to_none=True)
    assert backward_autocast_states == [False]
    assert optimizer_autocast_states == [False]
    assert logit_contracts == [
        (
            dtype,
            (
                batch.batch_size,
                batch.prediction_length,
                model.config.vocab_size,
            ),
        )
    ]
    assert math.isfinite(result.loss)
    assert math.isfinite(result.grad_norm)
    assert result.optimizer_step_applied is True
    assert model.token_embedding.weight is model.lm_head.weight


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_one_step_amp_is_numerically_close_to_fp32_control(
    dtype: torch.dtype,
) -> None:
    require_cuda_amp(dtype)
    device = torch.device("cuda")
    seed = 902
    torch.manual_seed(seed)
    fp32_model = OmegaDecoderLM(small_config()).to(device)
    torch.manual_seed(seed)
    amp_model = OmegaDecoderLM(small_config()).to(device)
    fp32_optimizer = build_adamw(fp32_model, AdamWConfig(lr=1e-3))
    amp_optimizer = build_adamw(amp_model, AdamWConfig(lr=1e-3))
    tokens = fixed_batch(device).token_ids

    fp32_result = train_step(
        fp32_model,
        fp32_optimizer,
        tokens,
        max_grad_norm=1.0,
    )
    amp_result = train_step(
        amp_model,
        amp_optimizer,
        tokens,
        max_grad_norm=1.0,
        amp_config=CudaAMPConfig(dtype),
        grad_scaler=scaler_for(dtype),
    )

    assert amp_result.loss == pytest.approx(
        fp32_result.loss,
        rel=5e-3,
        abs=5e-3,
    )
    assert amp_result.grad_norm == pytest.approx(
        fp32_result.grad_norm,
        rel=1e-2,
        abs=1e-4,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("max_grad_norm", [None, 0.05])
def test_fp16_unscales_before_norm_and_optional_clipping(
    max_grad_norm: float | None,
) -> None:
    torch.manual_seed(903)
    device = torch.device("cuda")
    model = OmegaDecoderLM(small_config()).to(device)
    optimizer = build_adamw(model, AdamWConfig(lr=1e-3))
    scaler = torch.amp.GradScaler("cuda")
    order: list[str] = []
    measured_norms: list[Tensor] = []
    original_get_total_norm = step_module.get_total_norm
    original_clip_grad_norm = step_module.clip_grad_norm_
    original_unscale = scaler.unscale_

    def recording_get_total_norm(*args: Any, **kwargs: Any) -> Tensor:
        order.append("norm")
        result = original_get_total_norm(*args, **kwargs)
        measured_norms.append(result.detach().clone())
        return result

    def recording_clip_grad_norm(*args: Any, **kwargs: Any) -> Tensor:
        order.append("clip")
        return original_clip_grad_norm(*args, **kwargs)

    def ordered_unscale(*args: Any, **kwargs: Any) -> None:
        order.append("unscale")
        original_unscale(*args, **kwargs)

    with (
        mock.patch.object(
            scaler,
            "unscale_",
            side_effect=ordered_unscale,
        ) as unscale_spy,
        mock.patch.object(
            scaler,
            "step",
            wraps=scaler.step,
        ) as step_spy,
        mock.patch.object(
            scaler,
            "update",
            wraps=scaler.update,
        ) as update_spy,
        mock.patch.object(
            step_module,
            "get_total_norm",
            side_effect=recording_get_total_norm,
        ),
        mock.patch.object(
            step_module,
            "clip_grad_norm_",
            side_effect=recording_clip_grad_norm,
        ) as clip_spy,
    ):
        result = train_step(
            model,
            optimizer,
            fixed_batch(device).token_ids,
            max_grad_norm=max_grad_norm,
            amp_config=CudaAMPConfig(torch.float16),
            grad_scaler=scaler,
        )

    assert unscale_spy.call_count == 1
    assert step_spy.call_count == 1
    assert update_spy.call_count == 1
    assert order[0:2] == ["unscale", "norm"]
    assert clip_spy.call_count == (0 if max_grad_norm is None else 1)
    if max_grad_norm is not None:
        assert order == ["unscale", "norm", "clip"]
        assert result.was_clipped is True
    else:
        assert result.was_clipped is False
    assert result.grad_norm == pytest.approx(float(measured_norms[0]))
    assert result.optimizer_step_applied is True


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_repeated_amp_updates_preserve_parameters_moments_tying_and_scaler(
    dtype: torch.dtype,
) -> None:
    require_cuda_amp(dtype)
    torch.manual_seed(904)
    device = torch.device("cuda")
    model = OmegaDecoderLM(small_config()).to(device)
    optimizer = build_adamw(
        model,
        AdamWConfig(lr=1e-3, weight_decay=0.1),
    )
    scaler = scaler_for(dtype)
    scaler_identity = id(scaler) if scaler is not None else None
    shared = model.token_embedding.weight

    first = train_step(
        model,
        optimizer,
        fixed_batch(device).token_ids,
        max_grad_norm=1.0,
        amp_config=CudaAMPConfig(dtype),
        grad_scaler=scaler,
    )
    first_state = optimizer.state[shared]
    state_identity = id(first_state)
    exp_avg_identity = id(first_state["exp_avg"])
    second = train_step(
        model,
        optimizer,
        fixed_batch(device).token_ids,
        max_grad_norm=1.0,
        amp_config=CudaAMPConfig(dtype),
        grad_scaler=scaler,
    )

    assert first.optimizer_step_applied is True
    assert second.optimizer_step_applied is True
    assert float(optimizer.state[shared]["step"].item()) == 2.0
    assert id(optimizer.state[shared]) == state_identity
    assert id(optimizer.state[shared]["exp_avg"]) == exp_avg_identity
    assert sum(parameter is shared for parameter in optimizer.state) == 1
    assert_fp32_model_and_adam_state(model, optimizer)
    assert model.token_embedding.weight is shared
    assert model.lm_head.weight is shared

    if scaler is None:
        assert dtype == torch.bfloat16
    else:
        assert id(scaler) == scaler_identity
        state = scaler.state_dict()
        restored = torch.amp.GradScaler("cuda")
        restored.load_state_dict(state)
        assert restored.state_dict() == state


@pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
    reason="CUDA BF16 unavailable",
)
def test_bf16_nonfinite_gradients_preserve_strict_failure_policy() -> None:
    torch.manual_seed(905)
    device = torch.device("cuda")
    model = OmegaDecoderLM(small_config()).to(device)
    optimizer = build_adamw(model, AdamWConfig(lr=1e-3))
    parameters_before = clone_parameters(model)
    handle = model.token_embedding.weight.register_hook(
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
                fixed_batch(device).token_ids,
                amp_config=CudaAMPConfig(torch.bfloat16),
            )
    finally:
        handle.remove()

    assert step_spy.call_count == 0
    assert_parameters_equal(model, parameters_before)
    assert optimizer.state == {}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_amp_nonfinite_loss_is_rejected_before_backward_and_step(
    dtype: torch.dtype,
) -> None:
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA BF16 unavailable")
    device = torch.device("cuda")
    model = OmegaDecoderLM(small_config()).to(device)
    optimizer = build_adamw(model, AdamWConfig(lr=1e-3))
    scaler = scaler_for(dtype)
    parameters_before = clone_parameters(model)
    backward_calls = 0

    def nonfinite_objective(
        objective_model: OmegaDecoderLM,
        _token_ids: Tensor,
        *,
        start_pos: int = 0,
    ) -> Tensor:
        del start_pos
        loss = objective_model.token_embedding.weight.sum() * 0.0
        loss = loss + torch.tensor(float("inf"), device=device)

        def record_backward(gradient: Tensor) -> Tensor:
            nonlocal backward_calls
            backward_calls += 1
            return gradient

        loss.register_hook(record_backward)
        return loss

    scale_before = scaler.get_scale() if scaler is not None else None
    with (
        mock.patch.object(
            step_module,
            "next_token_loss",
            nonfinite_objective,
        ),
        mock.patch.object(
            optimizer,
            "step",
            wraps=optimizer.step,
        ) as step_spy,
        pytest.raises(FloatingPointError, match="finite loss"),
    ):
        train_step(
            model,
            optimizer,
            fixed_batch(device).token_ids,
            amp_config=CudaAMPConfig(dtype),
            grad_scaler=scaler,
        )

    assert backward_calls == 0
    assert step_spy.call_count == 0
    assert_parameters_equal(model, parameters_before)
    assert optimizer.state == {}
    assert all(parameter.grad is None for parameter in model.parameters())
    if scaler is not None:
        assert scaler.get_scale() == scale_before


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_forced_fp16_overflow_skips_without_clipping_or_state_advance() -> None:
    torch.manual_seed(906)
    device = torch.device("cuda")
    model = OmegaDecoderLM(small_config()).to(device)
    optimizer = build_adamw(model, AdamWConfig(lr=1e-3))
    scaler = torch.amp.GradScaler("cuda")
    batch = fixed_batch(device)

    initial = train_step(
        model,
        optimizer,
        batch.token_ids,
        max_grad_norm=1.0,
        amp_config=CudaAMPConfig(torch.float16),
        grad_scaler=scaler,
    )
    assert initial.optimizer_step_applied is True
    parameters_before = clone_parameters(model)
    state_before = copy.deepcopy(optimizer.state_dict())
    scale_before = scaler.get_scale()
    external_post_hook_calls = 0

    def record_external_step(
        _optimizer: torch.optim.Optimizer,
        _args: tuple[Any, ...],
        _kwargs: dict[str, Any],
    ) -> None:
        nonlocal external_post_hook_calls
        external_post_hook_calls += 1

    gradient_handle = model.token_embedding.weight.register_hook(
        lambda gradient: torch.full_like(gradient, float("inf"))
    )
    step_handle = optimizer.register_step_post_hook(record_external_step)
    try:
        with mock.patch.object(
            step_module,
            "clip_grad_norm_",
            wraps=step_module.clip_grad_norm_,
        ) as clip_spy:
            result = train_step(
                model,
                optimizer,
                batch.token_ids,
                max_grad_norm=0.05,
                amp_config=CudaAMPConfig(torch.float16),
                grad_scaler=scaler,
            )
    finally:
        gradient_handle.remove()
        step_handle.remove()

    assert math.isfinite(result.loss)
    assert not math.isfinite(result.grad_norm)
    assert result.was_clipped is False
    assert result.optimizer_step_applied is False
    assert clip_spy.call_count == 0
    assert external_post_hook_calls == 0
    assert_parameters_equal(model, parameters_before)
    assert_nested_equal(optimizer.state_dict(), state_before)
    assert scaler.get_scale() < scale_before


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_scheduler_commits_exact_tokens_after_successful_amp_update(
    dtype: torch.dtype,
) -> None:
    require_cuda_amp(dtype)
    torch.manual_seed(907)
    device = torch.device("cuda")
    model = OmegaDecoderLM(small_config()).to(device)
    optimizer = build_adamw(model, AdamWConfig(lr=1e-3))
    scheduler = TokenLRScheduler(
        optimizer,
        LRScheduleConfig(16, 64, 0.1),
    )
    batch = fixed_batch(device)

    scheduler.prepare_update(batch.prediction_count)
    result = train_step(
        model,
        optimizer,
        batch.token_ids,
        max_grad_norm=1.0,
        amp_config=CudaAMPConfig(dtype),
        grad_scaler=scaler_for(dtype),
    )
    if result.optimizer_step_applied:
        scheduler.commit_update()
    else:
        scheduler.cancel_update()

    assert result.optimizer_step_applied is True
    assert scheduler.trained_prediction_tokens == batch.prediction_count == 16
    assert scheduler.pending_prediction_count is None
    assert scheduler.scheduled_prediction_tokens == 16
    assert float(
        optimizer.state[model.token_embedding.weight]["step"].item()
    ) == 1.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_scheduler_cancels_fp16_skip_without_consuming_tokens() -> None:
    torch.manual_seed(908)
    device = torch.device("cuda")
    model = OmegaDecoderLM(small_config()).to(device)
    optimizer = build_adamw(model, AdamWConfig(lr=1e-3))
    scheduler = TokenLRScheduler(
        optimizer,
        LRScheduleConfig(32, 128, 0.1),
    )
    batch = fixed_batch(device)
    durable_learning_rates = scheduler.learning_rates
    scaler = torch.amp.GradScaler("cuda")
    gradient_handle = model.token_embedding.weight.register_hook(
        lambda gradient: torch.full_like(gradient, float("inf"))
    )

    scheduler.prepare_update(batch.prediction_count)
    try:
        result = train_step(
            model,
            optimizer,
            batch.token_ids,
            max_grad_norm=1.0,
            amp_config=CudaAMPConfig(torch.float16),
            grad_scaler=scaler,
        )
    finally:
        gradient_handle.remove()
    if result.optimizer_step_applied:
        scheduler.commit_update()
    else:
        scheduler.cancel_update()

    assert result.optimizer_step_applied is False
    assert scheduler.trained_prediction_tokens == 0
    assert scheduler.pending_prediction_count is None
    assert scheduler.scheduled_prediction_tokens == 0
    assert scheduler.learning_rates == durable_learning_rates
    assert optimizer.state == {}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_fp16_scaler_step_exception_propagates_without_update() -> None:
    torch.manual_seed(909)
    device = torch.device("cuda")
    model = OmegaDecoderLM(small_config()).to(device)
    optimizer = build_adamw(model, AdamWConfig(lr=1e-3))
    scaler = torch.amp.GradScaler("cuda")
    parameters_before = clone_parameters(model)

    with (
        mock.patch.object(
            scaler,
            "step",
            side_effect=RuntimeError("unexpected scaler step failure"),
        ) as step_spy,
        mock.patch.object(
            scaler,
            "update",
            wraps=scaler.update,
        ) as update_spy,
        pytest.raises(RuntimeError, match="unexpected scaler step failure"),
    ):
        train_step(
            model,
            optimizer,
            fixed_batch(device).token_ids,
            amp_config=CudaAMPConfig(torch.float16),
            grad_scaler=scaler,
        )

    assert step_spy.call_count == 1
    assert update_spy.call_count == 0
    assert_parameters_equal(model, parameters_before)
    assert optimizer.state == {}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_fp16_scaler_update_exception_propagates_after_optimizer_mutation() -> None:
    torch.manual_seed(910)
    device = torch.device("cuda")
    model = OmegaDecoderLM(small_config()).to(device)
    optimizer = build_adamw(model, AdamWConfig(lr=1e-3))
    scaler = torch.amp.GradScaler("cuda")
    parameters_before = clone_parameters(model)

    with (
        mock.patch.object(
            scaler,
            "update",
            side_effect=RuntimeError("unexpected scaler update failure"),
        ) as update_spy,
        pytest.raises(RuntimeError, match="unexpected scaler update failure"),
    ):
        train_step(
            model,
            optimizer,
            fixed_batch(device).token_ids,
            amp_config=CudaAMPConfig(torch.float16),
            grad_scaler=scaler,
        )

    assert update_spy.call_count == 1
    assert any(
        not torch.equal(parameter, saved)
        for parameter, saved in zip(
            model.parameters(),
            parameters_before,
            strict=True,
        )
    )
    assert optimizer.state


def evaluate_targets(
    model: OmegaDecoderLM,
    token_ids: Tensor,
    dtype: torch.dtype,
) -> tuple[float, float, float, float]:
    """Return AMP loss, accuracy, and correct-target probabilities."""

    context = (
        torch.autocast("cuda", dtype=dtype)
        if token_ids.device.type == "cuda"
        else nullcontext()
    )
    with torch.no_grad(), context:
        loss = next_token_loss(model, token_ids)
        logits = model(token_ids[:, :-1])
    targets = token_ids[:, 1:]
    target_probabilities = torch.softmax(logits.float(), dim=-1).gather(
        -1,
        targets.unsqueeze(-1),
    ).squeeze(-1)
    accuracy = (logits.argmax(dim=-1) == targets).float().mean()
    return (
        float(loss.item()),
        float(accuracy.item()),
        float(target_probabilities.mean().item()),
        float(target_probabilities.min().item()),
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_bounded_real_amp_learning_proof(dtype: torch.dtype) -> None:
    require_cuda_amp(dtype)
    torch.manual_seed(20_260_813)
    device = torch.device("cuda")
    model = OmegaDecoderLM(small_config()).to(device)
    optimizer = build_adamw(
        model,
        AdamWConfig(
            lr=1e-2,
            betas=(0.9, 0.95),
            eps=1e-5,
            weight_decay=0.0,
        ),
    )
    batch = fixed_batch(device)
    scaler = scaler_for(dtype)
    initial_loss, _, _, _ = evaluate_targets(model, batch.token_ids, dtype)
    final_metrics = (initial_loss, 0.0, 0.0, 0.0)
    applied_updates = 0

    for step in range(1, 61):
        result = train_step(
            model,
            optimizer,
            batch.token_ids,
            max_grad_norm=1.0,
            amp_config=CudaAMPConfig(dtype),
            grad_scaler=scaler,
        )
        assert math.isfinite(result.loss)
        assert math.isfinite(result.grad_norm)
        assert result.optimizer_step_applied is True
        applied_updates += 1

        if step % 5 == 0:
            final_metrics = evaluate_targets(model, batch.token_ids, dtype)
            loss, accuracy, mean_probability, min_probability = final_metrics
            if (
                loss < initial_loss * 0.10
                and accuracy == 1.0
                and mean_probability > 0.95
                and min_probability > 0.90
            ):
                break

    final_loss, accuracy, mean_probability, min_probability = final_metrics
    assert applied_updates >= 2
    assert final_loss < initial_loss * 0.10
    assert accuracy == 1.0
    assert mean_probability > 0.95
    assert min_probability > 0.90
    assert_fp32_model_and_adam_state(model, optimizer)
    assert model.token_embedding.weight is model.lm_head.weight
