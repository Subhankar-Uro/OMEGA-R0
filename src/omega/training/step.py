"""One atomic optimization step for OMEGA language models."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor
from torch.nn.utils import clip_grad_norm_, get_total_norm
from torch.optim import Optimizer

from omega.model.model import OmegaDecoderLM
from omega.training.objective import next_token_loss
from omega.training.precision import CudaAMPConfig


@dataclass(frozen=True, slots=True)
class TrainStepResult:
    """Detached metrics produced by one atomic parameter update.

    ``loss`` is the scalar value from the pre-update forward pass.
    ``grad_norm`` is the global L2 norm before any clipping.
    ``was_clipped`` reports whether that norm exceeded ``max_grad_norm``.
    ``optimizer_step_applied`` distinguishes a successful parameter update
    from an FP16 GradScaler overflow skip. On a skipped update, ``grad_norm``
    may legitimately be infinite or NaN and ``was_clipped`` is false.
    """

    loss: float
    grad_norm: float
    was_clipped: bool
    optimizer_step_applied: bool = True


def _validate_max_grad_norm(max_grad_norm: float | None) -> float | None:
    """Return a normalized clipping threshold after side-effect-free checks."""

    if max_grad_norm is None:
        return None

    if (
        not isinstance(max_grad_norm, (int, float))
        or isinstance(max_grad_norm, bool)
    ):
        raise TypeError(
            "max_grad_norm must be an int, float, or None, "
            f"got {max_grad_norm!r}"
        )

    normalized_max_grad_norm = float(max_grad_norm)
    if (
        not math.isfinite(normalized_max_grad_norm)
        or normalized_max_grad_norm <= 0.0
    ):
        raise ValueError(
            "max_grad_norm must be finite and positive, "
            f"got {max_grad_norm}"
        )

    return normalized_max_grad_norm


def _optimizer_update_parameters(optimizer: Optimizer) -> list[Tensor]:
    """Return unique optimizer-owned trainable parameters having gradients."""

    update_parameters: list[Tensor] = []
    seen_parameter_ids: set[int] = set()

    for parameter_group in optimizer.param_groups:
        for parameter in parameter_group["params"]:
            parameter_id = id(parameter)
            if parameter_id in seen_parameter_ids:
                continue
            seen_parameter_ids.add(parameter_id)

            if parameter.requires_grad and parameter.grad is not None:
                update_parameters.append(parameter)

    return update_parameters


def _validate_amp_configuration(
    model: OmegaDecoderLM,
    optimizer: Optimizer,
    token_ids: Tensor,
    amp_config: CudaAMPConfig | None,
    grad_scaler: torch.amp.GradScaler | None,
) -> None:
    """Validate CUDA AMP invariants before the step has any side effects."""

    if amp_config is None:
        if grad_scaler is not None:
            raise ValueError(
                "grad_scaler requires a CudaAMPConfig"
            )
        return

    if not isinstance(amp_config, CudaAMPConfig):
        raise TypeError(
            "amp_config must be a CudaAMPConfig or None, "
            f"got {type(amp_config).__name__}"
        )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CudaAMPConfig requires CUDA, but CUDA is unavailable"
        )

    if amp_config.dtype == torch.bfloat16:
        if grad_scaler is not None:
            raise ValueError(
                "CUDA BF16 autocast must not use a GradScaler"
            )
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError(
                "CUDA BF16 autocast requires BF16 hardware support"
            )
    else:
        if grad_scaler is None:
            raise ValueError(
                "CUDA FP16 autocast requires a persistent caller-owned "
                "GradScaler"
            )
        if not isinstance(grad_scaler, torch.amp.GradScaler):
            raise TypeError(
                "grad_scaler must be a torch.amp.GradScaler, "
                f"got {type(grad_scaler).__name__}"
            )
        if not grad_scaler.is_enabled():
            raise ValueError(
                "CUDA FP16 autocast requires an enabled GradScaler"
            )

    model_parameters = list(model.parameters())
    trainable_parameters = [
        parameter
        for parameter in model_parameters
        if parameter.requires_grad
    ]
    if not trainable_parameters:
        raise RuntimeError(
            "CUDA AMP requires at least one trainable model parameter"
        )

    model_devices = {parameter.device for parameter in model_parameters}
    if len(model_devices) != 1:
        raise RuntimeError(
            "CUDA AMP requires all model parameters on one device"
        )
    model_device = next(iter(model_devices))
    if model_device.type != "cuda":
        raise RuntimeError(
            "CUDA AMP requires model parameters on a CUDA device, "
            f"got {model_device}"
        )

    non_fp32_model_parameters = [
        parameter
        for parameter in model_parameters
        if parameter.dtype != torch.float32
    ]
    if non_fp32_model_parameters:
        raise RuntimeError(
            "CUDA AMP requires every model parameter to remain torch.float32"
        )

    optimizer_parameters = [
        parameter
        for parameter_group in optimizer.param_groups
        for parameter in parameter_group["params"]
        if parameter.requires_grad
    ]
    if optimizer_parameters and any(
        parameter.device != model_device
        for parameter in optimizer_parameters
    ):
        raise RuntimeError(
            "CUDA AMP requires optimizer-owned trainable parameters on the "
            "model CUDA device"
        )

    if not isinstance(token_ids, Tensor):
        raise TypeError(
            "CUDA AMP token_ids must be a torch.Tensor, "
            f"got {type(token_ids).__name__}"
        )
    if token_ids.device != model_device:
        raise RuntimeError(
            "CUDA AMP requires token_ids on the model CUDA device, "
            f"got {token_ids.device} and {model_device}"
        )


def _strict_gradient_norm(
    update_parameters: list[Tensor],
    max_grad_norm: float | None,
) -> Tensor:
    """Return the strict pre-clipping norm used by FP32 and BF16."""

    if max_grad_norm is None:
        gradients = [
            parameter.grad
            for parameter in update_parameters
            if parameter.grad is not None
        ]
        return get_total_norm(
            gradients,
            norm_type=2.0,
            error_if_nonfinite=True,
        )

    return clip_grad_norm_(
        update_parameters,
        max_grad_norm,
        norm_type=2.0,
        error_if_nonfinite=True,
    )


def _fp16_gradient_norm(
    update_parameters: list[Tensor],
    max_grad_norm: float | None,
) -> tuple[Tensor, bool]:
    """Measure unscaled FP16 gradients and clip only a finite norm."""

    gradients = [
        parameter.grad
        for parameter in update_parameters
        if parameter.grad is not None
    ]
    total_norm = get_total_norm(
        gradients,
        norm_type=2.0,
        error_if_nonfinite=False,
    )
    norm_is_finite = bool(torch.isfinite(total_norm).item())
    was_clipped = (
        norm_is_finite
        and max_grad_norm is not None
        and bool((total_norm > max_grad_norm).item())
    )

    if norm_is_finite and max_grad_norm is not None:
        clip_grad_norm_(
            update_parameters,
            max_grad_norm,
            norm_type=2.0,
            error_if_nonfinite=True,
        )

    return total_norm, was_clipped


def _scaled_optimizer_step(
    optimizer: Optimizer,
    grad_scaler: torch.amp.GradScaler,
) -> bool:
    """Apply or skip one scaled update and report actual optimizer execution.

    Unexpected exceptions from the optimizer or scaler propagate. No rollback
    is attempted, so a run encountering such an exception is unsafe to resume
    without future trainer-level recovery logic.
    """

    optimizer_step_applied = False

    def record_optimizer_step(
        _optimizer: Optimizer,
        _args: tuple[Any, ...],
        _kwargs: dict[str, Any],
    ) -> None:
        nonlocal optimizer_step_applied
        optimizer_step_applied = True

    handle = optimizer.register_step_post_hook(record_optimizer_step)
    try:
        grad_scaler.step(optimizer)
    finally:
        handle.remove()

    grad_scaler.update()
    return optimizer_step_applied


def train_step(
    model: OmegaDecoderLM,
    optimizer: Optimizer,
    token_ids: Tensor,
    *,
    start_pos: int = 0,
    max_grad_norm: float | None = None,
    amp_config: CudaAMPConfig | None = None,
    grad_scaler: torch.amp.GradScaler | None = None,
) -> TrainStepResult:
    """Apply one causal-loss optimization step using an existing optimizer.

    The caller owns model train/eval mode and optimizer construction. Gradient
    norm measurement and clipping cover the unique gradient-bearing trainable
    parameters owned by ``optimizer``. Absence of ``amp_config`` preserves the
    ordinary FP32 path. CUDA BF16 uses autocast with ordinary backward, while
    CUDA FP16 requires a persistent caller-owned ``GradScaler``.
    """

    normalized_max_grad_norm = _validate_max_grad_norm(max_grad_norm)
    _validate_amp_configuration(
        model,
        optimizer,
        token_ids,
        amp_config,
        grad_scaler,
    )

    optimizer.zero_grad(set_to_none=True)

    if amp_config is None:
        loss = next_token_loss(
            model,
            token_ids,
            start_pos=start_pos,
        )
    else:
        with torch.autocast(
            device_type="cuda",
            dtype=amp_config.dtype,
        ):
            loss = next_token_loss(
                model,
                token_ids,
                start_pos=start_pos,
            )
    if not torch.isfinite(loss).item():
        raise FloatingPointError(
            "train_step requires a finite loss before backward"
        )

    uses_fp16_scaling = (
        amp_config is not None
        and amp_config.dtype == torch.float16
    )
    if uses_fp16_scaling:
        if grad_scaler is None:
            raise AssertionError("validated FP16 training requires a GradScaler")
        grad_scaler.scale(loss).backward()
    else:
        loss.backward()

    update_parameters = _optimizer_update_parameters(optimizer)
    if not update_parameters:
        raise RuntimeError(
            "train_step found no optimizer-owned trainable parameters "
            "with gradients"
        )

    if uses_fp16_scaling:
        if grad_scaler is None:
            raise AssertionError("validated FP16 training requires a GradScaler")
        grad_scaler.unscale_(optimizer)
        total_norm, was_clipped = _fp16_gradient_norm(
            update_parameters,
            normalized_max_grad_norm,
        )
        optimizer_step_applied = _scaled_optimizer_step(
            optimizer,
            grad_scaler,
        )
    else:
        total_norm = _strict_gradient_norm(
            update_parameters,
            normalized_max_grad_norm,
        )
        optimizer.step()
        optimizer_step_applied = True
        was_clipped = (
            normalized_max_grad_norm is not None
            and bool((total_norm > normalized_max_grad_norm).item())
        )

    loss_value = float(loss.detach().item())
    grad_norm = float(total_norm.detach().item())

    return TrainStepResult(
        loss=loss_value,
        grad_norm=grad_norm,
        was_clipped=was_clipped,
        optimizer_step_applied=optimizer_step_applied,
    )
