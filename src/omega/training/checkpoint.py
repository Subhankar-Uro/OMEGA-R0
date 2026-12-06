"""Versioned training-resume checkpoints for OMEGA-R0-A.

This module stores the mutable state needed to continue the current dense
training baseline at a legal boundary between optimizer attempts. It is not a
model export format and does not own trainer, dataset, sampler, distributed, or
gradient-accumulation state.

The caller must not save concurrently with an optimizer or GradScaler update.
After an exception from ``optimizer.step``, ``GradScaler.step``, or
``GradScaler.update`` that may have mutated state, a future trainer must treat
the run as fatal and must not checkpoint it.

Exact CUDA restoration requires the same visible device count and recorded
device index. This cannot prove physical-device identity when
``CUDA_VISIBLE_DEVICES`` has been reordered.
"""

from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import torch
from torch import Tensor, nn

from omega.model.config import OmegaConfig
from omega.model.model import OmegaDecoderLM
from omega.training.optimizer import AdamWConfig, build_adamw
from omega.training.precision import CudaAMPConfig
from omega.training.schedule import (
    LRScheduleConfig,
    TokenLRScheduler,
    lr_multiplier_at_tokens,
)

FORMAT_VERSION = 1

PrecisionMode = Literal["fp32", "bf16", "fp16"]
DeviceType = Literal["cpu", "cuda"]

_TOP_LEVEL_KEYS = {"format_version", "producer", "run_config", "state"}
_PRODUCER_KEYS = {"torch_version", "cuda_version"}
_RUN_CONFIG_KEYS = {
    "model",
    "optimizer",
    "schedule",
    "precision",
    "device",
    "optimizer_group_parameter_names",
}
_PRECISION_KEYS = {"mode"}
_DEVICE_KEYS = {"type", "index"}
_STATE_KEYS = {
    "model",
    "optimizer",
    "scheduler",
    "grad_scaler",
    "rng",
}
_RNG_KEYS = {"torch_cpu", "torch_cuda"}
_CUDA_RNG_KEYS = {"device_count", "states"}
_MODEL_CONFIG_KEYS = {
    "vocab_size",
    "max_seq_len",
    "d_model",
    "n_layers",
    "n_heads",
    "n_kv_heads",
    "ffn_hidden_size",
    "rms_norm_eps",
    "initializer_std",
    "rope_theta",
    "dropout",
    "tie_word_embeddings",
}
_OPTIMIZER_CONFIG_KEYS = {"lr", "betas", "eps", "weight_decay"}
_SCHEDULE_CONFIG_KEYS = {
    "warmup_prediction_tokens",
    "total_prediction_tokens",
    "min_lr_ratio",
}
_TIED_EMBEDDING_KEY = "token_embedding.embedding.weight"
_TIED_HEAD_KEY = "lm_head.projection.weight"


@dataclass(slots=True, eq=False)
class TrainingCheckpoint:
    """Validated, loaded training checkpoint data.

    Instances are constructed after safe deserialization. This dataclass is
    never itself passed to :func:`torch.save`.
    """

    format_version: int
    torch_version: str
    cuda_version: str | None
    model_config: OmegaConfig
    optimizer_config: AdamWConfig
    schedule_config: LRScheduleConfig
    precision_mode: PrecisionMode
    device_type: DeviceType
    device_index: int | None
    optimizer_group_parameter_names: tuple[tuple[str, ...], ...]
    model_state: dict[str, Tensor]
    optimizer_state: dict[str, Any]
    scheduler_state: dict[str, Any]
    grad_scaler_state: dict[str, Any] | None
    torch_cpu_rng_state: Tensor
    torch_cuda_device_count: int | None
    torch_cuda_rng_states: tuple[Tensor, ...] | None

    @property
    def training_device(self) -> torch.device:
        """Return the exact training device recorded by the checkpoint."""

        if self.device_type == "cpu":
            return torch.device("cpu")
        assert self.device_index is not None
        return torch.device("cuda", self.device_index)


@dataclass(slots=True, eq=False)
class RestoredTrainingState:
    """New mutable training objects reconstructed from one checkpoint."""

    model: OmegaDecoderLM
    optimizer: torch.optim.AdamW
    scheduler: TokenLRScheduler
    amp_config: CudaAMPConfig | None
    grad_scaler: torch.amp.GradScaler | None


def _require_mapping(value: object, name: str) -> Mapping[object, object]:
    if not isinstance(value, Mapping):
        raise TypeError(
            f"{name} must be a mapping, got {type(value).__name__}"
        )
    return cast(Mapping[object, object], value)


def _require_exact_keys(
    mapping: Mapping[object, object],
    expected: set[str],
    name: str,
) -> None:
    actual = set(mapping)
    if actual != expected:
        raise ValueError(
            f"{name} must contain exactly {sorted(expected)!r}, "
            f"got {sorted(actual, key=repr)!r}"
        )


def _require_int(value: object, name: str, *, minimum: int | None = None) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer excluding bool")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")
    return value


def _require_real(value: object, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be a real number excluding bool")
    normalized = float(value)
    if not math.isfinite(normalized):
        raise ValueError(f"{name} must be finite, got {value}")
    return normalized


def _require_string(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    return value


def _serialize_model_config(config: OmegaConfig) -> dict[str, object]:
    return {
        "vocab_size": config.vocab_size,
        "max_seq_len": config.max_seq_len,
        "d_model": config.d_model,
        "n_layers": config.n_layers,
        "n_heads": config.n_heads,
        "n_kv_heads": config.n_kv_heads,
        "ffn_hidden_size": config.ffn_hidden_size,
        "rms_norm_eps": config.rms_norm_eps,
        "initializer_std": config.initializer_std,
        "rope_theta": config.rope_theta,
        "dropout": config.dropout,
        "tie_word_embeddings": config.tie_word_embeddings,
    }


def _parse_model_config(value: object) -> OmegaConfig:
    mapping = _require_mapping(value, "run_config['model']")
    _require_exact_keys(mapping, _MODEL_CONFIG_KEYS, "run_config['model']")
    tie_word_embeddings = mapping["tie_word_embeddings"]
    if not isinstance(tie_word_embeddings, bool):
        raise TypeError(
            "run_config['model']['tie_word_embeddings'] must be a bool"
        )
    return OmegaConfig(
        vocab_size=_require_int(
            mapping["vocab_size"], "model_config.vocab_size"
        ),
        max_seq_len=_require_int(
            mapping["max_seq_len"], "model_config.max_seq_len"
        ),
        d_model=_require_int(mapping["d_model"], "model_config.d_model"),
        n_layers=_require_int(mapping["n_layers"], "model_config.n_layers"),
        n_heads=_require_int(mapping["n_heads"], "model_config.n_heads"),
        n_kv_heads=_require_int(
            mapping["n_kv_heads"], "model_config.n_kv_heads"
        ),
        ffn_hidden_size=_require_int(
            mapping["ffn_hidden_size"], "model_config.ffn_hidden_size"
        ),
        rms_norm_eps=_require_real(
            mapping["rms_norm_eps"], "model_config.rms_norm_eps"
        ),
        initializer_std=_require_real(
            mapping["initializer_std"], "model_config.initializer_std"
        ),
        rope_theta=_require_real(
            mapping["rope_theta"], "model_config.rope_theta"
        ),
        dropout=_require_real(mapping["dropout"], "model_config.dropout"),
        tie_word_embeddings=tie_word_embeddings,
    )


def _serialize_optimizer_config(config: AdamWConfig) -> dict[str, object]:
    return {
        "lr": config.lr,
        "betas": config.betas,
        "eps": config.eps,
        "weight_decay": config.weight_decay,
    }


def _parse_optimizer_config(value: object) -> AdamWConfig:
    mapping = _require_mapping(value, "run_config['optimizer']")
    _require_exact_keys(
        mapping,
        _OPTIMIZER_CONFIG_KEYS,
        "run_config['optimizer']",
    )
    betas = mapping["betas"]
    if not isinstance(betas, tuple) or len(betas) != 2:
        raise ValueError("optimizer_config.betas must be a two-element tuple")
    return AdamWConfig(
        lr=_require_real(mapping["lr"], "optimizer_config.lr"),
        betas=(
            _require_real(betas[0], "optimizer_config.betas[0]"),
            _require_real(betas[1], "optimizer_config.betas[1]"),
        ),
        eps=_require_real(mapping["eps"], "optimizer_config.eps"),
        weight_decay=_require_real(
            mapping["weight_decay"], "optimizer_config.weight_decay"
        ),
    )


def _serialize_schedule_config(config: LRScheduleConfig) -> dict[str, object]:
    return {
        "warmup_prediction_tokens": config.warmup_prediction_tokens,
        "total_prediction_tokens": config.total_prediction_tokens,
        "min_lr_ratio": config.min_lr_ratio,
    }


def _parse_schedule_config(value: object) -> LRScheduleConfig:
    mapping = _require_mapping(value, "run_config['schedule']")
    _require_exact_keys(
        mapping,
        _SCHEDULE_CONFIG_KEYS,
        "run_config['schedule']",
    )
    return LRScheduleConfig(
        warmup_prediction_tokens=_require_int(
            mapping["warmup_prediction_tokens"],
            "schedule_config.warmup_prediction_tokens",
        ),
        total_prediction_tokens=_require_int(
            mapping["total_prediction_tokens"],
            "schedule_config.total_prediction_tokens",
        ),
        min_lr_ratio=_require_real(
            mapping["min_lr_ratio"], "schedule_config.min_lr_ratio"
        ),
    )


def _canonical_parameter_names(model: OmegaDecoderLM) -> dict[int, str]:
    names: dict[int, str] = {}
    for name, parameter in model.named_parameters():
        parameter_id = id(parameter)
        if parameter_id in names:
            raise RuntimeError(
                "deduplicated model.named_parameters() returned a duplicate "
                f"Parameter identity for {name!r}"
            )
        names[parameter_id] = name
    return names


def _optimizer_manifest(
    model: OmegaDecoderLM,
    optimizer: torch.optim.Optimizer,
) -> tuple[tuple[str, ...], ...]:
    canonical_names = _canonical_parameter_names(model)
    seen_ids: set[int] = set()
    groups: list[tuple[str, ...]] = []

    for group_index, group in enumerate(optimizer.param_groups):
        group_names: list[str] = []
        for parameter_index, parameter in enumerate(group["params"]):
            if not isinstance(parameter, nn.Parameter):
                raise TypeError(
                    "optimizer parameters must be nn.Parameter objects: "
                    f"group {group_index}, index {parameter_index}"
                )
            parameter_id = id(parameter)
            name = canonical_names.get(parameter_id)
            if name is None:
                raise ValueError(
                    "optimizer contains a Parameter not owned by the model: "
                    f"group {group_index}, index {parameter_index}"
                )
            if parameter_id in seen_ids:
                raise ValueError(
                    "optimizer contains a duplicate model Parameter identity: "
                    f"{name}"
                )
            seen_ids.add(parameter_id)
            group_names.append(name)
        groups.append(tuple(group_names))

    trainable_ids = {
        id(parameter)
        for parameter in model.parameters()
        if parameter.requires_grad
    }
    if seen_ids != trainable_ids:
        missing = sorted(
            canonical_names[parameter_id]
            for parameter_id in trainable_ids - seen_ids
        )
        extra = sorted(
            canonical_names[parameter_id]
            for parameter_id in seen_ids - trainable_ids
        )
        raise ValueError(
            "optimizer membership must exactly cover trainable model "
            f"Parameters; missing={missing!r}, non_trainable={extra!r}"
        )
    if not seen_ids:
        raise ValueError("checkpoint requires at least one trainable Parameter")
    return tuple(groups)


def _serialize_manifest(
    manifest: tuple[tuple[str, ...], ...],
) -> list[list[str]]:
    return [list(group) for group in manifest]


def _parse_manifest(value: object) -> tuple[tuple[str, ...], ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(
            "optimizer_group_parameter_names must be a non-empty list"
        )
    seen_names: set[str] = set()
    parsed: list[tuple[str, ...]] = []
    for group_index, group in enumerate(value):
        if not isinstance(group, list) or not group:
            raise ValueError(
                "each optimizer parameter-name group must be a non-empty list: "
                f"group {group_index}"
            )
        names: list[str] = []
        for parameter_index, name in enumerate(group):
            if not isinstance(name, str) or not name:
                raise ValueError(
                    "optimizer parameter names must be non-empty strings: "
                    f"group {group_index}, index {parameter_index}"
                )
            if name in seen_names:
                raise ValueError(
                    "optimizer parameter-name manifest contains a duplicate: "
                    f"{name}"
                )
            seen_names.add(name)
            names.append(name)
        parsed.append(tuple(names))
    return tuple(parsed)


def _model_device(model: OmegaDecoderLM) -> tuple[DeviceType, int | None]:
    parameters = list(model.parameters())
    if not parameters:
        raise ValueError("checkpoint requires model Parameters")
    devices = {parameter.device for parameter in parameters}
    if len(devices) != 1:
        raise ValueError(
            "checkpoint requires all model Parameters on one training device"
        )
    device = next(iter(devices))
    if device.type == "cpu":
        return "cpu", None
    if device.type == "cuda":
        index = device.index
        if index is None:
            index = torch.cuda.current_device()
        return "cuda", index
    raise ValueError(
        "checkpoint supports only CPU or CUDA training devices, "
        f"got {device}"
    )


def _precision_mode(
    amp_config: CudaAMPConfig | None,
    grad_scaler: torch.amp.GradScaler | None,
    device_type: DeviceType,
) -> tuple[PrecisionMode, dict[str, Any] | None]:
    if amp_config is None:
        if grad_scaler is not None:
            raise ValueError("FP32 checkpoint must not have a GradScaler")
        return "fp32", None
    if not isinstance(amp_config, CudaAMPConfig):
        raise TypeError(
            "amp_config must be a CudaAMPConfig or None, "
            f"got {type(amp_config).__name__}"
        )
    if device_type != "cuda":
        raise ValueError("BF16/FP16 checkpoints require a CUDA training device")
    if amp_config.dtype == torch.bfloat16:
        if grad_scaler is not None:
            raise ValueError("BF16 checkpoint must not have a GradScaler")
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 checkpoint requires CUDA BF16 support")
        return "bf16", None
    if grad_scaler is None:
        raise ValueError("FP16 checkpoint requires a persistent GradScaler")
    if not isinstance(grad_scaler, torch.amp.GradScaler):
        raise TypeError(
            "grad_scaler must be a torch.amp.GradScaler, "
            f"got {type(grad_scaler).__name__}"
        )
    if not grad_scaler.is_enabled():
        raise ValueError("FP16 checkpoint requires an enabled GradScaler")
    scaler_state = grad_scaler.state_dict()
    if not isinstance(scaler_state, Mapping) or not scaler_state:
        raise ValueError("FP16 GradScaler state must be a non-empty mapping")
    return "fp16", dict(scaler_state)


def _validate_model_policy(model: OmegaDecoderLM) -> None:
    if not isinstance(model.config, OmegaConfig):
        raise TypeError(
            "model.config must be an OmegaConfig, "
            f"got {type(model.config).__name__}"
        )
    actually_tied = model.token_embedding.weight is model.lm_head.weight
    if model.config.tie_word_embeddings != actually_tied:
        raise ValueError(
            "OmegaConfig tie_word_embeddings does not match live Parameter "
            "identity"
        )
    non_fp32 = [
        name
        for name, parameter in model.named_parameters()
        if parameter.dtype != torch.float32
    ]
    if non_fp32:
        raise ValueError(
            "OMEGA-R0-A training checkpoints require FP32 model Parameters; "
            f"non-FP32={non_fp32!r}"
        )


def _group_settings_without_lr(group: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in group.items()
        if key not in {"params", "lr", "initial_lr"}
    }


def _validate_optimizer_policy(
    model: OmegaDecoderLM,
    optimizer: torch.optim.AdamW,
    optimizer_config: AdamWConfig,
    manifest: tuple[tuple[str, ...], ...],
) -> None:
    expected = build_adamw(model, optimizer_config)
    expected_manifest = _optimizer_manifest(model, expected)
    if manifest != expected_manifest:
        raise ValueError(
            "optimizer group/order membership does not match build_adamw policy"
        )
    if len(optimizer.param_groups) != len(expected.param_groups):
        raise ValueError("optimizer group count does not match build_adamw policy")
    for index, (actual_group, expected_group) in enumerate(
        zip(optimizer.param_groups, expected.param_groups, strict=True)
    ):
        actual_settings = _group_settings_without_lr(actual_group)
        expected_settings = _group_settings_without_lr(expected_group)
        if actual_settings != expected_settings:
            raise ValueError(
                "optimizer group settings do not match build_adamw policy: "
                f"group {index}"
            )
    optimizer_ids = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }
    unknown_state = [
        parameter
        for parameter in optimizer.state
        if id(parameter) not in optimizer_ids
    ]
    if unknown_state:
        raise ValueError("optimizer state contains Parameters outside its groups")


def _validate_scheduler_policy(
    scheduler: TokenLRScheduler,
    optimizer: torch.optim.AdamW,
    optimizer_config: AdamWConfig,
    schedule_config: LRScheduleConfig,
) -> dict[str, int]:
    if scheduler._optimizer is not optimizer:
        raise ValueError("scheduler is not bound to the supplied optimizer")
    if scheduler._config != schedule_config:
        raise ValueError(
            "scheduler configuration does not match supplied schedule_config"
        )
    if scheduler.pending_prediction_count is not None:
        raise RuntimeError(
            "cannot save a training checkpoint while a scheduler update is "
            "pending"
        )
    scheduler_state = scheduler.state_dict()
    trained_tokens = scheduler_state["trained_prediction_tokens"]
    expected_bases = tuple(
        float(optimizer_config.lr) for _ in optimizer.param_groups
    )
    if scheduler.base_learning_rates != expected_bases:
        raise ValueError(
            "scheduler base learning rates do not match AdamWConfig.lr"
        )
    multiplier = lr_multiplier_at_tokens(trained_tokens, schedule_config)
    expected_lrs = tuple(base * multiplier for base in expected_bases)
    if scheduler.learning_rates != expected_lrs:
        raise ValueError(
            "scheduler learning rates do not match saved schedule configuration"
        )
    optimizer_lrs = tuple(float(group["lr"]) for group in optimizer.param_groups)
    if optimizer_lrs != scheduler.learning_rates:
        raise ValueError("scheduler and optimizer learning rates disagree")
    if scheduler.scheduled_prediction_tokens != trained_tokens:
        raise ValueError("idle scheduler coordinate does not match durable progress")
    return scheduler_state


def _validate_tied_logical_state(
    model_config: OmegaConfig,
    model_state: Mapping[str, Tensor],
) -> None:
    if not model_config.tie_word_embeddings:
        return
    embedding = model_state.get(_TIED_EMBEDDING_KEY)
    head = model_state.get(_TIED_HEAD_KEY)
    if not isinstance(embedding, Tensor) or not isinstance(head, Tensor):
        raise TypeError(
            "tied model state must contain tensor embedding and LM-head entries"
        )
    if not torch.equal(embedding, head):
        raise ValueError(
            "tied embedding and LM-head logical checkpoint tensors disagree"
        )


def _plain_data(value: object, name: str) -> Any:
    """Copy surrounding containers while rejecting unsafe payload objects."""

    if isinstance(value, Tensor):
        return value
    if value is None or type(value) in {bool, int, float, str}:
        return value
    if isinstance(value, Mapping):
        return {
            _plain_data(key, f"{name} key"): _plain_data(
                item, f"{name}[{key!r}]"
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            _plain_data(item, f"{name}[{index}]")
            for index, item in enumerate(value)
        ]
    if isinstance(value, tuple):
        return tuple(
            _plain_data(item, f"{name}[{index}]")
            for index, item in enumerate(value)
        )
    raise TypeError(
        f"{name} contains unsupported serialized type "
        f"{type(value).__name__}"
    )


def _build_payload(
    *,
    model: OmegaDecoderLM,
    optimizer: torch.optim.AdamW,
    scheduler: TokenLRScheduler,
    optimizer_config: AdamWConfig,
    schedule_config: LRScheduleConfig,
    amp_config: CudaAMPConfig | None,
    grad_scaler: torch.amp.GradScaler | None,
) -> dict[str, Any]:
    if not isinstance(model, OmegaDecoderLM):
        raise TypeError(
            "model must be an OmegaDecoderLM, "
            f"got {type(model).__name__}"
        )
    if not isinstance(optimizer, torch.optim.AdamW):
        raise TypeError(
            "optimizer must be a torch.optim.AdamW, "
            f"got {type(optimizer).__name__}"
        )
    if not isinstance(scheduler, TokenLRScheduler):
        raise TypeError(
            "scheduler must be a TokenLRScheduler, "
            f"got {type(scheduler).__name__}"
        )
    if not isinstance(optimizer_config, AdamWConfig):
        raise TypeError(
            "optimizer_config must be an AdamWConfig, "
            f"got {type(optimizer_config).__name__}"
        )
    if not isinstance(schedule_config, LRScheduleConfig):
        raise TypeError(
            "schedule_config must be an LRScheduleConfig, "
            f"got {type(schedule_config).__name__}"
        )

    _validate_model_policy(model)
    device_type, device_index = _model_device(model)
    manifest = _optimizer_manifest(model, optimizer)
    _validate_optimizer_policy(
        model,
        optimizer,
        optimizer_config,
        manifest,
    )
    scheduler_state = _validate_scheduler_policy(
        scheduler,
        optimizer,
        optimizer_config,
        schedule_config,
    )
    precision_mode, scaler_state = _precision_mode(
        amp_config,
        grad_scaler,
        device_type,
    )

    model_state = dict(model.state_dict())
    _validate_tied_logical_state(model.config, model_state)
    cuda_rng: dict[str, object] | None = None
    if device_type == "cuda":
        cuda_states = torch.cuda.get_rng_state_all()
        cuda_rng = {
            "device_count": torch.cuda.device_count(),
            "states": cuda_states,
        }

    payload: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "producer": {
            "torch_version": str(torch.__version__),
            "cuda_version": torch.version.cuda,
        },
        "run_config": {
            "model": _serialize_model_config(model.config),
            "optimizer": _serialize_optimizer_config(optimizer_config),
            "schedule": _serialize_schedule_config(schedule_config),
            "precision": {"mode": precision_mode},
            "device": {"type": device_type, "index": device_index},
            "optimizer_group_parameter_names": _serialize_manifest(manifest),
        },
        "state": {
            "model": model_state,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler_state,
            "grad_scaler": scaler_state,
            "rng": {
                "torch_cpu": torch.random.get_rng_state(),
                "torch_cuda": cuda_rng,
            },
        },
    }
    return cast(dict[str, Any], _plain_data(payload, "checkpoint payload"))


def _best_effort_fsync_directory(directory: Path) -> None:
    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    try:
        file_descriptor = os.open(directory, flags)
    except OSError:
        return
    try:
        try:
            os.fsync(file_descriptor)
        except OSError:
            pass
    finally:
        os.close(file_descriptor)


def save_training_checkpoint(
    path: str | os.PathLike[str],
    *,
    model: OmegaDecoderLM,
    optimizer: torch.optim.AdamW,
    scheduler: TokenLRScheduler,
    optimizer_config: AdamWConfig,
    schedule_config: LRScheduleConfig,
    amp_config: CudaAMPConfig | None = None,
    grad_scaler: torch.amp.GradScaler | None = None,
) -> None:
    """Atomically save one exact training-resume checkpoint.

    The destination parent must already exist. Validation completes before a
    temporary file is opened. A failure before ``os.replace`` leaves any
    previous destination untouched and triggers best-effort temporary cleanup.
    """

    destination = Path(path)
    parent = destination.parent
    if not parent.is_dir():
        raise FileNotFoundError(
            f"checkpoint parent directory does not exist: {parent}"
        )
    if destination.exists() and destination.is_dir():
        raise IsADirectoryError(f"checkpoint destination is a directory: {path}")

    payload = _build_payload(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        optimizer_config=optimizer_config,
        schedule_config=schedule_config,
        amp_config=amp_config,
        grad_scaler=grad_scaler,
    )

    temporary_path: Path | None = None
    replaced = False
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            torch.save(payload, temporary_file)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        os.replace(temporary_path, destination)
        replaced = True
        _best_effort_fsync_directory(parent)
    finally:
        if not replaced and temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass


def _parse_precision(value: object) -> PrecisionMode:
    mapping = _require_mapping(value, "run_config['precision']")
    _require_exact_keys(mapping, _PRECISION_KEYS, "run_config['precision']")
    mode = mapping["mode"]
    if mode not in {"fp32", "bf16", "fp16"}:
        raise ValueError(
            "run_config['precision']['mode'] must be 'fp32', 'bf16', or "
            "'fp16'"
        )
    return cast(PrecisionMode, mode)


def _parse_device(value: object) -> tuple[DeviceType, int | None]:
    mapping = _require_mapping(value, "run_config['device']")
    _require_exact_keys(mapping, _DEVICE_KEYS, "run_config['device']")
    device_type = mapping["type"]
    device_index = mapping["index"]
    if device_type == "cpu":
        if device_index is not None:
            raise ValueError("CPU checkpoint device index must be None")
        return "cpu", None
    if device_type == "cuda":
        return "cuda", _require_int(
            device_index,
            "run_config['device']['index']",
            minimum=0,
        )
    raise ValueError("checkpoint device type must be 'cpu' or 'cuda'")


def _validate_rng_tensor(value: object, name: str) -> Tensor:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if value.dtype != torch.uint8:
        raise ValueError(f"{name} must have dtype torch.uint8")
    if value.layout is not torch.strided or value.ndim != 1 or value.numel() == 0:
        raise ValueError(f"{name} must be a non-empty rank-1 strided tensor")
    return value.detach().cpu().clone()


def _parse_model_state(value: object) -> dict[str, Tensor]:
    mapping = _require_mapping(value, "state['model']")
    parsed: dict[str, Tensor] = {}
    for key, tensor in mapping.items():
        if not isinstance(key, str) or not isinstance(tensor, Tensor):
            raise TypeError("state['model'] must map string keys to tensors")
        if tensor.dtype != torch.float32:
            raise ValueError("state['model'] tensors must have dtype torch.float32")
        parsed[key] = tensor
    if not parsed:
        raise ValueError("state['model'] must not be empty")
    return parsed


def _parse_native_mapping(value: object, name: str) -> dict[str, Any]:
    mapping = _require_mapping(value, name)
    if not all(isinstance(key, str) for key in mapping):
        raise ValueError(f"{name} must use string top-level keys")
    return cast(dict[str, Any], dict(mapping))


def _parse_loaded_payload(raw: object) -> TrainingCheckpoint:
    top_level = _require_mapping(raw, "checkpoint payload")
    _require_exact_keys(top_level, _TOP_LEVEL_KEYS, "checkpoint payload")

    format_version = _require_int(
        top_level["format_version"],
        "format_version",
    )
    if format_version != FORMAT_VERSION:
        raise ValueError(
            f"unsupported checkpoint format_version {format_version}; "
            f"expected {FORMAT_VERSION}"
        )

    producer = _require_mapping(top_level["producer"], "producer")
    _require_exact_keys(producer, _PRODUCER_KEYS, "producer")
    torch_version = _require_string(
        producer["torch_version"], "producer['torch_version']"
    )
    cuda_version_value = producer["cuda_version"]
    if cuda_version_value is not None and not isinstance(
        cuda_version_value, str
    ):
        raise ValueError("producer['cuda_version'] must be a string or None")
    cuda_version = cast(str | None, cuda_version_value)

    run_config = _require_mapping(top_level["run_config"], "run_config")
    _require_exact_keys(run_config, _RUN_CONFIG_KEYS, "run_config")
    model_config = _parse_model_config(run_config["model"])
    optimizer_config = _parse_optimizer_config(run_config["optimizer"])
    schedule_config = _parse_schedule_config(run_config["schedule"])
    precision_mode = _parse_precision(run_config["precision"])
    device_type, device_index = _parse_device(run_config["device"])
    manifest = _parse_manifest(run_config["optimizer_group_parameter_names"])

    if precision_mode in {"bf16", "fp16"} and device_type != "cuda":
        raise ValueError(f"{precision_mode} checkpoint requires CUDA device")

    state = _require_mapping(top_level["state"], "state")
    _require_exact_keys(state, _STATE_KEYS, "state")
    model_state = _parse_model_state(state["model"])
    optimizer_state = _parse_native_mapping(
        state["optimizer"], "state['optimizer']"
    )
    scheduler_state = _parse_native_mapping(
        state["scheduler"], "state['scheduler']"
    )

    scaler_value = state["grad_scaler"]
    grad_scaler_state: dict[str, Any] | None
    if precision_mode == "fp16":
        grad_scaler_state = _parse_native_mapping(
            scaler_value, "state['grad_scaler']"
        )
        if not grad_scaler_state:
            raise ValueError("FP16 GradScaler state must not be empty")
    else:
        if scaler_value is not None:
            raise ValueError(
                f"{precision_mode} checkpoint must have grad_scaler=None"
            )
        grad_scaler_state = None

    rng = _require_mapping(state["rng"], "state['rng']")
    _require_exact_keys(rng, _RNG_KEYS, "state['rng']")
    cpu_rng_state = _validate_rng_tensor(
        rng["torch_cpu"], "state['rng']['torch_cpu']"
    )
    try:
        torch.Generator(device="cpu").set_state(cpu_rng_state)
    except RuntimeError as error:
        raise ValueError("malformed Torch CPU RNG state") from error

    cuda_rng_value = rng["torch_cuda"]
    cuda_device_count: int | None = None
    cuda_rng_states: tuple[Tensor, ...] | None = None
    if device_type == "cpu":
        if cuda_rng_value is not None:
            raise ValueError("CPU checkpoint must have torch_cuda=None")
    else:
        cuda_rng = _require_mapping(
            cuda_rng_value, "state['rng']['torch_cuda']"
        )
        _require_exact_keys(
            cuda_rng,
            _CUDA_RNG_KEYS,
            "state['rng']['torch_cuda']",
        )
        cuda_device_count = _require_int(
            cuda_rng["device_count"],
            "state['rng']['torch_cuda']['device_count']",
            minimum=1,
        )
        if device_index is None or device_index >= cuda_device_count:
            raise ValueError(
                "saved CUDA training device index is outside saved device count"
            )
        states = cuda_rng["states"]
        if not isinstance(states, list):
            raise ValueError("CUDA RNG states must be a list")
        if len(states) != cuda_device_count:
            raise ValueError(
                "CUDA RNG state count must equal saved CUDA device_count"
            )
        cuda_rng_states = tuple(
            _validate_rng_tensor(
                item,
                f"state['rng']['torch_cuda']['states'][{index}]",
            )
            for index, item in enumerate(states)
        )

    _validate_tied_logical_state(model_config, model_state)
    return TrainingCheckpoint(
        format_version=format_version,
        torch_version=torch_version,
        cuda_version=cuda_version,
        model_config=model_config,
        optimizer_config=optimizer_config,
        schedule_config=schedule_config,
        precision_mode=precision_mode,
        device_type=device_type,
        device_index=device_index,
        optimizer_group_parameter_names=manifest,
        model_state=model_state,
        optimizer_state=optimizer_state,
        scheduler_state=scheduler_state,
        grad_scaler_state=grad_scaler_state,
        torch_cpu_rng_state=cpu_rng_state,
        torch_cuda_device_count=cuda_device_count,
        torch_cuda_rng_states=cuda_rng_states,
    )


def load_training_checkpoint(
    path: str | os.PathLike[str],
    *,
    map_location: str | torch.device = "cpu",
) -> TrainingCheckpoint:
    """Safely deserialize and validate a training checkpoint envelope.

    ``map_location`` changes tensor deserialization placement only. It does not
    change the recorded training device used by exact restoration.
    """

    raw = torch.load(
        path,
        map_location=map_location,
        weights_only=True,
    )
    return _parse_loaded_payload(raw)


def _validate_checkpoint_object(checkpoint: TrainingCheckpoint) -> None:
    if not isinstance(checkpoint, TrainingCheckpoint):
        raise TypeError(
            "checkpoint must be a TrainingCheckpoint, "
            f"got {type(checkpoint).__name__}"
        )
    if (
        not isinstance(checkpoint.format_version, int)
        or isinstance(checkpoint.format_version, bool)
        or checkpoint.format_version != FORMAT_VERSION
    ):
        raise ValueError("TrainingCheckpoint has invalid format_version")
    if not isinstance(checkpoint.model_config, OmegaConfig):
        raise TypeError("TrainingCheckpoint has invalid OmegaConfig")
    if not isinstance(checkpoint.optimizer_config, AdamWConfig):
        raise TypeError("TrainingCheckpoint has invalid AdamWConfig")
    if not isinstance(checkpoint.schedule_config, LRScheduleConfig):
        raise TypeError("TrainingCheckpoint has invalid LRScheduleConfig")
    if checkpoint.precision_mode not in {"fp32", "bf16", "fp16"}:
        raise ValueError("TrainingCheckpoint has invalid precision mode")
    if checkpoint.device_type not in {"cpu", "cuda"}:
        raise ValueError("TrainingCheckpoint has invalid device type")
    flattened = [
        name
        for group in checkpoint.optimizer_group_parameter_names
        for name in group
    ]
    if not flattened or len(flattened) != len(set(flattened)):
        raise ValueError("TrainingCheckpoint has invalid optimizer manifest")
    if checkpoint.precision_mode == "fp16":
        if not checkpoint.grad_scaler_state:
            raise ValueError("FP16 checkpoint requires GradScaler state")
    elif checkpoint.grad_scaler_state is not None:
        raise ValueError("FP32/BF16 checkpoint must not have GradScaler state")
    _validate_rng_tensor(
        checkpoint.torch_cpu_rng_state,
        "TrainingCheckpoint.torch_cpu_rng_state",
    )
    _validate_tied_logical_state(
        checkpoint.model_config,
        checkpoint.model_state,
    )


def _require_exact_runtime(checkpoint: TrainingCheckpoint) -> torch.device:
    if checkpoint.device_type == "cpu":
        if checkpoint.device_index is not None:
            raise ValueError("CPU TrainingCheckpoint device index must be None")
        if checkpoint.torch_cuda_rng_states is not None:
            raise ValueError("CPU TrainingCheckpoint must not contain CUDA RNG")
        return torch.device("cpu")

    if checkpoint.device_index is None or checkpoint.device_index < 0:
        raise ValueError("CUDA TrainingCheckpoint requires a device index")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "exact checkpoint restoration requires CUDA, but CUDA is unavailable"
        )
    saved_count = checkpoint.torch_cuda_device_count
    states = checkpoint.torch_cuda_rng_states
    if saved_count is None or states is None or len(states) != saved_count:
        raise ValueError("CUDA TrainingCheckpoint has malformed CUDA RNG state")
    current_count = torch.cuda.device_count()
    if current_count != saved_count:
        raise RuntimeError(
            "exact CUDA checkpoint restoration requires matching visible device "
            f"count: saved={saved_count}, current={current_count}"
        )
    if checkpoint.device_index >= current_count:
        raise RuntimeError(
            "saved CUDA training device index is not currently visible: "
            f"{checkpoint.device_index}"
        )
    if (
        checkpoint.precision_mode == "bf16"
        and not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("exact BF16 restoration requires CUDA BF16 support")
    return torch.device("cuda", checkpoint.device_index)


def _restore_trainability(
    model: OmegaDecoderLM,
    manifest: tuple[tuple[str, ...], ...],
) -> None:
    saved_names = {name for group in manifest for name in group}
    current = dict(model.named_parameters())
    unknown = sorted(saved_names - set(current))
    if unknown:
        raise ValueError(
            "optimizer manifest contains unknown model parameter names: "
            f"{unknown!r}"
        )
    for name, parameter in current.items():
        parameter.requires_grad_(name in saved_names)


def _validate_restored_optimizer(
    model: OmegaDecoderLM,
    optimizer: torch.optim.AdamW,
    manifest: tuple[tuple[str, ...], ...],
    expected_group_settings: tuple[dict[str, Any], ...],
) -> None:
    if _optimizer_manifest(model, optimizer) != manifest:
        raise ValueError("restored optimizer parameter manifest changed")
    if len(optimizer.param_groups) != len(expected_group_settings):
        raise ValueError("restored optimizer group count changed")
    for index, (group, expected) in enumerate(
        zip(optimizer.param_groups, expected_group_settings, strict=True)
    ):
        if _group_settings_without_lr(group) != expected:
            raise ValueError(
                "restored optimizer group settings disagree with AdamWConfig: "
                f"group {index}"
            )
    for parameter, state in optimizer.state.items():
        if parameter.dtype != torch.float32:
            raise ValueError("restored optimizer owns a non-FP32 Parameter")
        if not isinstance(state, Mapping):
            raise TypeError("restored AdamW parameter state must be a mapping")
        for key in ("exp_avg", "exp_avg_sq"):
            value = state.get(key)
            if value is not None and (
                not isinstance(value, Tensor) or value.dtype != torch.float32
            ):
                raise ValueError(f"restored AdamW {key} must be an FP32 tensor")
            if isinstance(value, Tensor) and (
                value.shape != parameter.shape
                or value.device != parameter.device
            ):
                raise ValueError(
                    f"restored AdamW {key} shape/device disagrees with Parameter"
                )


def _amp_config_for(mode: PrecisionMode) -> CudaAMPConfig | None:
    if mode == "fp32":
        return None
    if mode == "bf16":
        return CudaAMPConfig(torch.bfloat16)
    return CudaAMPConfig(torch.float16)


def _restore_rng_with_rollback(checkpoint: TrainingCheckpoint) -> None:
    previous_cpu = torch.random.get_rng_state().clone()
    previous_cuda: list[Tensor] | None = None
    if checkpoint.device_type == "cuda":
        previous_cuda = torch.cuda.get_rng_state_all()
    try:
        torch.random.set_rng_state(checkpoint.torch_cpu_rng_state)
        if checkpoint.torch_cuda_rng_states is not None:
            torch.cuda.set_rng_state_all(checkpoint.torch_cuda_rng_states)
    except Exception:
        with suppress(RuntimeError):
            torch.random.set_rng_state(previous_cpu)
        if previous_cuda is not None:
            with suppress(RuntimeError):
                torch.cuda.set_rng_state_all(previous_cuda)
        raise


def _restore_local_training_state(
    checkpoint: TrainingCheckpoint,
    device: torch.device,
) -> RestoredTrainingState:
    model = OmegaDecoderLM(checkpoint.model_config)
    _validate_tied_logical_state(
        checkpoint.model_config,
        checkpoint.model_state,
    )
    model.load_state_dict(
        checkpoint.model_state,
        strict=True,
        assign=False,
    )
    _restore_trainability(model, checkpoint.optimizer_group_parameter_names)
    model.to(device=device, dtype=torch.float32)

    actually_tied = model.token_embedding.weight is model.lm_head.weight
    if checkpoint.model_config.tie_word_embeddings != actually_tied:
        raise RuntimeError("model tying policy was not preserved during restore")

    optimizer = build_adamw(model, checkpoint.optimizer_config)
    manifest = _optimizer_manifest(model, optimizer)
    if manifest != checkpoint.optimizer_group_parameter_names:
        raise ValueError(
            "reconstructed optimizer group/order manifest disagrees with "
            "checkpoint"
        )
    expected_group_settings = tuple(
        _group_settings_without_lr(group)
        for group in optimizer.param_groups
    )
    scheduler = TokenLRScheduler(
        optimizer,
        checkpoint.schedule_config,
    )
    optimizer.load_state_dict(checkpoint.optimizer_state)
    _validate_restored_optimizer(
        model,
        optimizer,
        checkpoint.optimizer_group_parameter_names,
        expected_group_settings,
    )
    scheduler.load_state_dict(checkpoint.scheduler_state)

    amp_config = _amp_config_for(checkpoint.precision_mode)
    grad_scaler: torch.amp.GradScaler | None = None
    if checkpoint.precision_mode == "fp16":
        if checkpoint.grad_scaler_state is None:
            raise ValueError("FP16 checkpoint requires GradScaler state")
        grad_scaler = torch.amp.GradScaler("cuda")
        grad_scaler.load_state_dict(checkpoint.grad_scaler_state)
        if not grad_scaler.is_enabled():
            raise RuntimeError("restored FP16 GradScaler is not enabled")

    expected_multiplier = lr_multiplier_at_tokens(
        scheduler.trained_prediction_tokens,
        checkpoint.schedule_config,
    )
    expected_lrs = tuple(
        float(checkpoint.optimizer_config.lr) * expected_multiplier
        for _ in optimizer.param_groups
    )
    if scheduler.learning_rates != expected_lrs:
        raise ValueError("restored scheduler learning rates are inconsistent")
    if scheduler.pending_prediction_count is not None:
        raise ValueError("restored scheduler unexpectedly has a pending update")
    if any(parameter.grad is not None for parameter in model.parameters()):
        raise ValueError("restored model unexpectedly contains gradient state")

    if checkpoint.device_type == "cuda":
        assert checkpoint.torch_cuda_rng_states is not None
        for index, state in enumerate(checkpoint.torch_cuda_rng_states):
            try:
                torch.Generator(device=f"cuda:{index}").set_state(state)
            except RuntimeError as error:
                raise ValueError(
                    f"malformed Torch CUDA RNG state for device {index}"
                ) from error

    model.train()
    return RestoredTrainingState(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        amp_config=amp_config,
        grad_scaler=grad_scaler,
    )


def restore_training_state(
    checkpoint: TrainingCheckpoint,
) -> RestoredTrainingState:
    """Reconstruct new training objects on the saved exact training device."""

    _validate_checkpoint_object(checkpoint)
    device = _require_exact_runtime(checkpoint)
    cuda_devices = (
        list(range(torch.cuda.device_count()))
        if checkpoint.device_type == "cuda"
        else []
    )

    # Model construction consumes the default CPU generator. Keep all local
    # reconstruction inside a fork so failures leave the caller's RNG
    # trajectory unchanged. The saved checkpoint RNG is committed afterward.
    with torch.random.fork_rng(devices=cuda_devices):
        restored = _restore_local_training_state(checkpoint, device)

    _restore_rng_with_rollback(checkpoint)
    return restored
