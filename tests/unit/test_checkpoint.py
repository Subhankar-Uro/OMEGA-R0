"""Tests for versioned OMEGA-R0-A training-resume checkpoints."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
import torch
from torch import Tensor

import omega.training.checkpoint as checkpoint_module
from omega.model.config import OmegaConfig
from omega.model.model import OmegaDecoderLM
from omega.training.batch import TrainingBatch
from omega.training.checkpoint import (
    FORMAT_VERSION,
    RestoredTrainingState,
    TrainingCheckpoint,
    load_training_checkpoint,
    restore_training_state,
    save_training_checkpoint,
)
from omega.training.optimizer import AdamWConfig, build_adamw
from omega.training.precision import CudaAMPConfig
from omega.training.schedule import LRScheduleConfig, TokenLRScheduler
from omega.training.step import TrainStepResult, train_step


@dataclass(slots=True)
class TrainingParts:
    """Small live training state used by checkpoint tests."""

    model: OmegaDecoderLM
    optimizer: torch.optim.AdamW
    scheduler: TokenLRScheduler
    optimizer_config: AdamWConfig
    schedule_config: LRScheduleConfig
    batch: TrainingBatch
    amp_config: CudaAMPConfig | None = None
    grad_scaler: torch.amp.GradScaler | None = None


def small_config(
    *,
    tie_word_embeddings: bool = True,
    dropout: float = 0.0,
) -> OmegaConfig:
    """Return a small checkpoint-capable R0-A configuration."""

    return OmegaConfig(
        vocab_size=32,
        max_seq_len=16,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        ffn_hidden_size=128,
        dropout=dropout,
        tie_word_embeddings=tie_word_embeddings,
    )


def fixed_batch(device: str | torch.device = "cpu") -> TrainingBatch:
    """Return a deterministic two-sequence causal batch."""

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


def make_parts(
    *,
    device: str | torch.device = "cpu",
    tie_word_embeddings: bool = True,
    dropout: float = 0.0,
    precision: str = "fp32",
) -> TrainingParts:
    """Construct one small legal live training state."""

    selected_device = torch.device(device)
    model = OmegaDecoderLM(
        small_config(
            tie_word_embeddings=tie_word_embeddings,
            dropout=dropout,
        )
    ).to(device=selected_device, dtype=torch.float32)
    optimizer_config = AdamWConfig(
        lr=1e-3,
        betas=(0.85, 0.97),
        eps=3e-6,
        weight_decay=0.12,
    )
    schedule_config = LRScheduleConfig(
        warmup_prediction_tokens=32,
        total_prediction_tokens=160,
        min_lr_ratio=0.2,
    )
    optimizer = build_adamw(model, optimizer_config)
    scheduler = TokenLRScheduler(optimizer, schedule_config)
    amp_config: CudaAMPConfig | None = None
    scaler: torch.amp.GradScaler | None = None
    if precision == "bf16":
        amp_config = CudaAMPConfig(torch.bfloat16)
    elif precision == "fp16":
        amp_config = CudaAMPConfig(torch.float16)
        scaler = torch.amp.GradScaler(
            "cuda",
            init_scale=128.0,
            growth_interval=100,
        )
    elif precision != "fp32":
        raise AssertionError(f"unsupported test precision {precision}")
    return TrainingParts(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        optimizer_config=optimizer_config,
        schedule_config=schedule_config,
        batch=fixed_batch(selected_device),
        amp_config=amp_config,
        grad_scaler=scaler,
    )


def apply_scheduled_update(parts: TrainingParts) -> TrainStepResult:
    """Perform one scheduler-coordinated optimizer attempt."""

    parts.scheduler.prepare_update(parts.batch.prediction_count)
    result = train_step(
        parts.model,
        parts.optimizer,
        parts.batch.token_ids,
        max_grad_norm=1.0,
        amp_config=parts.amp_config,
        grad_scaler=parts.grad_scaler,
    )
    if result.optimizer_step_applied:
        parts.scheduler.commit_update()
    else:
        parts.scheduler.cancel_update()
    return result


def save_parts(path: Path, parts: TrainingParts) -> None:
    """Save one test state through the production checkpoint API."""

    save_training_checkpoint(
        path,
        model=parts.model,
        optimizer=parts.optimizer,
        scheduler=parts.scheduler,
        optimizer_config=parts.optimizer_config,
        schedule_config=parts.schedule_config,
        amp_config=parts.amp_config,
        grad_scaler=parts.grad_scaler,
    )


def resumed_parts(restored: RestoredTrainingState, source: TrainingParts) -> TrainingParts:
    """Wrap restored objects so the ordinary update helper can continue them."""

    return TrainingParts(
        model=restored.model,
        optimizer=restored.optimizer,
        scheduler=restored.scheduler,
        optimizer_config=source.optimizer_config,
        schedule_config=source.schedule_config,
        batch=fixed_batch(restored.model.token_embedding.weight.device),
        amp_config=restored.amp_config,
        grad_scaler=restored.grad_scaler,
    )


def canonical_manifest(
    model: OmegaDecoderLM,
    optimizer: torch.optim.Optimizer,
) -> tuple[tuple[str, ...], ...]:
    """Return canonical optimizer membership without serialized integer IDs."""

    names = {id(parameter): name for name, parameter in model.named_parameters()}
    return tuple(
        tuple(names[id(parameter)] for parameter in group["params"])
        for group in optimizer.param_groups
    )


def assert_nested_equal(actual: Any, expected: Any) -> None:
    """Compare native state mappings exactly, including tensors."""

    if isinstance(expected, Tensor):
        assert isinstance(actual, Tensor)
        assert torch.equal(actual, expected)
    elif isinstance(expected, Mapping):
        assert isinstance(actual, Mapping)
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


def assert_model_state_exact(
    first: OmegaDecoderLM,
    second: OmegaDecoderLM,
) -> None:
    """Require exact state equality by logical model key."""

    first_state = first.state_dict()
    second_state = second.state_dict()
    assert first_state.keys() == second_state.keys()
    for key in first_state:
        assert torch.equal(first_state[key], second_state[key]), key


def optimizer_state_by_name(
    model: OmegaDecoderLM,
    optimizer: torch.optim.Optimizer,
) -> dict[str, Mapping[str, Any]]:
    """Index live optimizer state by canonical model name."""

    names = {id(parameter): name for name, parameter in model.named_parameters()}
    return {
        names[id(parameter)]: state
        for parameter, state in optimizer.state.items()
    }


def raw_payload(path: Path) -> dict[str, Any]:
    """Load the plain serialized payload for controlled corruption tests."""

    loaded = torch.load(path, map_location="cpu", weights_only=True)
    assert isinstance(loaded, dict)
    return loaded


def write_raw_payload(path: Path, payload: object) -> None:
    """Write a controlled raw payload used only by malformed-file tests."""

    torch.save(payload, path)


def test_v1_plain_schema_configs_metadata_manifest_and_safe_load(
    tmp_path: Path,
) -> None:
    torch.manual_seed(1001)
    parts = make_parts()
    apply_scheduled_update(parts)
    path = tmp_path / "checkpoint.pt"
    save_parts(path, parts)

    with mock.patch.object(
        checkpoint_module.torch,
        "load",
        wraps=torch.load,
    ) as load_spy:
        checkpoint = load_training_checkpoint(path)

    load_spy.assert_called_once_with(
        path,
        map_location="cpu",
        weights_only=True,
    )
    payload = raw_payload(path)
    assert set(payload) == {"format_version", "producer", "run_config", "state"}
    assert type(payload["format_version"]) is int
    assert payload["format_version"] == FORMAT_VERSION == 1
    assert set(payload["producer"]) == {"torch_version", "cuda_version"}
    assert set(payload["run_config"]) == {
        "model",
        "optimizer",
        "schedule",
        "precision",
        "device",
        "optimizer_group_parameter_names",
    }
    assert payload["run_config"]["precision"] == {"mode": "fp32"}
    assert payload["run_config"]["device"] == {"type": "cpu", "index": None}
    assert set(payload["state"]) == {
        "model",
        "optimizer",
        "scheduler",
        "grad_scaler",
        "rng",
    }
    assert payload["state"]["grad_scaler"] is None
    assert payload["state"]["rng"]["torch_cuda"] is None
    assert checkpoint.model_config == parts.model.config
    assert checkpoint.optimizer_config == parts.optimizer_config
    assert checkpoint.schedule_config == parts.schedule_config
    assert checkpoint.precision_mode == "fp32"
    assert checkpoint.training_device == torch.device("cpu")
    assert checkpoint.optimizer_group_parameter_names == canonical_manifest(
        parts.model,
        parts.optimizer,
    )
    flattened = [
        name
        for group in checkpoint.optimizer_group_parameter_names
        for name in group
    ]
    assert flattened.count("token_embedding.embedding.weight") == 1
    assert "lm_head.projection.weight" not in flattened


@pytest.mark.parametrize(
    ("mutation", "exception", "match"),
    [
        (lambda payload: [], TypeError, "mapping"),
        (
            lambda payload: {key: value for key, value in payload.items() if key != "state"},
            ValueError,
            "exactly",
        ),
        (
            lambda payload: {**payload, "extra": 1},
            ValueError,
            "exactly",
        ),
        (
            lambda payload: {**payload, "format_version": True},
            TypeError,
            "excluding bool",
        ),
        (
            lambda payload: {**payload, "format_version": 2},
            ValueError,
            "unsupported",
        ),
        (
            lambda payload: {
                **payload,
                "producer": {"torch_version": "test"},
            },
            ValueError,
            "producer.*exactly",
        ),
        (
            lambda payload: {
                **payload,
                "run_config": {
                    **payload["run_config"],
                    "precision": {"mode": "tf32"},
                },
            },
            ValueError,
            "mode",
        ),
        (
            lambda payload: {
                **payload,
                "run_config": {
                    **payload["run_config"],
                    "device": {"type": "cpu", "index": 0},
                },
            },
            ValueError,
            "index",
        ),
        (
            lambda payload: {
                **payload,
                "run_config": {
                    **payload["run_config"],
                    "optimizer_group_parameter_names": [["x"], ["x"]],
                },
            },
            ValueError,
            "duplicate",
        ),
        (
            lambda payload: {
                **payload,
                "state": {
                    **payload["state"],
                    "grad_scaler": {"scale": 1.0},
                },
            },
            ValueError,
            "grad_scaler=None",
        ),
        (
            lambda payload: {
                **payload,
                "state": {
                    **payload["state"],
                    "rng": {
                        "torch_cpu": torch.ones(4, dtype=torch.float32),
                        "torch_cuda": None,
                    },
                },
            },
            ValueError,
            "uint8",
        ),
    ],
    ids=[
        "non-mapping",
        "missing-top-level",
        "extra-top-level",
        "bool-version",
        "unknown-version",
        "producer-keys",
        "precision",
        "cpu-index",
        "manifest-duplicate",
        "fp32-scaler",
        "rng-dtype",
    ],
)
def test_malformed_project_schema_is_rejected(
    tmp_path: Path,
    mutation: Any,
    exception: type[Exception],
    match: str,
) -> None:
    parts = make_parts()
    valid_path = tmp_path / "valid.pt"
    malformed_path = tmp_path / "malformed.pt"
    save_parts(valid_path, parts)
    payload = raw_payload(valid_path)
    malformed = mutation(copy.deepcopy(payload))
    write_raw_payload(malformed_path, malformed)

    with pytest.raises(exception, match=match):
        load_training_checkpoint(malformed_path)


def test_producer_version_strings_are_diagnostic_not_restore_gates(
    tmp_path: Path,
) -> None:
    parts = make_parts()
    path = tmp_path / "checkpoint.pt"
    save_parts(path, parts)
    payload = raw_payload(path)
    payload["producer"] = {
        "torch_version": "different-torch-version",
        "cuda_version": "different-cuda-version",
    }
    write_raw_payload(path, payload)

    checkpoint = load_training_checkpoint(path)
    restored = restore_training_state(checkpoint)

    assert checkpoint.torch_version == "different-torch-version"
    assert checkpoint.cuda_version == "different-cuda-version"
    assert isinstance(restored.model, OmegaDecoderLM)


@pytest.mark.parametrize("tied", [True, False])
def test_tied_and_untied_model_restore_policy(tmp_path: Path, tied: bool) -> None:
    torch.manual_seed(1002)
    parts = make_parts(tie_word_embeddings=tied)
    apply_scheduled_update(parts)
    path = tmp_path / f"model-{tied}.pt"
    save_parts(path, parts)

    restored = restore_training_state(load_training_checkpoint(path))

    assert_model_state_exact(restored.model, parts.model)
    if tied:
        assert restored.model.token_embedding.weight is restored.model.lm_head.weight
    else:
        assert restored.model.token_embedding.weight is not restored.model.lm_head.weight


def test_conflicting_tied_logical_state_is_rejected_before_model_load(
    tmp_path: Path,
) -> None:
    parts = make_parts(tie_word_embeddings=True)
    path = tmp_path / "checkpoint.pt"
    save_parts(path, parts)
    payload = raw_payload(path)
    payload["state"]["model"]["lm_head.projection.weight"] = (
        payload["state"]["model"]["lm_head.projection.weight"].clone() + 1.0
    )
    write_raw_payload(path, payload)

    with pytest.raises(ValueError, match="logical checkpoint tensors disagree"):
        load_training_checkpoint(path)


def test_optimizer_manifest_trainability_and_state_restore(tmp_path: Path) -> None:
    torch.manual_seed(1003)
    parts = make_parts()
    frozen_names = {
        "blocks.0.attention.q_proj.weight",
        "blocks.0.attention_norm.weight",
    }
    for name, parameter in parts.model.named_parameters():
        if name in frozen_names:
            parameter.requires_grad_(False)
    parts.optimizer = build_adamw(parts.model, parts.optimizer_config)
    parts.scheduler = TokenLRScheduler(
        parts.optimizer,
        parts.schedule_config,
    )
    apply_scheduled_update(parts)
    source_manifest = canonical_manifest(parts.model, parts.optimizer)
    source_state = optimizer_state_by_name(parts.model, parts.optimizer)
    path = tmp_path / "checkpoint.pt"
    save_parts(path, parts)

    restored = restore_training_state(load_training_checkpoint(path))
    restored_manifest = canonical_manifest(restored.model, restored.optimizer)
    restored_state = optimizer_state_by_name(restored.model, restored.optimizer)

    assert restored_manifest == source_manifest
    assert {
        name
        for name, parameter in restored.model.named_parameters()
        if not parameter.requires_grad
    } == frozen_names
    assert len(restored.optimizer.param_groups) == 2
    assert [group["weight_decay"] for group in restored.optimizer.param_groups] == [
        parts.optimizer_config.weight_decay,
        0.0,
    ]
    assert [group["betas"] for group in restored.optimizer.param_groups] == [
        parts.optimizer_config.betas,
        parts.optimizer_config.betas,
    ]
    assert [group["eps"] for group in restored.optimizer.param_groups] == [
        parts.optimizer_config.eps,
        parts.optimizer_config.eps,
    ]
    assert restored_state.keys() == source_state.keys()
    for name in source_state:
        assert_nested_equal(restored_state[name], source_state[name])
    shared = restored.model.token_embedding.weight
    assert sum(parameter is shared for parameter in restored.optimizer.state) == 1


def test_scheduler_load_last_overwrites_serialized_optimizer_lr(
    tmp_path: Path,
) -> None:
    parts = make_parts()
    apply_scheduled_update(parts)
    path = tmp_path / "checkpoint.pt"
    save_parts(path, parts)
    payload = raw_payload(path)
    for group in payload["state"]["optimizer"]["param_groups"]:
        group["lr"] = 99.0
    write_raw_payload(path, payload)

    restored = restore_training_state(load_training_checkpoint(path))
    multiplier = checkpoint_module.lr_multiplier_at_tokens(
        parts.batch.prediction_count,
        parts.schedule_config,
    )
    expected_lr = parts.optimizer_config.lr * multiplier

    assert restored.scheduler.trained_prediction_tokens == parts.batch.prediction_count
    assert restored.scheduler.learning_rates == (expected_lr, expected_lr)
    assert [group["lr"] for group in restored.optimizer.param_groups] == [
        expected_lr,
        expected_lr,
    ]


def test_native_model_state_malformation_fails_during_new_object_restore(
    tmp_path: Path,
) -> None:
    parts = make_parts(tie_word_embeddings=False)
    path = tmp_path / "checkpoint.pt"
    save_parts(path, parts)
    payload = raw_payload(path)
    payload["state"]["model"]["final_norm.weight"] = torch.ones(3)
    write_raw_payload(path, payload)
    checkpoint = load_training_checkpoint(path)

    with pytest.raises(RuntimeError, match="size mismatch"):
        restore_training_state(checkpoint)


def test_pending_scheduler_rejected_before_destination_creation(
    tmp_path: Path,
) -> None:
    parts = make_parts()
    parts.scheduler.prepare_update(parts.batch.prediction_count)
    path = tmp_path / "pending.pt"

    with pytest.raises(RuntimeError, match="pending"):
        save_parts(path, parts)

    assert not path.exists()
    assert list(tmp_path.glob(".pending.pt.*.tmp")) == []


@pytest.mark.parametrize("mismatch", ["optimizer", "config"])
def test_scheduler_binding_and_configuration_mismatch_are_rejected(
    tmp_path: Path,
    mismatch: str,
) -> None:
    parts = make_parts()
    if mismatch == "optimizer":
        other_optimizer = build_adamw(parts.model, parts.optimizer_config)
        parts.scheduler = TokenLRScheduler(
            other_optimizer,
            parts.schedule_config,
        )
    else:
        parts.scheduler = TokenLRScheduler(
            parts.optimizer,
            LRScheduleConfig(32, 320, 0.2),
        )
    path = tmp_path / "mismatch.pt"

    with pytest.raises(ValueError, match="scheduler"):
        save_parts(path, parts)

    assert not path.exists()


def test_missing_parent_is_not_created(tmp_path: Path) -> None:
    parts = make_parts()
    path = tmp_path / "missing" / "child" / "checkpoint.pt"

    with pytest.raises(FileNotFoundError, match="parent directory"):
        save_parts(path, parts)

    assert not path.parent.exists()


def test_atomic_replacement_installs_new_checkpoint(tmp_path: Path) -> None:
    parts = make_parts()
    path = tmp_path / "checkpoint.pt"
    save_parts(path, parts)
    old_bytes = path.read_bytes()

    apply_scheduled_update(parts)
    save_parts(path, parts)
    checkpoint = load_training_checkpoint(path)

    assert path.read_bytes() != old_bytes
    assert checkpoint.scheduler_state == {
        "trained_prediction_tokens": parts.batch.prediction_count
    }
    assert list(tmp_path.glob(".checkpoint.pt.*.tmp")) == []


def test_failed_write_preserves_old_checkpoint_and_cleans_temporary_file(
    tmp_path: Path,
) -> None:
    parts = make_parts()
    path = tmp_path / "checkpoint.pt"
    save_parts(path, parts)
    old_bytes = path.read_bytes()
    apply_scheduled_update(parts)

    with (
        mock.patch.object(
            checkpoint_module.torch,
            "save",
            side_effect=OSError("controlled write failure"),
        ),
        mock.patch.object(
            checkpoint_module.os,
            "replace",
            wraps=checkpoint_module.os.replace,
        ) as replace_spy,
        pytest.raises(OSError, match="controlled write failure"),
    ):
        save_parts(path, parts)

    assert path.read_bytes() == old_bytes
    assert replace_spy.call_count == 0
    assert list(tmp_path.glob(".checkpoint.pt.*.tmp")) == []
    assert load_training_checkpoint(path).scheduler_state == {
        "trained_prediction_tokens": 0
    }


def test_gradients_are_not_restored(tmp_path: Path) -> None:
    parts = make_parts()
    apply_scheduled_update(parts)
    assert any(parameter.grad is not None for parameter in parts.model.parameters())
    path = tmp_path / "checkpoint.pt"
    save_parts(path, parts)

    restored = restore_training_state(load_training_checkpoint(path))

    assert all(parameter.grad is None for parameter in restored.model.parameters())


def test_cpu_rng_direct_trajectory_round_trip(tmp_path: Path) -> None:
    torch.manual_seed(1004)
    parts = make_parts()
    path = tmp_path / "checkpoint.pt"
    save_parts(path, parts)
    checkpoint = load_training_checkpoint(path)

    sequence_a = torch.rand(16)
    restore_training_state(checkpoint)
    sequence_b = torch.rand(16)

    assert torch.equal(sequence_a, sequence_b)


def test_exact_cpu_interrupted_and_resumed_training_trajectory(
    tmp_path: Path,
) -> None:
    torch.manual_seed(1005)
    source = make_parts(dropout=0.2)
    for _ in range(2):
        result = apply_scheduled_update(source)
        assert result.optimizer_step_applied

    path = tmp_path / "trajectory.pt"
    save_parts(path, source)
    for _ in range(3):
        result = apply_scheduled_update(source)
        assert result.optimizer_step_applied
    expected_draws = torch.rand(24)
    expected_optimizer_state = copy.deepcopy(source.optimizer.state_dict())

    checkpoint = load_training_checkpoint(path)
    restored = restore_training_state(checkpoint)
    resumed = resumed_parts(restored, source)
    for _ in range(3):
        result = apply_scheduled_update(resumed)
        assert result.optimizer_step_applied
    actual_draws = torch.rand(24)

    assert_model_state_exact(source.model, resumed.model)
    assert_nested_equal(resumed.optimizer.state_dict(), expected_optimizer_state)
    assert resumed.scheduler.state_dict() == source.scheduler.state_dict()
    assert resumed.scheduler.learning_rates == source.scheduler.learning_rates
    assert torch.equal(actual_draws, expected_draws)
    assert resumed.model.token_embedding.weight is resumed.model.lm_head.weight


def test_cuda_device_count_mismatch_is_rejected_before_construction(
    tmp_path: Path,
) -> None:
    parts = make_parts()
    path = tmp_path / "checkpoint.pt"
    save_parts(path, parts)
    checkpoint = load_training_checkpoint(path)
    checkpoint.device_type = "cuda"
    checkpoint.device_index = 0
    checkpoint.torch_cuda_device_count = 1
    checkpoint.torch_cuda_rng_states = (torch.zeros(16, dtype=torch.uint8),)

    with (
        mock.patch.object(checkpoint_module.torch.cuda, "is_available", return_value=True),
        mock.patch.object(checkpoint_module.torch.cuda, "device_count", return_value=2),
        pytest.raises(RuntimeError, match="matching visible device count"),
    ):
        restore_training_state(checkpoint)


def test_rng_restore_failure_rolls_back_and_preserves_original_error(
    tmp_path: Path,
) -> None:
    torch.manual_seed(1006)
    parts = make_parts()
    path = tmp_path / "checkpoint.pt"
    save_parts(path, parts)
    checkpoint = load_training_checkpoint(path)
    torch.manual_seed(9999)
    original_set_rng = torch.random.set_rng_state
    calls = 0

    def fail_first_set(state: Tensor) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("controlled RNG restore failure")
        original_set_rng(state)

    with (
        mock.patch.object(
            checkpoint_module.torch.random,
            "set_rng_state",
            side_effect=fail_first_set,
        ),
        pytest.raises(RuntimeError, match="controlled RNG restore failure"),
    ):
        restore_training_state(checkpoint)

    draws_after_failure = torch.rand(8)
    torch.manual_seed(9999)
    expected_draws = torch.rand(8)
    assert calls == 2
    assert torch.equal(draws_after_failure, expected_draws)


def require_cuda_precision(mode: str) -> None:
    """Skip a CUDA checkpoint test only for a missing required capability."""

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if mode == "bf16" and not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA BF16 unavailable")


@pytest.mark.parametrize("precision", ["bf16", "fp16"])
def test_cuda_precision_checkpoint_restore_and_continuation(
    tmp_path: Path,
    precision: str,
) -> None:
    require_cuda_precision(precision)
    torch.manual_seed(1007)
    parts = make_parts(device="cuda", precision=precision)
    first = apply_scheduled_update(parts)
    assert first.optimizer_step_applied
    path = tmp_path / f"{precision}.pt"
    save_parts(path, parts)

    checkpoint = load_training_checkpoint(path, map_location="cpu")
    assert checkpoint.device_type == "cuda"
    assert checkpoint.device_index == 0
    assert all(tensor.device.type == "cpu" for tensor in checkpoint.model_state.values())
    restored = restore_training_state(checkpoint)
    resumed = resumed_parts(restored, parts)

    assert restored.model.token_embedding.weight.device.type == "cuda"
    assert restored.model.token_embedding.weight.dtype == torch.float32
    assert restored.model.token_embedding.weight is restored.model.lm_head.weight
    assert restored.scheduler.state_dict() == parts.scheduler.state_dict()
    assert restored.scheduler.learning_rates == parts.scheduler.learning_rates
    for state in restored.optimizer.state.values():
        assert state["exp_avg"].dtype == torch.float32
        assert state["exp_avg_sq"].dtype == torch.float32
    if precision == "fp16":
        assert restored.grad_scaler is not None
        assert parts.grad_scaler is not None
        assert restored.grad_scaler.state_dict() == parts.grad_scaler.state_dict()
    else:
        assert restored.grad_scaler is None

    continued = apply_scheduled_update(resumed)
    assert continued.optimizer_step_applied
    assert restored.scheduler.trained_prediction_tokens == 2 * parts.batch.prediction_count


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_fp16_completed_skip_checkpoint_restore_and_continuation(
    tmp_path: Path,
) -> None:
    torch.manual_seed(1008)
    parts = make_parts(device="cuda", precision="fp16")
    first = apply_scheduled_update(parts)
    assert first.optimizer_step_applied
    assert parts.grad_scaler is not None
    durable_tokens = parts.scheduler.trained_prediction_tokens
    durable_model_state = copy.deepcopy(parts.model.state_dict())
    durable_optimizer_state = copy.deepcopy(parts.optimizer.state_dict())
    step_before = float(
        parts.optimizer.state[parts.model.token_embedding.weight]["step"].item()
    )
    scale_before = parts.grad_scaler.get_scale()
    handle = parts.model.token_embedding.weight.register_hook(
        lambda gradient: torch.full_like(gradient, float("inf"))
    )
    try:
        skipped = apply_scheduled_update(parts)
    finally:
        handle.remove()

    assert not skipped.optimizer_step_applied
    assert parts.scheduler.trained_prediction_tokens == durable_tokens
    assert parts.grad_scaler.get_scale() < scale_before
    assert_nested_equal(parts.model.state_dict(), durable_model_state)
    assert_nested_equal(parts.optimizer.state_dict(), durable_optimizer_state)
    path = tmp_path / "fp16-skip.pt"
    save_parts(path, parts)
    restored = restore_training_state(load_training_checkpoint(path))
    resumed = resumed_parts(restored, parts)

    assert restored.grad_scaler is not None
    assert restored.grad_scaler.get_scale() == parts.grad_scaler.get_scale()
    assert restored.scheduler.trained_prediction_tokens == durable_tokens
    restored_step = float(
        restored.optimizer.state[restored.model.token_embedding.weight]["step"].item()
    )
    assert restored_step == step_before
    assert_model_state_exact(restored.model, parts.model)

    continued = apply_scheduled_update(resumed)
    assert continued.optimizer_step_applied
    assert restored.scheduler.trained_prediction_tokens == (
        durable_tokens + parts.batch.prediction_count
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_all_device_rng_trajectory_is_restored(tmp_path: Path) -> None:
    torch.manual_seed(1009)
    parts = make_parts(device="cuda")
    path = tmp_path / "cuda-rng.pt"
    save_parts(path, parts)
    checkpoint = load_training_checkpoint(path)

    expected = [
        torch.rand(16, device=f"cuda:{index}")
        for index in range(torch.cuda.device_count())
    ]
    restore_training_state(checkpoint)
    actual = [
        torch.rand(16, device=f"cuda:{index}")
        for index in range(torch.cuda.device_count())
    ]

    assert len(actual) == len(expected)
    for actual_draws, expected_draws in zip(actual, expected, strict=True):
        assert torch.equal(actual_draws, expected_draws)


def test_invalid_precision_scaler_relationships_fail_before_file_creation(
    tmp_path: Path,
) -> None:
    parts = make_parts()
    path = tmp_path / "bad-scaler.pt"

    with pytest.raises(ValueError, match="FP32.*GradScaler"):
        save_training_checkpoint(
            path,
            model=parts.model,
            optimizer=parts.optimizer,
            scheduler=parts.scheduler,
            optimizer_config=parts.optimizer_config,
            schedule_config=parts.schedule_config,
            grad_scaler=torch.amp.GradScaler("cuda", enabled=False),
        )

    assert not path.exists()


def test_restore_returns_training_mode_and_new_objects(tmp_path: Path) -> None:
    parts = make_parts()
    path = tmp_path / "checkpoint.pt"
    save_parts(path, parts)
    checkpoint = load_training_checkpoint(path)

    restored = restore_training_state(checkpoint)

    assert isinstance(checkpoint, TrainingCheckpoint)
    assert isinstance(restored, RestoredTrainingState)
    assert restored.model is not parts.model
    assert restored.optimizer is not parts.optimizer
    assert restored.scheduler is not parts.scheduler
    assert restored.model.training
    assert all(module.training for module in restored.model.modules())
