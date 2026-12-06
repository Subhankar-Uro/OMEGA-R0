"""Fast deterministic tests for the controlled tiny overfit mechanics."""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from omega.experiments.tiny_overfit import (
    EXPECTED_PARAMETER_COUNT,
    MAX_GRAD_NORM,
    SEED,
    TOKEN_BATCH,
    EvaluationRecord,
    OptimizerSettings,
    SuccessThresholds,
    TinyOverfitResult,
    evaluate_model,
    fixed_token_batch,
    safe_perplexity,
    success_criteria_met,
    tiny_overfit_config,
)
from omega.model.config import OmegaConfig
from omega.model.model import OmegaDecoderLM


class ScriptedModel(nn.Module):
    """Return fixed raw logits while recording evaluation semantics."""

    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(vocab_size=3)
        self.register_buffer(
            "scripted_logits",
            torch.tensor(
                [[[0.0, 2.0, -1.0], [0.0, 0.0, 3.0]]],
                dtype=torch.float32,
            ),
        )
        self.received_inputs: list[Tensor] = []
        self.grad_enabled: list[bool] = []

    def forward(self, token_ids: Tensor, *, start_pos: int = 0) -> Tensor:
        del start_pos
        self.received_inputs.append(token_ids.detach().clone())
        self.grad_enabled.append(torch.is_grad_enabled())
        return self.scripted_logits.expand(token_ids.shape[0], -1, -1)


def test_exact_experiment_config_and_parameter_count() -> None:
    config = tiny_overfit_config()

    assert config == OmegaConfig(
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
    defaults = OmegaConfig()
    assert config.initializer_std == defaults.initializer_std
    assert config.rms_norm_eps == defaults.rms_norm_eps
    assert config.rope_theta == defaults.rope_theta

    model = OmegaDecoderLM(config)
    assert sum(parameter.numel() for parameter in model.parameters()) == 31_904
    assert EXPECTED_PARAMETER_COUNT == 31_904


def test_exact_fixed_token_batch() -> None:
    token_ids = fixed_token_batch()

    assert token_ids.dtype == torch.int64
    assert token_ids.shape == (2, 9)
    assert token_ids.tolist() == [
        [1, 5, 2, 8, 3, 13, 4, 11, 6],
        [7, 14, 9, 18, 10, 21, 12, 25, 15],
    ]
    assert TOKEN_BATCH == tuple(tuple(row) for row in token_ids.tolist())


def test_evaluation_shift_semantics_and_metric_formulas() -> None:
    model = ScriptedModel()
    token_ids = torch.tensor([[0, 1, 2]], dtype=torch.int64)

    record = evaluate_model(model, token_ids, step=0)  # type: ignore[arg-type]

    expected_logits = model.scripted_logits
    expected_targets = token_ids[:, 1:]
    expected_loss = F.cross_entropy(
        expected_logits.reshape(-1, 3),
        expected_targets.reshape(-1),
    )
    expected_probabilities = torch.softmax(expected_logits, dim=-1).gather(
        -1,
        expected_targets.unsqueeze(-1),
    ).squeeze(-1)

    assert len(model.received_inputs) == 2
    assert all(
        torch.equal(received, token_ids[:, :-1])
        for received in model.received_inputs
    )
    assert record.loss == pytest.approx(expected_loss.item())
    assert record.perplexity == pytest.approx(math.exp(expected_loss.item()))
    assert record.accuracy == 1.0
    assert record.mean_target_probability == pytest.approx(
        expected_probabilities.mean().item()
    )
    assert record.min_target_probability == pytest.approx(
        expected_probabilities.min().item()
    )


def test_correct_target_probability_uses_target_indices() -> None:
    model = ScriptedModel()
    token_ids = torch.tensor([[2, 1, 2]], dtype=torch.int64)

    record = evaluate_model(model, token_ids, step=7)  # type: ignore[arg-type]

    first_target_probability = math.exp(2.0) / (
        math.exp(0.0) + math.exp(2.0) + math.exp(-1.0)
    )
    second_target_probability = math.exp(3.0) / (
        math.exp(0.0) + math.exp(0.0) + math.exp(3.0)
    )
    assert record.mean_target_probability == pytest.approx(
        (first_target_probability + second_target_probability) / 2.0
    )
    assert record.min_target_probability == pytest.approx(
        min(first_target_probability, second_target_probability)
    )


def test_accuracy_uses_raw_logit_argmax() -> None:
    model = ScriptedModel()
    token_ids = torch.tensor([[0, 0, 2]], dtype=torch.int64)

    record = evaluate_model(model, token_ids, step=0)  # type: ignore[arg-type]

    assert record.accuracy == 0.5


def test_safe_perplexity_calculation_and_overflow() -> None:
    assert safe_perplexity(math.log(32.0)) == pytest.approx(32.0)
    assert safe_perplexity(1_000.0) == float("inf")


@pytest.mark.parametrize("starts_in_training_mode", [True, False])
def test_evaluation_disables_autograd_and_restores_incoming_mode(
    starts_in_training_mode: bool,
) -> None:
    model = ScriptedModel()
    model.train(starts_in_training_mode)

    evaluate_model(  # type: ignore[arg-type]
        model,
        torch.tensor([[0, 1, 2]], dtype=torch.int64),
        step=0,
    )

    assert model.training is starts_in_training_mode
    assert model.grad_enabled == [False, False]


def _record(
    *,
    step: int,
    loss: float,
    accuracy: float,
    mean_probability: float,
    min_probability: float,
) -> EvaluationRecord:
    return EvaluationRecord(
        step=step,
        loss=loss,
        perplexity=safe_perplexity(loss),
        accuracy=accuracy,
        mean_target_probability=mean_probability,
        min_target_probability=min_probability,
        pre_update_train_loss=None if step == 0 else loss + 0.1,
        grad_norm=None if step == 0 else 0.5,
        was_clipped=None if step == 0 else False,
    )


def _passing_result() -> TinyOverfitResult:
    initial = _record(
        step=0,
        loss=3.5,
        accuracy=0.0,
        mean_probability=0.03,
        min_probability=0.02,
    )
    final = _record(
        step=2,
        loss=0.2,
        accuracy=1.0,
        mean_probability=0.99,
        min_probability=0.95,
    )
    return TinyOverfitResult(
        passed=False,
        device="cpu",
        dtype="float32",
        parameter_count=EXPECTED_PARAMETER_COUNT,
        seed=SEED,
        model_config=tiny_overfit_config(),
        token_batch=TOKEN_BATCH,
        optimizer_settings=OptimizerSettings(),
        clipping_threshold=MAX_GRAD_NORM,
        max_steps=100,
        completed_steps=2,
        clipped_steps=0,
        success_thresholds=SuccessThresholds(),
        initial=initial,
        final=final,
        history=(initial, final),
        parameters_changed=True,
        tying_preserved=True,
        optimizer_state_exists=True,
        optimizer_step_count=2,
        elapsed_seconds=1.0,
    )


def test_success_predicate_accepts_synthetic_passing_result() -> None:
    assert success_criteria_met(_passing_result())


@pytest.mark.parametrize(
    "failed_condition",
    [
        "minimum_steps",
        "loss_reduction",
        "accuracy",
        "mean_probability",
        "minimum_probability",
        "parameters_changed",
        "tying_preserved",
        "optimizer_state",
        "optimizer_step_count",
        "finite_numerics",
    ],
)
def test_success_predicate_rejects_each_important_failed_condition(
    failed_condition: str,
) -> None:
    result = _passing_result()

    if failed_condition == "minimum_steps":
        result = replace(result, completed_steps=1, optimizer_step_count=1)
    elif failed_condition == "loss_reduction":
        result = replace(result, final=replace(result.final, loss=0.36))
    elif failed_condition == "accuracy":
        result = replace(result, final=replace(result.final, accuracy=0.99))
    elif failed_condition == "mean_probability":
        result = replace(
            result,
            final=replace(result.final, mean_target_probability=0.95),
        )
    elif failed_condition == "minimum_probability":
        result = replace(
            result,
            final=replace(result.final, min_target_probability=0.90),
        )
    elif failed_condition == "parameters_changed":
        result = replace(result, parameters_changed=False)
    elif failed_condition == "tying_preserved":
        result = replace(result, tying_preserved=False)
    elif failed_condition == "optimizer_state":
        result = replace(result, optimizer_state_exists=False)
    elif failed_condition == "optimizer_step_count":
        result = replace(result, optimizer_step_count=1)
    elif failed_condition == "finite_numerics":
        result = replace(
            result,
            final=replace(result.final, perplexity=float("inf")),
        )

    assert not success_criteria_met(result)
