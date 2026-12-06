"""Controlled tiny-batch overfit experiment for OMEGA-R0-A.

PASS means only that repeated use of the existing training primitive is
coherent on one fixed causal token batch: optimizer state persists, the loss
is reducible, target probabilities rise, the examples can be memorized, and
weight tying survives the updates. It is not evidence of language
understanding, generalization, useful generation, architecture superiority,
long-context competence, real-data quality, or production readiness.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from typing import Final

import torch
from torch import Tensor

from omega.model.config import OmegaConfig
from omega.model.model import OmegaDecoderLM
from omega.training.objective import next_token_loss
from omega.training.step import train_step

SEED: Final = 20_260_813
EXPECTED_PARAMETER_COUNT: Final = 31_904
MAX_ALLOWED_STEPS: Final = 100
MAX_GRAD_NORM: Final = 1.0

TOKEN_BATCH: Final = (
    (1, 5, 2, 8, 3, 13, 4, 11, 6),
    (7, 14, 9, 18, 10, 21, 12, 25, 15),
)


@dataclass(frozen=True, slots=True)
class OptimizerSettings:
    """The controlled AdamW settings used for every update."""

    lr: float = 1e-2
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-5
    weight_decay: float = 0.0


@dataclass(frozen=True, slots=True)
class SuccessThresholds:
    """Simultaneous requirements for a successful tiny overfit run."""

    minimum_completed_steps: int = 2
    maximum_loss_ratio: float = 0.10
    required_accuracy: float = 1.0
    minimum_mean_target_probability: float = 0.95
    minimum_target_probability: float = 0.90


@dataclass(frozen=True, slots=True)
class EvaluationRecord:
    """Detached metrics for step zero or one post-update evaluation.

    For records after step zero, ``pre_update_train_loss`` is the loss from
    the training forward pass returned by :func:`train_step`. The remaining
    metrics are measured by a separate evaluation after that parameter update.
    """

    step: int
    loss: float
    perplexity: float
    accuracy: float
    mean_target_probability: float
    min_target_probability: float
    pre_update_train_loss: float | None = None
    grad_norm: float | None = None
    was_clipped: bool | None = None


@dataclass(frozen=True, slots=True)
class TinyOverfitResult:
    """Detached, in-memory evidence from one controlled experiment run."""

    passed: bool
    device: str
    dtype: str
    parameter_count: int
    seed: int
    model_config: OmegaConfig
    token_batch: tuple[tuple[int, ...], ...]
    optimizer_settings: OptimizerSettings
    clipping_threshold: float
    max_steps: int
    completed_steps: int
    clipped_steps: int
    success_thresholds: SuccessThresholds
    initial: EvaluationRecord
    final: EvaluationRecord
    history: tuple[EvaluationRecord, ...]
    parameters_changed: bool
    tying_preserved: bool
    optimizer_state_exists: bool
    optimizer_step_count: int | None
    elapsed_seconds: float


def tiny_overfit_config() -> OmegaConfig:
    """Return the exact controlled tiny OMEGA-R0-A configuration."""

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


def fixed_token_batch(
    device: str | torch.device = "cpu",
) -> Tensor:
    """Return the fixed ``[2, 9]`` int64 causal token batch."""

    return torch.tensor(TOKEN_BATCH, dtype=torch.int64, device=device)


def safe_perplexity(loss: float) -> float:
    """Return ``exp(loss)``, mapping exponential overflow to infinity."""

    try:
        return math.exp(loss)
    except OverflowError:
        return float("inf")


def evaluate_model(
    model: OmegaDecoderLM,
    token_ids: Tensor,
    *,
    step: int,
    pre_update_train_loss: float | None = None,
    grad_norm: float | None = None,
    was_clipped: bool | None = None,
) -> EvaluationRecord:
    """Evaluate causal loss and raw-logit prediction metrics without autograd."""

    previous_mode = model.training
    model.eval()
    try:
        with torch.no_grad():
            loss = float(next_token_loss(model, token_ids).item())

            model_inputs = token_ids[:, :-1]
            targets = token_ids[:, 1:]
            logits = model(model_inputs)

            log_probs = torch.log_softmax(logits.float(), dim=-1)
            target_log_probs = torch.gather(
                log_probs,
                dim=-1,
                index=targets.to(torch.int64).unsqueeze(-1),
            ).squeeze(-1)
            target_probabilities = target_log_probs.exp()
            accuracy = (logits.argmax(dim=-1) == targets).float().mean()

            return EvaluationRecord(
                step=step,
                loss=loss,
                perplexity=safe_perplexity(loss),
                accuracy=float(accuracy.item()),
                mean_target_probability=float(
                    target_probabilities.mean().item()
                ),
                min_target_probability=float(
                    target_probabilities.min().item()
                ),
                pre_update_train_loss=pre_update_train_loss,
                grad_norm=grad_norm,
                was_clipped=was_clipped,
            )
    finally:
        model.train(previous_mode)


def _record_values_are_finite(record: EvaluationRecord) -> bool:
    values = (
        record.loss,
        record.perplexity,
        record.accuracy,
        record.mean_target_probability,
        record.min_target_probability,
        record.pre_update_train_loss,
        record.grad_norm,
    )
    return all(value is None or math.isfinite(value) for value in values)


def _metrics_meet_thresholds(
    initial: EvaluationRecord,
    final: EvaluationRecord,
    completed_steps: int,
    thresholds: SuccessThresholds,
) -> bool:
    return (
        completed_steps >= thresholds.minimum_completed_steps
        and final.loss
        < initial.loss * thresholds.maximum_loss_ratio
        and final.accuracy == thresholds.required_accuracy
        and final.mean_target_probability
        > thresholds.minimum_mean_target_probability
        and final.min_target_probability
        > thresholds.minimum_target_probability
    )


def success_criteria_met(result: TinyOverfitResult) -> bool:
    """Return whether all controlled experiment requirements are satisfied."""

    numerics_are_finite = (
        math.isfinite(result.elapsed_seconds)
        and math.isfinite(result.clipping_threshold)
        and math.isfinite(result.optimizer_settings.lr)
        and all(math.isfinite(beta) for beta in result.optimizer_settings.betas)
        and math.isfinite(result.optimizer_settings.eps)
        and math.isfinite(result.optimizer_settings.weight_decay)
        and _record_values_are_finite(result.initial)
        and _record_values_are_finite(result.final)
        and all(_record_values_are_finite(record) for record in result.history)
    )
    return (
        _metrics_meet_thresholds(
            result.initial,
            result.final,
            result.completed_steps,
            result.success_thresholds,
        )
        and result.parameters_changed
        and result.tying_preserved
        and result.optimizer_state_exists
        and result.optimizer_step_count == result.completed_steps
        and numerics_are_finite
    )


def _parameters_changed(
    parameters: list[torch.nn.Parameter],
    initial_parameters: tuple[Tensor, ...],
) -> bool:
    return any(
        not torch.equal(parameter.detach(), initial)
        for parameter, initial in zip(
            parameters,
            initial_parameters,
            strict=True,
        )
    )


def _optimizer_state_summary(
    optimizer: torch.optim.AdamW,
    representative_parameter: torch.nn.Parameter,
) -> tuple[bool, int | None]:
    state = optimizer.state.get(representative_parameter)
    state_exists = state is not None and bool(state)
    if not state_exists or state is None:
        return False, None

    step = state.get("step")
    if isinstance(step, Tensor):
        return True, int(step.detach().item())
    if isinstance(step, (int, float)) and not isinstance(step, bool):
        return True, int(step)
    return True, None


def _resolve_device(device: str | torch.device | None) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _validate_max_steps(max_steps: int) -> None:
    if not isinstance(max_steps, int) or isinstance(max_steps, bool):
        raise TypeError(f"max_steps must be an integer, got {max_steps!r}")
    if not 2 <= max_steps <= MAX_ALLOWED_STEPS:
        raise ValueError(
            "max_steps must satisfy "
            f"2 <= max_steps <= {MAX_ALLOWED_STEPS}, got {max_steps}"
        )


def run_tiny_overfit_experiment(
    *,
    device: str | torch.device | None = None,
    max_steps: int = MAX_ALLOWED_STEPS,
) -> TinyOverfitResult:
    """Run the controlled tiny overfit trajectory used by both tests and CLI."""

    _validate_max_steps(max_steps)
    selected_device = _resolve_device(device)
    config = tiny_overfit_config()
    optimizer_settings = OptimizerSettings()
    thresholds = SuccessThresholds()

    torch.manual_seed(SEED)
    model = OmegaDecoderLM(config).to(
        device=selected_device,
        dtype=torch.float32,
    )
    token_ids = fixed_token_batch(selected_device)

    parameters = list(model.parameters())
    parameter_count = sum(parameter.numel() for parameter in parameters)
    if parameter_count != EXPECTED_PARAMETER_COUNT:
        raise AssertionError(
            "tiny overfit configuration parameter count changed: "
            f"expected {EXPECTED_PARAMETER_COUNT}, got {parameter_count}"
        )

    representative_parameter = model.token_embedding.weight
    if representative_parameter is not model.lm_head.weight:
        raise AssertionError("tiny overfit model must begin with tied weights")

    initial_parameters = tuple(
        parameter.detach().clone() for parameter in parameters
    )
    optimizer = torch.optim.AdamW(
        parameters,
        lr=optimizer_settings.lr,
        betas=optimizer_settings.betas,
        eps=optimizer_settings.eps,
        weight_decay=optimizer_settings.weight_decay,
    )

    started_at = time.perf_counter()
    initial = evaluate_model(model, token_ids, step=0)
    history = [initial]
    clipped_steps = 0

    model.train()
    for step in range(1, max_steps + 1):
        training_result = train_step(
            model,
            optimizer,
            token_ids,
            max_grad_norm=MAX_GRAD_NORM,
        )
        if training_result.was_clipped:
            clipped_steps += 1

        post_update = evaluate_model(
            model,
            token_ids,
            step=step,
            pre_update_train_loss=training_result.loss,
            grad_norm=training_result.grad_norm,
            was_clipped=training_result.was_clipped,
        )
        history.append(post_update)

        state_exists, optimizer_step_count = _optimizer_state_summary(
            optimizer,
            representative_parameter,
        )
        invariants_hold = (
            _parameters_changed(parameters, initial_parameters)
            and representative_parameter is model.lm_head.weight
            and state_exists
            and optimizer_step_count == step
            and all(_record_values_are_finite(record) for record in history)
        )
        if (
            invariants_hold
            and _metrics_meet_thresholds(
                initial,
                post_update,
                step,
                thresholds,
            )
        ):
            break

    completed_steps = len(history) - 1
    parameters_changed = _parameters_changed(parameters, initial_parameters)
    tying_preserved = representative_parameter is model.lm_head.weight
    optimizer_state_exists, optimizer_step_count = _optimizer_state_summary(
        optimizer,
        representative_parameter,
    )
    elapsed_seconds = time.perf_counter() - started_at

    result = TinyOverfitResult(
        passed=False,
        device=str(selected_device),
        dtype=str(representative_parameter.dtype).removeprefix("torch."),
        parameter_count=parameter_count,
        seed=SEED,
        model_config=config,
        token_batch=TOKEN_BATCH,
        optimizer_settings=optimizer_settings,
        clipping_threshold=MAX_GRAD_NORM,
        max_steps=max_steps,
        completed_steps=completed_steps,
        clipped_steps=clipped_steps,
        success_thresholds=thresholds,
        initial=initial,
        final=history[-1],
        history=tuple(history),
        parameters_changed=parameters_changed,
        tying_preserved=tying_preserved,
        optimizer_state_exists=optimizer_state_exists,
        optimizer_step_count=optimizer_step_count,
        elapsed_seconds=elapsed_seconds,
    )
    return replace(result, passed=success_criteria_met(result))


def _print_metric_record(label: str, record: EvaluationRecord) -> None:
    print(
        f"{label}: loss={record.loss:.6f}, "
        f"accuracy={record.accuracy:.6f}, "
        f"mean_p={record.mean_target_probability:.6f}, "
        f"min_p={record.min_target_probability:.6f}"
    )


def print_report(result: TinyOverfitResult) -> None:
    """Print a concise diagnostic terminal report without writing artifacts."""

    initial = result.initial
    final = result.final
    loss_reduction = 1.0 - final.loss / initial.loss

    print("OMEGA-R0-A Tiny Overfit")
    print()
    print(f"device: {result.device}")
    print(f"dtype: {result.dtype}")
    print(f"parameters: {result.parameter_count:,}")
    print(f"seed: {result.seed}")
    print(f"steps: {result.completed_steps}/{result.max_steps}")
    print()
    print(f"initial loss: {initial.loss:.6f}")
    print(f"final loss: {final.loss:.6f}")
    print(f"loss reduction: {loss_reduction:.2%}")
    print(f"initial perplexity: {initial.perplexity:.6f}")
    print(f"final perplexity: {final.perplexity:.6f}")
    print(f"initial accuracy: {initial.accuracy:.6f}")
    print(f"final accuracy: {final.accuracy:.6f}")
    print(
        "initial mean target probability: "
        f"{initial.mean_target_probability:.6f}"
    )
    print(
        "final mean target probability: "
        f"{final.mean_target_probability:.6f}"
    )
    print(
        "initial minimum target probability: "
        f"{initial.min_target_probability:.6f}"
    )
    print(
        "final minimum target probability: "
        f"{final.min_target_probability:.6f}"
    )
    print(f"clipped steps: {result.clipped_steps}")
    print(f"parameters changed: {result.parameters_changed}")
    print(f"tying preserved: {result.tying_preserved}")
    print(
        "optimizer state: "
        f"{result.optimizer_state_exists} "
        f"(representative step={result.optimizer_step_count})"
    )
    print(
        "elapsed seconds (diagnostic, not benchmark evidence): "
        f"{result.elapsed_seconds:.3f}"
    )
    print()

    records_by_step = {record.step: record for record in result.history}
    selected_steps = [0, 1, 10, 25, 50, result.final.step]
    seen_steps: set[int] = set()
    for step in selected_steps:
        record = records_by_step.get(step)
        if record is not None and step not in seen_steps:
            label = "final" if step == result.final.step else f"step {step}"
            _print_metric_record(label, record)
            seen_steps.add(step)

    print()
    print("PASS" if result.passed else "FAIL")
    print(
        "PASS is fixed-batch system validation only; it is not evidence of "
        "generalization, language understanding, or production readiness."
    )


def main() -> None:
    """Run the default device-selected experiment and print its report."""

    result = run_tiny_overfit_experiment()
    print_report(result)
    if not result.passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
