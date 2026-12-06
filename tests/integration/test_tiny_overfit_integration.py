"""CPU integration coverage for the real controlled optimization trajectory."""

from omega.experiments.tiny_overfit import (
    EXPECTED_PARAMETER_COUNT,
    MAX_GRAD_NORM,
    OptimizerSettings,
    run_tiny_overfit_experiment,
)


def test_real_cpu_tiny_overfit_experiment_passes() -> None:
    result = run_tiny_overfit_experiment(device="cpu", max_steps=100)

    assert result.passed is True
    assert 2 <= result.completed_steps <= 100
    assert result.final.loss < result.initial.loss * 0.10
    assert result.final.accuracy == 1.0
    assert result.final.mean_target_probability > 0.95
    assert result.final.min_target_probability > 0.90
    assert result.parameters_changed
    assert result.tying_preserved
    assert result.optimizer_state_exists
    assert result.optimizer_step_count == result.completed_steps

    assert result.device == "cpu"
    assert result.dtype == "float32"
    assert result.parameter_count == EXPECTED_PARAMETER_COUNT
    assert result.max_steps == 100
    assert result.optimizer_settings == OptimizerSettings(
        lr=1e-2,
        betas=(0.9, 0.95),
        eps=1e-5,
        weight_decay=0.0,
    )
    assert result.clipping_threshold == MAX_GRAD_NORM == 1.0
    assert len(result.history) == result.completed_steps + 1
    assert len(result.history) <= 101
