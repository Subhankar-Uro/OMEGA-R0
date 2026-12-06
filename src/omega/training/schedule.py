"""Token-based learning-rate scheduling policy for OMEGA-R0-A."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from torch.optim import Optimizer


def _validate_token_count(
    name: str,
    value: object,
    *,
    allow_zero: bool,
) -> None:
    """Validate one integer prediction-token count."""

    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(
            f"{name} must be an integer excluding bool, got {value!r}"
        )

    if allow_zero:
        if value < 0:
            raise ValueError(f"{name} must be non-negative, got {value}")
    elif value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")


def _normalize_lr_scalar(name: str, value: object) -> float:
    """Return one finite non-negative Python learning-rate scalar."""

    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(
            f"{name} must be an int or float excluding bool, got {value!r}"
        )
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
    if value < 0.0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return float(value)


@dataclass(frozen=True, slots=True)
class LRScheduleConfig:
    """Validated token budgets for linear-warmup cosine LR decay."""

    warmup_prediction_tokens: int
    total_prediction_tokens: int
    min_lr_ratio: float = 0.1

    def __post_init__(self) -> None:
        """Validate token-budget and terminal-ratio invariants."""

        _validate_token_count(
            "warmup_prediction_tokens",
            self.warmup_prediction_tokens,
            allow_zero=True,
        )
        _validate_token_count(
            "total_prediction_tokens",
            self.total_prediction_tokens,
            allow_zero=False,
        )

        if self.warmup_prediction_tokens >= self.total_prediction_tokens:
            raise ValueError(
                "warmup_prediction_tokens must be less than "
                "total_prediction_tokens, "
                f"got {self.warmup_prediction_tokens} and "
                f"{self.total_prediction_tokens}"
            )

        if not isinstance(self.min_lr_ratio, (int, float)) or isinstance(
            self.min_lr_ratio,
            bool,
        ):
            raise TypeError(
                "min_lr_ratio must be an int or float excluding bool, "
                f"got {self.min_lr_ratio!r}"
            )
        if not math.isfinite(self.min_lr_ratio):
            raise ValueError(
                f"min_lr_ratio must be finite, got {self.min_lr_ratio}"
            )
        if not 0.0 <= self.min_lr_ratio <= 1.0:
            raise ValueError(
                "min_lr_ratio must satisfy 0 <= min_lr_ratio <= 1, "
                f"got {self.min_lr_ratio}"
            )


def lr_multiplier_at_tokens(
    trained_prediction_tokens: int,
    config: LRScheduleConfig,
) -> float:
    """Return the warmup-cosine multiplier at one token coordinate.

    The coordinate counts cumulative prediction targets represented by
    successful optimizer updates. Progress at or beyond the configured total
    remains clamped to ``min_lr_ratio``.
    """

    _validate_token_count(
        "trained_prediction_tokens",
        trained_prediction_tokens,
        allow_zero=True,
    )
    if not isinstance(config, LRScheduleConfig):
        raise TypeError(
            "config must be an LRScheduleConfig, "
            f"got {type(config).__name__}"
        )

    warmup = config.warmup_prediction_tokens
    total = config.total_prediction_tokens
    min_ratio = float(config.min_lr_ratio)

    if warmup > 0 and trained_prediction_tokens < warmup:
        return trained_prediction_tokens / warmup

    if trained_prediction_tokens < total:
        cosine_progress = (
            (trained_prediction_tokens - warmup) / (total - warmup)
        )
        return min_ratio + 0.5 * (1.0 - min_ratio) * (
            1.0 + math.cos(math.pi * cosine_progress)
        )

    return min_ratio


class TokenLRScheduler:
    """Mutate optimizer group LRs using successful prediction-token progress.

    Call :meth:`prepare_update` before an optimizer update. Call
    :meth:`commit_update` only after that update returns successfully, or call
    :meth:`cancel_update` after failure. Cancellation restores the learning
    rates at the last durable token coordinate; it does not roll back model or
    optimizer mutations that may already have occurred.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        config: LRScheduleConfig,
        *,
        trained_prediction_tokens: int = 0,
    ) -> None:
        if not isinstance(optimizer, Optimizer):
            raise TypeError(
                "optimizer must be a torch.optim.Optimizer, "
                f"got {type(optimizer).__name__}"
            )
        if not isinstance(config, LRScheduleConfig):
            raise TypeError(
                "config must be an LRScheduleConfig, "
                f"got {type(config).__name__}"
            )
        _validate_token_count(
            "trained_prediction_tokens",
            trained_prediction_tokens,
            allow_zero=True,
        )
        if not optimizer.param_groups:
            raise ValueError(
                "TokenLRScheduler requires at least one optimizer "
                "parameter group"
            )

        base_learning_rates: list[float] = []
        for index, group in enumerate(optimizer.param_groups):
            learning_rate = group.get("lr")
            base_learning_rates.append(
                _normalize_lr_scalar(
                    f"optimizer.param_groups[{index}]['lr']",
                    learning_rate,
                )
            )

        self._optimizer = optimizer
        self._config = config
        self._base_learning_rates = tuple(base_learning_rates)
        self._group_signature = self._current_group_signature()
        self._trained_prediction_tokens = trained_prediction_tokens
        self._pending_prediction_count: int | None = None
        self._scheduled_prediction_tokens = trained_prediction_tokens
        self._lr_multiplier = lr_multiplier_at_tokens(
            trained_prediction_tokens,
            config,
        )
        self._apply_multiplier(self._lr_multiplier)

    def _current_group_signature(self) -> tuple[tuple[int, ...], ...]:
        """Return ordered parameter identities for all current groups."""

        return tuple(
            tuple(id(parameter) for parameter in group["params"])
            for group in self._optimizer.param_groups
        )

    def _verify_group_structure(self) -> None:
        """Reject optimizer parameter-group structure changes."""

        current_signature = self._current_group_signature()
        if current_signature != self._group_signature:
            raise RuntimeError(
                "optimizer parameter-group structure changed after "
                "TokenLRScheduler construction"
            )

    def _apply_multiplier(self, multiplier: float) -> None:
        """Apply one multiplier to every captured base group LR."""

        self._verify_group_structure()
        for group, base_lr in zip(
            self._optimizer.param_groups,
            self._base_learning_rates,
            strict=True,
        ):
            group["lr"] = base_lr * multiplier

    @property
    def trained_prediction_tokens(self) -> int:
        """Return the durable successful prediction-token count."""

        return self._trained_prediction_tokens

    @property
    def pending_prediction_count(self) -> int | None:
        """Return the prepared update size, or ``None`` while idle."""

        return self._pending_prediction_count

    @property
    def scheduled_prediction_tokens(self) -> int:
        """Return the token coordinate for the currently applied LR."""

        return self._scheduled_prediction_tokens

    @property
    def lr_multiplier(self) -> float:
        """Return the multiplier for ``scheduled_prediction_tokens``."""

        return self._lr_multiplier

    @property
    def learning_rates(self) -> tuple[float, ...]:
        """Return the optimizer's actual current group learning rates."""

        self._verify_group_structure()
        learning_rates: list[float] = []
        for index, group in enumerate(self._optimizer.param_groups):
            learning_rate = group.get("lr")
            learning_rates.append(
                _normalize_lr_scalar(
                    f"optimizer.param_groups[{index}]['lr']",
                    learning_rate,
                )
            )
        return tuple(learning_rates)

    @property
    def base_learning_rates(self) -> tuple[float, ...]:
        """Return the immutable captured peak/base group learning rates."""

        return self._base_learning_rates

    def prepare_update(self, prediction_count: int) -> None:
        """Apply LR for an upcoming update without advancing durable progress."""

        _validate_token_count(
            "prediction_count",
            prediction_count,
            allow_zero=False,
        )
        self._verify_group_structure()
        if self._pending_prediction_count is not None:
            raise RuntimeError(
                "cannot prepare an update while another update is pending"
            )

        endpoint = self._trained_prediction_tokens + prediction_count
        multiplier = lr_multiplier_at_tokens(endpoint, self._config)
        self._apply_multiplier(multiplier)
        self._pending_prediction_count = prediction_count
        self._scheduled_prediction_tokens = endpoint
        self._lr_multiplier = multiplier

    def commit_update(self) -> None:
        """Make one successfully completed prepared update durable."""

        self._verify_group_structure()
        if self._pending_prediction_count is None:
            raise RuntimeError("cannot commit because no update is pending")

        self._trained_prediction_tokens += self._pending_prediction_count
        self._pending_prediction_count = None

    def cancel_update(self) -> None:
        """Cancel one prepared update and restore the durable-coordinate LR."""

        self._verify_group_structure()
        if self._pending_prediction_count is None:
            raise RuntimeError("cannot cancel because no update is pending")

        multiplier = lr_multiplier_at_tokens(
            self._trained_prediction_tokens,
            self._config,
        )
        self._apply_multiplier(multiplier)
        self._pending_prediction_count = None
        self._scheduled_prediction_tokens = self._trained_prediction_tokens
        self._lr_multiplier = multiplier

    def state_dict(self) -> dict[str, int]:
        """Return minimal dynamic state at an idle update boundary."""

        self._verify_group_structure()
        if self._pending_prediction_count is not None:
            raise RuntimeError(
                "cannot serialize TokenLRScheduler while an update is pending"
            )
        return {
            "trained_prediction_tokens": self._trained_prediction_tokens,
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        """Restore strict dynamic state and reapply captured-base learning rates."""

        self._verify_group_structure()
        if self._pending_prediction_count is not None:
            raise RuntimeError(
                "cannot load TokenLRScheduler state while an update is pending"
            )
        if not isinstance(state, Mapping):
            raise TypeError(
                "scheduler state must be a mapping, "
                f"got {type(state).__name__}"
            )

        expected_keys = {"trained_prediction_tokens"}
        actual_keys = set(state)
        if actual_keys != expected_keys:
            raise ValueError(
                "scheduler state must contain exactly "
                "{'trained_prediction_tokens'}, "
                f"got keys {sorted(actual_keys, key=repr)!r}"
            )

        trained_prediction_tokens = state["trained_prediction_tokens"]
        _validate_token_count(
            "state['trained_prediction_tokens']",
            trained_prediction_tokens,
            allow_zero=True,
        )
        assert isinstance(trained_prediction_tokens, int)

        multiplier = lr_multiplier_at_tokens(
            trained_prediction_tokens,
            self._config,
        )
        self._apply_multiplier(multiplier)
        self._trained_prediction_tokens = trained_prediction_tokens
        self._scheduled_prediction_tokens = trained_prediction_tokens
        self._lr_multiplier = multiplier
