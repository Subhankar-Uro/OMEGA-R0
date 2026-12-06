"""Authoritative AdamW construction policy for OMEGA-R0-A."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, cast

import torch
from torch import nn

from omega.model.attention import GroupedQueryCausalSelfAttention
from omega.model.embedding import TokenEmbedding
from omega.model.lm_head import LMHead
from omega.model.model import OmegaDecoderLM
from omega.model.rmsnorm import RMSNorm
from omega.model.swiglu import SwiGLU

_DECAY = "decay"
_NO_DECAY = "no_decay"


def _validate_numeric(
    name: str,
    value: object,
    *,
    allow_zero: bool,
) -> None:
    """Validate one finite real-valued optimizer setting."""

    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(
            f"{name} must be an int or float excluding bool, got {value!r}"
        )

    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")

    if allow_zero:
        if value < 0.0:
            raise ValueError(f"{name} must be non-negative, got {value}")
    elif value <= 0.0:
        raise ValueError(f"{name} must be positive, got {value}")


@dataclass(frozen=True, slots=True)
class AdamWConfig:
    """Validated AdamW settings for an explicitly selected learning rate.

    The learning rate has no default because an appropriate value depends on
    the eventual training data, batch size, token budget, and schedule.
    """

    lr: float
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-5
    weight_decay: float = 0.1

    def __post_init__(self) -> None:
        """Validate optimizer hyperparameter types and domains."""

        _validate_numeric("lr", self.lr, allow_zero=False)

        if not isinstance(self.betas, tuple):
            raise TypeError(
                "betas must be a tuple of exactly two numeric values, "
                f"got {self.betas!r}"
            )
        if len(self.betas) != 2:
            raise ValueError(
                "betas must contain exactly two values, "
                f"got {len(self.betas)}"
            )

        for index, beta in enumerate(self.betas):
            name = f"betas[{index}]"
            if not isinstance(beta, (int, float)) or isinstance(beta, bool):
                raise TypeError(
                    f"{name} must be an int or float excluding bool, "
                    f"got {beta!r}"
                )
            if not math.isfinite(beta) or not 0.0 <= beta < 1.0:
                raise ValueError(
                    f"{name} must be finite and satisfy 0 <= beta < 1, "
                    f"got {beta}"
                )

        _validate_numeric("eps", self.eps, allow_zero=False)
        _validate_numeric(
            "weight_decay",
            self.weight_decay,
            allow_zero=True,
        )


def _classify(
    classifications: dict[int, set[str]],
    parameter: nn.Parameter,
    category: str,
) -> None:
    """Record a semantic category, allowing repeated same-category aliases."""

    classifications.setdefault(id(parameter), set()).add(category)


def _semantic_classifications(
    model: OmegaDecoderLM,
) -> dict[int, set[str]]:
    """Discover the explicit OMEGA-R0-A parameter taxonomy by module owner."""

    classifications: dict[int, set[str]] = {}

    for module in model.modules():
        if isinstance(module, TokenEmbedding):
            _classify(classifications, module.weight, _DECAY)
        elif isinstance(module, GroupedQueryCausalSelfAttention):
            for projection in (
                module.q_proj,
                module.k_proj,
                module.v_proj,
                module.out_proj,
            ):
                _classify(
                    classifications,
                    cast(nn.Parameter, projection.weight),
                    _DECAY,
                )
        elif isinstance(module, SwiGLU):
            for projection in (
                module.gate_proj,
                module.up_proj,
                module.down_proj,
            ):
                _classify(
                    classifications,
                    cast(nn.Parameter, projection.weight),
                    _DECAY,
                )
        elif isinstance(module, LMHead):
            _classify(classifications, module.weight, _DECAY)
        elif isinstance(module, RMSNorm):
            _classify(classifications, module.weight, _NO_DECAY)

    return classifications


def _parameter_aliases(model: OmegaDecoderLM) -> dict[int, tuple[str, ...]]:
    """Return every logical model name associated with each Parameter."""

    aliases: dict[int, list[str]] = {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        aliases.setdefault(id(parameter), []).append(name)
    return {
        parameter_id: tuple(names)
        for parameter_id, names in aliases.items()
    }


def _describe_parameter(
    parameter: nn.Parameter,
    aliases: dict[int, tuple[str, ...]],
) -> str:
    """Return stable logical names for a parameter diagnostic."""

    names = aliases.get(id(parameter), ())
    if names:
        return ", ".join(names)
    return f"unregistered Parameter with shape {tuple(parameter.shape)}"


def _ordered_parameter_groups(
    model: OmegaDecoderLM,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Return complete disjoint trainable groups in model traversal order."""

    classifications = _semantic_classifications(model)
    aliases = _parameter_aliases(model)

    conflicting_ids = {
        parameter_id
        for parameter_id, categories in classifications.items()
        if _DECAY in categories and _NO_DECAY in categories
    }
    if conflicting_ids:
        conflicting_names = [
            ", ".join(aliases.get(parameter_id, (str(parameter_id),)))
            for parameter_id in conflicting_ids
        ]
        raise RuntimeError(
            "OMEGA AdamW semantic classification overlap for: "
            + "; ".join(conflicting_names)
        )

    decay_parameters: list[nn.Parameter] = []
    no_decay_parameters: list[nn.Parameter] = []
    trainable_ids: set[int] = set()

    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue

        parameter_id = id(parameter)
        if parameter_id in trainable_ids:
            raise RuntimeError(
                "OMEGA AdamW model traversal produced duplicate trainable "
                f"parameter identity for {_describe_parameter(parameter, aliases)}"
            )
        trainable_ids.add(parameter_id)

        categories = classifications.get(parameter_id, set())
        if categories == {_DECAY}:
            decay_parameters.append(parameter)
        elif categories == {_NO_DECAY}:
            no_decay_parameters.append(parameter)
        elif not categories:
            raise RuntimeError(
                "OMEGA AdamW found unknown trainable parameter: "
                f"{_describe_parameter(parameter, aliases)}"
            )
        else:
            raise RuntimeError(
                "OMEGA AdamW found conflicting semantic classifications for: "
                f"{_describe_parameter(parameter, aliases)}"
            )

    if not trainable_ids:
        raise ValueError(
            "build_adamw requires at least one trainable OMEGA model parameter"
        )

    decay_ids = {id(parameter) for parameter in decay_parameters}
    no_decay_ids = {id(parameter) for parameter in no_decay_parameters}
    if decay_ids & no_decay_ids:
        raise RuntimeError(
            "OMEGA AdamW final parameter groups overlap by identity"
        )

    final_parameters = decay_parameters + no_decay_parameters
    final_ids = [id(parameter) for parameter in final_parameters]
    if len(final_ids) != len(set(final_ids)):
        raise RuntimeError(
            "OMEGA AdamW final parameter membership contains duplicate identities"
        )
    if set(final_ids) != trainable_ids:
        raise RuntimeError(
            "OMEGA AdamW final parameter groups do not exactly cover all "
            "trainable model parameters"
        )

    return decay_parameters, no_decay_parameters


def build_adamw(
    model: OmegaDecoderLM,
    config: AdamWConfig,
) -> torch.optim.AdamW:
    """Build standard AdamW with the OMEGA-R0-A semantic decay policy."""

    if not isinstance(model, OmegaDecoderLM):
        raise TypeError(
            "model must be an OmegaDecoderLM, "
            f"got {type(model).__name__}"
        )
    if not isinstance(config, AdamWConfig):
        raise TypeError(
            "config must be an AdamWConfig, "
            f"got {type(config).__name__}"
        )

    embedding_weight = model.token_embedding.weight
    lm_head_weight = model.lm_head.weight
    actually_tied = embedding_weight is lm_head_weight
    if model.config.tie_word_embeddings != actually_tied:
        raise RuntimeError(
            "OmegaConfig tie_word_embeddings does not match the actual "
            "token embedding / LM-head parameter identity"
        )

    decay_parameters, no_decay_parameters = _ordered_parameter_groups(model)

    parameter_groups: list[dict[str, Any]] = []
    if decay_parameters:
        parameter_groups.append(
            {
                "params": decay_parameters,
                "weight_decay": config.weight_decay,
            }
        )
    if no_decay_parameters:
        parameter_groups.append(
            {
                "params": no_decay_parameters,
                "weight_decay": 0.0,
            }
        )

    return torch.optim.AdamW(
        parameter_groups,
        lr=config.lr,
        betas=config.betas,
        eps=config.eps,
        weight_decay=config.weight_decay,
    )
