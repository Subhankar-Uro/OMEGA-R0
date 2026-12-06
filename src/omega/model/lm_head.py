"""Language-model output projection for OMEGA."""

from __future__ import annotations

from typing import cast

from torch import Tensor, nn

from omega.model.config import OmegaConfig


class LMHead(nn.Module):
    """Project hidden states to raw vocabulary logits.

    Inputs use shape ``[batch, sequence, d_model]`` and outputs use shape
    ``[batch, sequence, vocab_size]``.
    """

    def __init__(
        self,
        config: OmegaConfig,
        *,
        weight: nn.Parameter | None = None,
    ) -> None:
        super().__init__()

        self.d_model = config.d_model
        self.vocab_size = config.vocab_size
        self.projection = nn.Linear(
            config.d_model,
            config.vocab_size,
            bias=False,
        )

        if weight is not None:
            if not isinstance(weight, nn.Parameter):
                raise TypeError(
                    "LMHead weight must be an nn.Parameter, "
                    f"got {type(weight).__name__}"
                )

            expected_shape = (config.vocab_size, config.d_model)
            if tuple(weight.shape) != expected_shape:
                raise ValueError(
                    "LMHead weight must have shape "
                    f"{expected_shape}, got {tuple(weight.shape)}"
                )

            if not weight.is_floating_point():
                raise ValueError(
                    "LMHead weight must have a floating-point dtype, "
                    f"got {weight.dtype}"
                )

            self.projection.weight = weight

    @property
    def weight(self) -> nn.Parameter:
        """Return the vocabulary projection parameter."""

        return cast(nn.Parameter, self.projection.weight)

    def forward(self, hidden_states: Tensor) -> Tensor:
        """Project rank-3 hidden states directly to raw logits."""

        if hidden_states.ndim != 3:
            raise ValueError(
                "LMHead expects a rank-3 tensor "
                "[batch, sequence, d_model], "
                f"got shape {tuple(hidden_states.shape)}"
            )

        if not hidden_states.is_floating_point():
            raise ValueError(
                "LMHead requires a floating-point input tensor, "
                f"got dtype {hidden_states.dtype}"
            )

        _, sequence_length, input_dim = hidden_states.shape

        if sequence_length <= 0:
            raise ValueError(
                "LMHead requires a positive sequence length, "
                f"got {sequence_length}"
            )

        if input_dim != self.d_model:
            raise ValueError(
                "Expected final dimension "
                f"{self.d_model}, got {input_dim}"
            )

        return self.projection(hidden_states)
