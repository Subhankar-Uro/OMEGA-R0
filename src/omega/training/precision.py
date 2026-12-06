"""CUDA automatic mixed-precision configuration for OMEGA-R0-A."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class CudaAMPConfig:
    """Select the reduced-precision dtype for CUDA autocast.

    Absence of this configuration means ordinary FP32 training. The model and
    optimizer continue to own FP32 parameters and state; this configuration
    controls eligible forward operations only.
    """

    dtype: torch.dtype

    def __post_init__(self) -> None:
        """Accept only the CUDA AMP dtypes supported by this milestone."""

        if not isinstance(self.dtype, torch.dtype):
            raise TypeError(
                "dtype must be a torch.dtype, "
                f"got {self.dtype!r}"
            )

        if self.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(
                "dtype must be torch.bfloat16 or torch.float16, "
                f"got {self.dtype}"
            )
