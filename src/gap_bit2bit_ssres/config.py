"""Configuration dataclasses for GAP/Bit2Bit strategies.

Extracted from ssunet domain/strategies/ — standalone, no ssunet dependency.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal

import numpy as np
from torch import Tensor


class DataDimensionality(Enum):
    """Dimensionality modes for strategy input data.

    Helps strategies correctly interpret tensor dimensions.
    """

    XY = "xy"  # 2D: (C, H, W)
    XYZ = "xyz"  # 3D: (C, D, H, W)
    XYT = "xyt"  # Temporal 2D: (C, T, H, W)
    XYZT = "xyzt"  # 4D: (C, T, D, H, W)
    AUTO = "auto"  # Auto-detect (default, may be ambiguous)


@dataclass
class StrategyOutput:
    """Standard output from all self-supervised strategies.

    Attributes:
        input: Model input tensor
        target: Training target tensor
        ground_truth: Original data for evaluation (may be same as target)
        mask: Optional binary mask for masked losses
    """

    input: Tensor
    target: Tensor
    ground_truth: Tensor
    mask: Tensor | None = None

    def to_dict(self) -> dict[str, Tensor | None]:
        """Convert to dictionary format."""
        return {
            "input": self.input,
            "target": self.target,
            "ground_truth": self.ground_truth,
            "mask": self.mask,
        }


@dataclass
class SplitParams:
    """Parameters for splitting strategies (Binomial, Bernoulli).

    Controls how the split probability (p-value) is sampled during training.

    Methods:
        - "signal": Random uniform between min_p and max_p
        - "fixed": Use first value from p_list or min_p
        - "list": Random choice from p_list
    """

    method: Literal["signal", "fixed", "list"] = "signal"
    min_p: float = 1e-6
    max_p: float = 1.0 - 1e-6
    p_list: list[float] = field(default_factory=list)

    def __post_init__(self):
        """Validate parameters."""
        if not 0 < self.min_p < 1:
            raise ValueError(f"min_p must be in (0, 1), got {self.min_p}")
        if not 0 < self.max_p < 1:
            raise ValueError(f"max_p must be in (0, 1), got {self.max_p}")
        if self.min_p >= self.max_p:
            raise ValueError(f"min_p ({self.min_p}) must be < max_p ({self.max_p})")
        if self.method == "list" and not self.p_list:
            raise ValueError("p_list cannot be empty when method='list'")
        if self.p_list and any(not 0 < p < 1 for p in self.p_list):
            raise ValueError(f"All p_list values must be in (0, 1): {self.p_list}")

    def sample_p(self, rng: np.random.Generator | np.random.RandomState) -> float:
        """Sample a p-value according to the method.

        Args:
            rng: Random number generator (Generator or legacy RandomState)

        Returns:
            Sampled p-value
        """
        if self.method == "signal":
            return float(rng.uniform(self.min_p, self.max_p))
        elif self.method == "fixed":
            return self.p_list[0] if self.p_list else self.min_p
        elif self.method == "list":
            return float(rng.choice(self.p_list))
        else:
            raise ValueError(f"Unknown method: {self.method}")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SplitParams":
        """Create from dictionary."""
        return cls(
            method=data.get("method", "signal"),
            min_p=data.get("min_p", 1e-6),
            max_p=data.get("max_p", 1.0 - 1e-6),
            p_list=data.get("p_list", []),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "method": self.method,
            "min_p": self.min_p,
            "max_p": self.max_p,
            "p_list": self.p_list,
        }


@dataclass
class NormalizationParams:
    """Parameters for target normalization (bit2bit/GAP style).

    When enabled, applies: output = input * mean / (mean + eps)
    This is approximately identity but protects against zero-mean edge cases.
    """

    enabled: bool = True
    epsilon: float = 1e-8

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NormalizationParams":
        """Create from dictionary."""
        enabled = data.get("enabled", data.get("normalize", True))
        return cls(enabled=enabled, epsilon=data.get("epsilon", 1e-8))

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {"enabled": self.enabled, "epsilon": self.epsilon}


__all__ = [
    "DataDimensionality",
    "NormalizationParams",
    "SplitParams",
    "StrategyOutput",
]
