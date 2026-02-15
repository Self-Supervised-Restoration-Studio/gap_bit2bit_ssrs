"""Self-supervised photon-splitting strategies for GAP/Bit2Bit denoising.

Provides Binomial and Bernoulli splitting strategies extracted from ssunet.
Fully standalone — no ssunet dependency.

Citations:
    Krull et al., "Image Denoising and the Generative Accumulation of
    Photons", WACV 2024. arXiv: https://arxiv.org/abs/2307.06607

    Liu et al., "bit2bit: 1-bit quanta video reconstruction via
    self-supervised photon prediction", NeurIPS 2024.
    arXiv: https://arxiv.org/abs/2410.23247
"""

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import torch
from torch import Tensor

from .config import DataDimensionality, NormalizationParams, SplitParams, StrategyOutput


class BaseSelfSupervisedStrategy(ABC):
    """Abstract base class for self-supervised denoising strategies.

    All strategies must implement:
    - sample(): Generate training data from input patch
    - create_validation_variant(): Create deterministic validation version
    - name property: Unique identifier
    """

    def __init__(
        self,
        normalization: NormalizationParams | None = None,
        seed: int | None = None,
        is_training: bool = True,
        dimensionality: DataDimensionality | str = DataDimensionality.AUTO,
    ):
        """Initialize strategy.

        Args:
            normalization: Target normalization parameters
            seed: Random seed for reproducibility
            is_training: Whether this is for training (True) or validation (False)
            dimensionality: Data dimensionality mode for correct tensor interpretation.
        """
        self._normalization = normalization or NormalizationParams()
        self._seed = seed
        self._is_training = is_training
        self._rng = np.random.default_rng(seed)
        if isinstance(dimensionality, str):
            dimensionality = DataDimensionality(dimensionality)
        self._dimensionality = dimensionality

    @property
    @abstractmethod
    def name(self) -> str:
        """Strategy identifier."""
        ...

    @property
    def requires_mask(self) -> bool:
        """Whether strategy generates a loss mask."""
        return False

    @property
    def requires_temporal(self) -> bool:
        """Whether strategy requires temporal dimension."""
        return False

    @property
    def is_training(self) -> bool:
        """Whether this is a training variant."""
        return self._is_training

    @property
    def dimensionality(self) -> DataDimensionality:
        """Data dimensionality mode."""
        return self._dimensionality

    @abstractmethod
    def sample(self, patch: Tensor | np.ndarray, **kwargs) -> StrategyOutput:
        """Generate training data from input patch.

        Args:
            patch: Input data tensor, typically (C, D, H, W) or (T, C, D, H, W)
            **kwargs: Additional arguments

        Returns:
            StrategyOutput with input, target, ground_truth, and optional mask
        """
        ...

    @abstractmethod
    def create_validation_variant(self) -> "BaseSelfSupervisedStrategy":
        """Create a deterministic validation version of this strategy."""
        ...

    def get_state(self) -> dict[str, Any]:
        """Get strategy state for checkpointing."""
        return {
            "name": self.name,
            "seed": self._seed,
            "is_training": self._is_training,
            "dimensionality": self._dimensionality.value,
            "rng_state": self._rng.bit_generator.state,
        }

    def set_state(self, state: dict[str, Any]) -> None:
        """Restore strategy state from checkpoint."""
        if "rng_state" in state:
            self._rng.bit_generator.state = state["rng_state"]
        if "dimensionality" in state:
            self._dimensionality = DataDimensionality(state["dimensionality"])

    def _to_tensor(self, data: Tensor | np.ndarray) -> Tensor:
        """Convert numpy array to tensor if needed."""
        if isinstance(data, np.ndarray):
            return torch.from_numpy(data)
        return data

    def _normalize_target(self, target: Tensor, reference: Tensor | None = None) -> Tensor:
        """Normalize target using bit2bit/GAP method.

        Applies: output = input * mean / (mean + eps)
        """
        if not self._normalization.enabled:
            return target

        target_mean = target.mean()
        return target * target_mean / (target_mean + self._normalization.epsilon)


class BaseSplittingStrategy(BaseSelfSupervisedStrategy):
    """Base class for splitting strategies (Binomial, Bernoulli).

    These strategies split a signal into input and target components
    using probabilistic sampling.
    """

    def __init__(
        self,
        split_params: SplitParams | None = None,
        normalization: NormalizationParams | None = None,
        seed: int | None = None,
        is_training: bool = True,
        dimensionality: DataDimensionality | str = DataDimensionality.AUTO,
    ):
        """Initialize splitting strategy.

        Args:
            split_params: Parameters for p-value sampling
            normalization: Target normalization parameters
            seed: Random seed
            is_training: Training or validation mode
            dimensionality: Data dimensionality mode
        """
        super().__init__(normalization, seed, is_training, dimensionality)
        self._split_params = split_params or SplitParams()

    def _sample_p(self) -> float:
        """Sample a p-value according to split parameters."""
        if not self._is_training:
            return self._split_params.p_list[0] if self._split_params.p_list else 0.5
        return self._split_params.sample_p(self._rng)

    def get_state(self) -> dict[str, Any]:
        """Get strategy state."""
        state = super().get_state()
        state["split_params"] = self._split_params.to_dict()
        return state


# ---------------------------------------------------------------------------
# Binomial strategy
# ---------------------------------------------------------------------------


class BinomialStrategy(BaseSplittingStrategy):
    """Binomial splitting strategy for photon-limited imaging.

    Splits a signal by treating each pixel value as a count and sampling
    from a binomial distribution. Creates two statistically independent
    noisy observations of the same underlying signal.

    Algorithm:
        1. Sample p-value according to split_params
        2. For each pixel with value N: noise = Binomial(N, p)
        3. target = input - noise
        4. Optionally normalize target
    """

    @property
    def name(self) -> str:
        return "binomial"

    def sample(self, patch: Tensor | np.ndarray, **kwargs) -> StrategyOutput:
        """Generate training pair using binomial splitting.

        Args:
            patch: Input data tensor (C, D, H, W) with non-negative values.
                   Values are treated as photon counts.
            **kwargs: Additional arguments (ignored)

        Returns:
            StrategyOutput with input=noise, target=remaining, ground_truth=original
        """
        patch = self._to_tensor(patch)
        ground_truth = patch.clone()

        p_value = self._sample_p()
        noise = self._sample_binomial_noise(patch, p_value)

        target = (patch - noise).clamp(min=0)
        target = self._normalize_target(target, reference=patch)

        return StrategyOutput(
            input=noise,
            target=target,
            ground_truth=ground_truth,
            mask=None,
        )

    def _sample_binomial_noise(self, patch: Tensor, p_value: float) -> Tensor:
        """Sample noise using binomial distribution.

        Args:
            patch: Input patch with photon counts
            p_value: Probability for binomial sampling

        Returns:
            Noise tensor sampled from Binomial(patch, p_value)
        """
        counts = patch.clamp(min=0)

        max_val = counts.max().item()
        if max_val <= 1.0 and self._is_training:
            import warnings

            warnings.warn(
                "BinomialStrategy received data with max <= 1.0. "
                "This suggests normalized data, which will truncate to 0 or 1 counts. "
                "Consider using BernoulliStrategy for normalized data, or provide "
                "raw photon counts.",
                UserWarning,
                stacklevel=2,
            )

        use_normal_approx = max_val > 1000 or (
            max_val > 100 and max_val * min(p_value, 1 - p_value) > 5
        )

        if not use_normal_approx:
            counts_int = counts.long()
            probs_tensor = torch.full_like(counts_int, p_value, dtype=torch.float)
            noise = torch.distributions.Binomial(
                total_count=counts_int,
                probs=probs_tensor,
            ).sample()
        else:
            mean = counts * p_value
            std = torch.sqrt(counts * p_value * (1 - p_value) + 1e-8)
            noise = torch.normal(mean, std).clamp(min=0)

        return noise.float()

    def create_validation_variant(self) -> "BinomialStrategy":
        """Create validation variant with fixed p-value and no normalization."""
        return BinomialValidationStrategy(
            split_params=self._split_params,
            normalization=self._normalization,
            seed=self._seed,
            dimensionality=self._dimensionality,
        )


class BinomialValidationStrategy(BinomialStrategy):
    """Validation variant of BinomialStrategy.

    Uses identity transformation (input = target) for clean evaluation.
    """

    def __init__(self, **kwargs):
        kwargs["is_training"] = False
        super().__init__(**kwargs)

    @property
    def name(self) -> str:
        return "binomial_validation"

    def sample(self, patch: Tensor | np.ndarray, **kwargs) -> StrategyOutput:
        """Return identity for validation (input = target)."""
        patch = self._to_tensor(patch)
        return StrategyOutput(
            input=patch.clone(),
            target=patch.clone(),
            ground_truth=patch.clone(),
            mask=None,
        )

    def create_validation_variant(self) -> "BinomialValidationStrategy":
        """Return self (already validation variant)."""
        return self


# ---------------------------------------------------------------------------
# Bernoulli strategy
# ---------------------------------------------------------------------------


class BernoulliStrategy(BaseSplittingStrategy):
    """Bernoulli splitting strategy for extreme photon-limited imaging.

    Uses Bernoulli distribution producing binary (0 or 1) noise values.
    Particularly suited for extremely low photon count scenarios.

    Algorithm:
        1. Sample p-value according to split_params
        2. Compute probability: prob = clamp(input * p_value, 0, 1)
        3. noise = Bernoulli(prob)
        4. target = input - noise
        5. Optionally normalize target
    """

    @property
    def name(self) -> str:
        return "bernoulli"

    def sample(self, patch: Tensor | np.ndarray, **kwargs) -> StrategyOutput:
        """Generate training pair using Bernoulli splitting.

        Args:
            patch: Input data tensor (C, D, H, W) with non-negative values
            **kwargs: Additional arguments (ignored)

        Returns:
            StrategyOutput with input=noise (binary), target=remaining, ground_truth=original
        """
        patch = self._to_tensor(patch)
        ground_truth = patch.clone()

        p_value = self._sample_p()
        noise = self._sample_bernoulli_noise(patch, p_value)

        target = (patch - noise).clamp(min=0)
        target = self._normalize_target(target, reference=patch)

        return StrategyOutput(
            input=noise,
            target=target,
            ground_truth=ground_truth,
            mask=None,
        )

    def _sample_bernoulli_noise(self, patch: Tensor, p_value: float) -> Tensor:
        """Sample noise using Bernoulli distribution.

        The probability at each pixel is proportional to its value.

        Args:
            patch: Input patch
            p_value: Scaling factor for probabilities

        Returns:
            Binary noise tensor (0s and 1s)
        """
        probabilities = torch.clamp(patch * p_value, 0.0, 1.0)
        return torch.bernoulli(probabilities)

    def create_validation_variant(self) -> "BernoulliStrategy":
        """Create validation variant."""
        return BernoulliValidationStrategy(
            split_params=self._split_params,
            normalization=self._normalization,
            seed=self._seed,
            dimensionality=self._dimensionality,
        )


class BernoulliValidationStrategy(BernoulliStrategy):
    """Validation variant of BernoulliStrategy.

    Uses identity transformation for clean evaluation.
    """

    def __init__(self, **kwargs):
        kwargs["is_training"] = False
        super().__init__(**kwargs)

    @property
    def name(self) -> str:
        return "bernoulli_validation"

    def sample(self, patch: Tensor | np.ndarray, **kwargs) -> StrategyOutput:
        """Return identity for validation."""
        patch = self._to_tensor(patch)
        return StrategyOutput(
            input=patch.clone(),
            target=patch.clone(),
            ground_truth=patch.clone(),
            mask=None,
        )

    def create_validation_variant(self) -> "BernoulliValidationStrategy":
        """Return self (already validation variant)."""
        return self


# ---------------------------------------------------------------------------
# Simple name-based lookup
# ---------------------------------------------------------------------------

STRATEGIES: dict[str, type[BaseSplittingStrategy]] = {
    "binomial": BinomialStrategy,
    "bernoulli": BernoulliStrategy,
}

__all__ = [
    "BaseSelfSupervisedStrategy",
    "BaseSplittingStrategy",
    "BernoulliStrategy",
    "BernoulliValidationStrategy",
    "BinomialStrategy",
    "BinomialValidationStrategy",
    "STRATEGIES",
]
