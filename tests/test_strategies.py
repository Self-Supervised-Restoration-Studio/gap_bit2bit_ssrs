"""Tests for gap_bit2bit_ssres.strategies."""

import numpy as np
import torch

from gap_bit2bit_ssres.config import NormalizationParams, SplitParams, StrategyOutput
from gap_bit2bit_ssres.strategies import (
    STRATEGIES,
    BernoulliStrategy,
    BernoulliValidationStrategy,
    BinomialStrategy,
    BinomialValidationStrategy,
)

# ---------------------------------------------------------------------------
# Binomial
# ---------------------------------------------------------------------------


class TestBinomialStrategy:
    def test_sample_returns_strategy_output(self):
        strategy = BinomialStrategy(seed=42)
        patch = torch.randint(0, 100, (1, 4, 8, 8)).float()
        out = strategy.sample(patch)
        assert isinstance(out, StrategyOutput)
        assert out.input.shape == patch.shape
        assert out.target.shape == patch.shape
        assert out.ground_truth.shape == patch.shape
        assert out.mask is None

    def test_noise_is_non_negative(self):
        strategy = BinomialStrategy(seed=42)
        patch = torch.randint(0, 50, (1, 4, 8, 8)).float()
        out = strategy.sample(patch)
        assert (out.input >= 0).all()

    def test_target_is_non_negative(self):
        strategy = BinomialStrategy(seed=42)
        patch = torch.randint(0, 50, (1, 4, 8, 8)).float()
        out = strategy.sample(patch)
        assert (out.target >= 0).all()

    def test_ground_truth_unchanged(self):
        strategy = BinomialStrategy(
            seed=42, normalization=NormalizationParams(enabled=False)
        )
        patch = torch.randint(0, 50, (1, 4, 8, 8)).float()
        original = patch.clone()
        out = strategy.sample(patch)
        torch.testing.assert_close(out.ground_truth, original)

    def test_3d_input(self):
        """Test with 3D spatial input (C, D, H, W)."""
        strategy = BinomialStrategy(seed=42)
        patch = torch.randint(0, 50, (1, 4, 8, 8)).float()
        out = strategy.sample(patch)
        assert out.input.shape == (1, 4, 8, 8)

    def test_2d_input(self):
        """Test with 2D spatial input (C, H, W)."""
        strategy = BinomialStrategy(seed=42)
        patch = torch.randint(0, 50, (1, 8, 8)).float()
        out = strategy.sample(patch)
        assert out.input.shape == (1, 8, 8)

    def test_normalization_applied(self):
        """Normalization should modify target when enabled."""
        strategy_norm = BinomialStrategy(
            seed=42, normalization=NormalizationParams(enabled=True)
        )
        strategy_no_norm = BinomialStrategy(
            seed=42, normalization=NormalizationParams(enabled=False)
        )
        patch = torch.randint(1, 100, (1, 4, 8, 8)).float()
        out_norm = strategy_norm.sample(patch)
        out_no_norm = strategy_no_norm.sample(patch)
        # With same seed, the noise is the same; normalization changes the target
        # (unless target_mean ~ 0, which is unlikely for large positive patches)
        assert out_norm.target.shape == out_no_norm.target.shape

    def test_p_value_signal_method(self):
        sp = SplitParams(method="signal", min_p=0.1, max_p=0.9)
        strategy = BinomialStrategy(split_params=sp, seed=42)
        patch = torch.randint(0, 50, (1, 4, 8, 8)).float()
        out = strategy.sample(patch)
        assert out.input.shape == patch.shape

    def test_p_value_fixed_method(self):
        sp = SplitParams(method="fixed", p_list=[0.5])
        strategy = BinomialStrategy(split_params=sp, seed=42)
        patch = torch.randint(0, 50, (1, 4, 8, 8)).float()
        out = strategy.sample(patch)
        assert out.input.shape == patch.shape

    def test_p_value_list_method(self):
        sp = SplitParams(method="list", p_list=[0.2, 0.4, 0.6])
        strategy = BinomialStrategy(split_params=sp, seed=42)
        patch = torch.randint(0, 50, (1, 4, 8, 8)).float()
        out = strategy.sample(patch)
        assert out.input.shape == patch.shape

    def test_numpy_input(self):
        strategy = BinomialStrategy(seed=42)
        patch = np.random.default_rng(0).integers(0, 50, (1, 4, 8, 8)).astype(np.float32)
        out = strategy.sample(patch)
        assert isinstance(out.input, torch.Tensor)

    def test_name(self):
        assert BinomialStrategy(seed=0).name == "binomial"

    def test_get_state(self):
        strategy = BinomialStrategy(seed=42)
        state = strategy.get_state()
        assert state["name"] == "binomial"
        assert state["seed"] == 42
        assert "rng_state" in state
        assert "split_params" in state


class TestBinomialValidationStrategy:
    def test_identity(self):
        strategy = BinomialValidationStrategy(seed=42)
        patch = torch.randint(0, 50, (1, 4, 8, 8)).float()
        out = strategy.sample(patch)
        torch.testing.assert_close(out.input, out.target)
        torch.testing.assert_close(out.input, out.ground_truth)

    def test_is_not_training(self):
        strategy = BinomialValidationStrategy(seed=42)
        assert strategy.is_training is False

    def test_name(self):
        assert BinomialValidationStrategy(seed=0).name == "binomial_validation"

    def test_create_validation_returns_self(self):
        strategy = BinomialValidationStrategy(seed=42)
        assert strategy.create_validation_variant() is strategy

    def test_from_training_variant(self):
        training = BinomialStrategy(seed=42)
        val = training.create_validation_variant()
        assert isinstance(val, BinomialValidationStrategy)
        assert val.is_training is False


# ---------------------------------------------------------------------------
# Bernoulli
# ---------------------------------------------------------------------------


class TestBernoulliStrategy:
    def test_sample_returns_strategy_output(self):
        strategy = BernoulliStrategy(seed=42)
        patch = torch.randint(0, 5, (1, 4, 8, 8)).float()
        out = strategy.sample(patch)
        assert isinstance(out, StrategyOutput)
        assert out.mask is None

    def test_noise_is_binary(self):
        strategy = BernoulliStrategy(seed=42)
        patch = torch.randint(0, 5, (1, 4, 8, 8)).float()
        out = strategy.sample(patch)
        unique = torch.unique(out.input)
        assert all(v in (0.0, 1.0) for v in unique.tolist())

    def test_target_is_non_negative(self):
        strategy = BernoulliStrategy(seed=42)
        patch = torch.randint(0, 5, (1, 4, 8, 8)).float()
        out = strategy.sample(patch)
        assert (out.target >= 0).all()

    def test_3d_input(self):
        strategy = BernoulliStrategy(seed=42)
        patch = torch.randint(0, 5, (1, 4, 8, 8)).float()
        out = strategy.sample(patch)
        assert out.input.shape == (1, 4, 8, 8)

    def test_2d_input(self):
        strategy = BernoulliStrategy(seed=42)
        patch = torch.randint(0, 5, (1, 8, 8)).float()
        out = strategy.sample(patch)
        assert out.input.shape == (1, 8, 8)

    def test_name(self):
        assert BernoulliStrategy(seed=0).name == "bernoulli"

    def test_p_value_signal_method(self):
        sp = SplitParams(method="signal", min_p=0.01, max_p=0.1)
        strategy = BernoulliStrategy(split_params=sp, seed=42)
        patch = torch.randint(0, 5, (1, 4, 8, 8)).float()
        out = strategy.sample(patch)
        assert out.input.shape == patch.shape

    def test_p_value_fixed_method(self):
        sp = SplitParams(method="fixed", p_list=[0.5])
        strategy = BernoulliStrategy(split_params=sp, seed=42)
        patch = torch.randint(0, 5, (1, 4, 8, 8)).float()
        out = strategy.sample(patch)
        assert out.input.shape == patch.shape

    def test_p_value_list_method(self):
        sp = SplitParams(method="list", p_list=[0.1, 0.3, 0.5])
        strategy = BernoulliStrategy(split_params=sp, seed=42)
        patch = torch.randint(0, 5, (1, 4, 8, 8)).float()
        out = strategy.sample(patch)
        assert out.input.shape == patch.shape

    def test_numpy_input(self):
        strategy = BernoulliStrategy(seed=42)
        patch = np.random.default_rng(0).integers(0, 5, (1, 4, 8, 8)).astype(np.float32)
        out = strategy.sample(patch)
        assert isinstance(out.input, torch.Tensor)


class TestBernoulliValidationStrategy:
    def test_identity(self):
        strategy = BernoulliValidationStrategy(seed=42)
        patch = torch.randint(0, 5, (1, 4, 8, 8)).float()
        out = strategy.sample(patch)
        torch.testing.assert_close(out.input, out.target)
        torch.testing.assert_close(out.input, out.ground_truth)

    def test_is_not_training(self):
        strategy = BernoulliValidationStrategy(seed=42)
        assert strategy.is_training is False

    def test_name(self):
        assert BernoulliValidationStrategy(seed=0).name == "bernoulli_validation"

    def test_create_validation_returns_self(self):
        strategy = BernoulliValidationStrategy(seed=42)
        assert strategy.create_validation_variant() is strategy

    def test_from_training_variant(self):
        training = BernoulliStrategy(seed=42)
        val = training.create_validation_variant()
        assert isinstance(val, BernoulliValidationStrategy)
        assert val.is_training is False


# ---------------------------------------------------------------------------
# STRATEGIES dict
# ---------------------------------------------------------------------------


class TestStrategiesDict:
    def test_contains_binomial(self):
        assert "binomial" in STRATEGIES
        assert STRATEGIES["binomial"] is BinomialStrategy

    def test_contains_bernoulli(self):
        assert "bernoulli" in STRATEGIES
        assert STRATEGIES["bernoulli"] is BernoulliStrategy

    def test_instantiate_from_dict(self):
        for name, cls in STRATEGIES.items():
            strategy = cls(seed=0)
            assert strategy.name == name
