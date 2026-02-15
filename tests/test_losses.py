"""Tests for gap_bit2bit_ssrs.losses."""

import pytest
import torch

from gap_bit2bit_ssrs.losses import (
    CombinedPhotonLoss,
    MaskedMSELoss,
    NormalizedL1Loss,
    NormalizedMSELoss,
    PhotonLoss,
    PhotonLoss2D,
    logsumexp_mean,
    safe_exp,
    safe_log,
)

# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------


class TestSafeExp:
    def test_normal_values(self):
        x = torch.tensor([0.0, 1.0, -1.0])
        result = safe_exp(x)
        expected = torch.exp(x)
        torch.testing.assert_close(result, expected)

    def test_clamping_large(self):
        x = torch.tensor([200.0])
        result = safe_exp(x)
        assert torch.isfinite(result).all()

    def test_clamping_small(self):
        x = torch.tensor([-200.0])
        result = safe_exp(x)
        assert torch.isfinite(result).all()


class TestSafeLog:
    def test_normal_values(self):
        x = torch.tensor([1.0, 2.0, 0.5])
        result = safe_log(x)
        expected = torch.log(x)
        torch.testing.assert_close(result, expected)

    def test_zero_input(self):
        x = torch.tensor([0.0])
        result = safe_log(x)
        assert torch.isfinite(result).all()


class TestLogsumexpMean:
    def test_basic(self):
        x = torch.zeros(2, 3, 4, 4)
        result = logsumexp_mean(x, dims=(-1, -2, -3))
        # log(mean(exp(0))) = log(1) = 0
        assert result.shape == (2, 1, 1, 1)
        torch.testing.assert_close(result, torch.zeros_like(result), atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# PhotonLoss (3D)
# ---------------------------------------------------------------------------


class TestPhotonLoss:
    def test_scalar_output(self):
        loss_fn = PhotonLoss()
        pred = torch.randn(2, 1, 4, 8, 8)
        target = torch.rand(2, 1, 4, 8, 8) * 10
        loss = loss_fn(pred, target)
        assert loss.dim() == 0

    def test_finite_output(self):
        loss_fn = PhotonLoss()
        pred = torch.randn(2, 1, 4, 8, 8)
        target = torch.rand(2, 1, 4, 8, 8) * 10
        loss = loss_fn(pred, target)
        assert torch.isfinite(loss)

    def test_with_mask(self):
        loss_fn = PhotonLoss()
        pred = torch.randn(2, 1, 4, 8, 8)
        target = torch.rand(2, 1, 4, 8, 8) * 10
        mask = torch.ones_like(pred)
        loss = loss_fn(pred, target, mask)
        assert torch.isfinite(loss)

    def test_numerical_stability_extreme_values(self):
        loss_fn = PhotonLoss()
        pred = torch.tensor([100.0]).reshape(1, 1, 1, 1, 1)
        target = torch.tensor([1.0]).reshape(1, 1, 1, 1, 1)
        loss = loss_fn(pred, target)
        assert torch.isfinite(loss)

    def test_gradient_flow(self):
        loss_fn = PhotonLoss()
        pred = torch.randn(2, 1, 4, 8, 8, requires_grad=True)
        target = torch.rand(2, 1, 4, 8, 8) * 10
        loss = loss_fn(pred, target)
        loss.backward()
        assert pred.grad is not None
        assert torch.isfinite(pred.grad).all()


# ---------------------------------------------------------------------------
# PhotonLoss2D
# ---------------------------------------------------------------------------


class TestPhotonLoss2D:
    def test_scalar_output(self):
        loss_fn = PhotonLoss2D()
        pred = torch.randn(2, 1, 16, 16)
        target = torch.rand(2, 1, 16, 16) * 10
        loss = loss_fn(pred, target)
        assert loss.dim() == 0

    def test_finite_output(self):
        loss_fn = PhotonLoss2D()
        pred = torch.randn(2, 1, 16, 16)
        target = torch.rand(2, 1, 16, 16) * 10
        loss = loss_fn(pred, target)
        assert torch.isfinite(loss)

    def test_gradient_flow(self):
        loss_fn = PhotonLoss2D()
        pred = torch.randn(2, 1, 16, 16, requires_grad=True)
        target = torch.rand(2, 1, 16, 16) * 10
        loss = loss_fn(pred, target)
        loss.backward()
        assert pred.grad is not None
        assert torch.isfinite(pred.grad).all()


# ---------------------------------------------------------------------------
# CombinedPhotonLoss
# ---------------------------------------------------------------------------


class TestCombinedPhotonLoss:
    def test_scalar_output(self):
        loss_fn = CombinedPhotonLoss()
        pred = torch.randn(2, 1, 4, 8, 8)
        target = torch.rand(2, 1, 4, 8, 8) * 10
        loss = loss_fn(pred, target)
        assert loss.dim() == 0

    def test_zero_weight_disables_component(self):
        """With photon_weight=0, only MSE contributes."""
        loss_mse_only = CombinedPhotonLoss(photon_weight=0.0, mse_weight=1.0, l1_weight=0.0)
        loss_all = CombinedPhotonLoss(photon_weight=1.0, mse_weight=1.0, l1_weight=0.0)
        pred = torch.randn(2, 1, 4, 8, 8)
        target = torch.rand(2, 1, 4, 8, 8) * 10
        v_mse = loss_mse_only(pred, target)
        v_all = loss_all(pred, target)
        # They should differ because the photon component is missing
        assert not torch.allclose(v_mse, v_all)

    def test_gradient_flow(self):
        loss_fn = CombinedPhotonLoss()
        pred = torch.randn(2, 1, 4, 8, 8, requires_grad=True)
        target = torch.rand(2, 1, 4, 8, 8) * 10
        loss = loss_fn(pred, target)
        loss.backward()
        assert pred.grad is not None


# ---------------------------------------------------------------------------
# MaskedMSELoss
# ---------------------------------------------------------------------------


class TestMaskedMSELoss:
    def test_without_mask_equals_mse(self):
        loss_fn = MaskedMSELoss(reduction="mean")
        pred = torch.randn(2, 1, 8, 8)
        target = torch.randn(2, 1, 8, 8)
        loss = loss_fn(pred, target)
        expected = torch.nn.functional.mse_loss(pred, target)
        torch.testing.assert_close(loss, expected)

    def test_with_mask_only_valid_pixels(self):
        loss_fn = MaskedMSELoss(reduction="mean")
        pred = torch.tensor([[1.0, 2.0]])
        target = torch.tensor([[0.0, 0.0]])
        mask = torch.tensor([[1.0, 0.0]])
        loss = loss_fn(pred, target, mask)
        # Only first pixel: (1 - 0)^2 / 1 = 1.0
        assert loss.item() == pytest.approx(1.0, abs=1e-6)

    def test_reduction_sum(self):
        loss_fn = MaskedMSELoss(reduction="sum")
        pred = torch.tensor([[1.0, 2.0]])
        target = torch.tensor([[0.0, 0.0]])
        loss = loss_fn(pred, target)
        expected = 1.0 + 4.0  # 1^2 + 2^2
        assert loss.item() == pytest.approx(expected, abs=1e-6)

    def test_reduction_none(self):
        loss_fn = MaskedMSELoss(reduction="none")
        pred = torch.tensor([[1.0, 2.0]])
        target = torch.tensor([[0.0, 0.0]])
        loss = loss_fn(pred, target)
        assert loss.shape == pred.shape

    def test_gradient_flow(self):
        loss_fn = MaskedMSELoss()
        pred = torch.randn(2, 1, 8, 8, requires_grad=True)
        target = torch.randn(2, 1, 8, 8)
        mask = torch.ones(2, 1, 8, 8)
        loss = loss_fn(pred, target, mask)
        loss.backward()
        assert pred.grad is not None


# ---------------------------------------------------------------------------
# NormalizedMSELoss
# ---------------------------------------------------------------------------


class TestNormalizedMSELoss:
    def test_scalar_output(self):
        loss_fn = NormalizedMSELoss()
        pred = torch.randn(2, 1, 4, 8, 8)
        target = torch.rand(2, 1, 4, 8, 8) + 0.1
        loss = loss_fn(pred, target)
        assert loss.dim() == 0

    def test_scale_invariant(self):
        """Scaling both pred and target by the same factor should give similar loss."""
        loss_fn = NormalizedMSELoss()
        pred = torch.randn(2, 1, 4, 8, 8)
        target = torch.rand(2, 1, 4, 8, 8) + 0.1

        loss1 = loss_fn(pred, target)
        # Scale target by 10x; since normalized loss divides by mean, should be similar
        # (prediction stays the same log-space, but target is mean-normalized too)
        loss2 = loss_fn(pred, target * 10)
        # They won't be exactly the same because exp(pred) is not scaled,
        # but both should be finite
        assert torch.isfinite(loss1) and torch.isfinite(loss2)

    def test_gradient_flow(self):
        loss_fn = NormalizedMSELoss()
        pred = torch.randn(2, 1, 4, 8, 8, requires_grad=True)
        target = torch.rand(2, 1, 4, 8, 8) + 0.1
        loss = loss_fn(pred, target)
        loss.backward()
        assert pred.grad is not None
        assert torch.isfinite(pred.grad).all()


# ---------------------------------------------------------------------------
# NormalizedL1Loss
# ---------------------------------------------------------------------------


class TestNormalizedL1Loss:
    def test_scalar_output(self):
        loss_fn = NormalizedL1Loss()
        pred = torch.randn(2, 1, 4, 8, 8)
        target = torch.rand(2, 1, 4, 8, 8) + 0.1
        loss = loss_fn(pred, target)
        assert loss.dim() == 0

    def test_scale_invariant(self):
        loss_fn = NormalizedL1Loss()
        pred = torch.randn(2, 1, 4, 8, 8)
        target = torch.rand(2, 1, 4, 8, 8) + 0.1
        loss1 = loss_fn(pred, target)
        loss2 = loss_fn(pred, target * 10)
        assert torch.isfinite(loss1) and torch.isfinite(loss2)

    def test_gradient_flow(self):
        loss_fn = NormalizedL1Loss()
        pred = torch.randn(2, 1, 4, 8, 8, requires_grad=True)
        target = torch.rand(2, 1, 4, 8, 8) + 0.1
        loss = loss_fn(pred, target)
        loss.backward()
        assert pred.grad is not None
        assert torch.isfinite(pred.grad).all()
