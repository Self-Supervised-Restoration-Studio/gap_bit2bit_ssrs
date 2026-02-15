"""Loss functions for GAP/Bit2Bit photon-limited denoising.

Provides photon distribution losses, masked MSE, and normalized losses.
Extracted from ssunet infrastructure/training/losses/ — fully standalone.

Citations:
    Liu et al., "bit2bit: 1-bit quanta video reconstruction via
    self-supervised photon prediction", NeurIPS 2024.
    arXiv: https://arxiv.org/abs/2410.23247
"""

import math
from typing import Final

import torch
import torch.nn as nn
from torch import Tensor

# ---------------------------------------------------------------------------
# Numerical stability utilities
# ---------------------------------------------------------------------------

EPSILON: Final[float] = 1e-8
LOG_EPSILON: Final[float] = -18.42  # log(1e-8)
MAX_EXP: Final[float] = 88.0  # Maximum safe value for exp() to avoid overflow
MIN_EXP: Final[float] = -88.0  # Minimum safe value for exp() to avoid underflow


def safe_exp(x: Tensor, max_val: float = MAX_EXP) -> Tensor:
    """Numerically stable exponential with clamping."""
    return torch.exp(torch.clamp(x, min=MIN_EXP, max=max_val))


def safe_log(x: Tensor, eps: float = EPSILON) -> Tensor:
    """Numerically stable logarithm."""
    return torch.log(torch.clamp(x, min=eps))


def logsumexp_mean(x: Tensor, dims: tuple[int, ...], keepdim: bool = True) -> Tensor:
    """Compute log(mean(exp(x))) using numerically stable log-sum-exp.

    Equivalent to torch.log(torch.mean(torch.exp(x))) but stable.
    """
    n_elements = 1
    for d in dims:
        n_elements *= x.shape[d]
    log_n = math.log(n_elements)
    return torch.logsumexp(x, dim=dims, keepdim=keepdim) - log_n


# ---------------------------------------------------------------------------
# Photon losses
# ---------------------------------------------------------------------------


class PhotonLoss(nn.Module):
    """Photon distribution loss for 3D volumetric data (B, C, D, H, W).

    Computes a cross-entropy-like loss adapted for photon count data.
    Uses clamping to prevent overflow while maintaining fast performance.
    """

    _SAFE_MAX: float = 40.0

    def __init__(self, epsilon: float = EPSILON):
        super().__init__()
        self.epsilon = epsilon
        self._reduce_dims = (-1, -2, -3, -4)

    def forward(
        self,
        prediction: Tensor,
        target: Tensor,
        mask: Tensor | None = None,
    ) -> Tensor:
        """Compute photon loss.

        :param prediction: Model output in log-space (B, C, D, H, W)
        :param target: Ground truth photon counts (B, C, D, H, W)
        :param mask: Optional binary mask for valid regions
        :returns: Scalar loss tensor
        """
        result = prediction * mask if mask is not None else prediction
        target_masked = target * mask if mask is not None else target

        result_safe = torch.clamp(result, min=-self._SAFE_MAX, max=self._SAFE_MAX)
        exp_energy = torch.exp(result_safe)

        per_image = -torch.mean(result_safe * target_masked, dim=self._reduce_dims, keepdim=True)
        per_image = per_image + torch.log(
            torch.mean(exp_energy, dim=self._reduce_dims, keepdim=True) + self.epsilon
        ) * torch.mean(target_masked, dim=self._reduce_dims, keepdim=True)

        return torch.mean(per_image)


class PhotonLoss2D(nn.Module):
    """Photon distribution loss for 2D data (B, C, H, W).

    Uses log-sum-exp trick for numerical stability.
    """

    def __init__(self, epsilon: float = EPSILON):
        super().__init__()
        self.epsilon = epsilon
        self._reduce_dims = (-1, -2, -3)

    def forward(
        self,
        prediction: Tensor,
        target: Tensor,
        mask: Tensor | None = None,
    ) -> Tensor:
        """Compute photon loss for 2D data.

        :param prediction: Model output in log-space (B, C, H, W)
        :param target: Ground truth photon counts (B, C, H, W)
        :param mask: Optional binary mask for valid regions
        :returns: Scalar loss tensor
        """
        result = prediction * mask if mask is not None else prediction
        target_masked = target * mask if mask is not None else target

        result_clamped = torch.clamp(result, min=MIN_EXP, max=MAX_EXP)
        mean_target = torch.mean(target_masked, dim=self._reduce_dims, keepdim=True)

        neg_correlation = -torch.mean(
            result_clamped * target_masked, dim=self._reduce_dims, keepdim=True
        )
        log_mean_exp = logsumexp_mean(result_clamped, dims=self._reduce_dims, keepdim=True)
        partition_term = log_mean_exp * mean_target

        per_image = neg_correlation + partition_term
        return torch.mean(per_image)


class CombinedPhotonLoss(nn.Module):
    """Combined loss for photon imaging.

    Combines photon distribution loss, MSE, and L1 with configurable weights.
    """

    def __init__(
        self,
        photon_weight: float = 1.0,
        mse_weight: float = 0.1,
        l1_weight: float = 0.0,
        epsilon: float = EPSILON,
    ):
        super().__init__()
        self.photon_weight = photon_weight
        self.mse_weight = mse_weight
        self.l1_weight = l1_weight
        self.epsilon = epsilon

        self.photon_loss = PhotonLoss(epsilon=epsilon)
        self.mse_loss = nn.MSELoss()
        self.l1_loss = nn.L1Loss()

    def forward(
        self,
        prediction: Tensor,
        target: Tensor,
        mask: Tensor | None = None,
    ) -> Tensor:
        """Compute combined loss.

        :param prediction: Model output in log-space
        :param target: Ground truth
        :param mask: Optional binary mask
        :returns: Combined loss value
        """
        total_loss = torch.tensor(0.0, device=prediction.device, dtype=prediction.dtype)

        if self.photon_weight > 0:
            total_loss = total_loss + self.photon_weight * self.photon_loss(
                prediction, target, mask
            )

        exp_pred = safe_exp(prediction)

        if self.mse_weight > 0:
            total_loss = total_loss + self.mse_weight * self.mse_loss(exp_pred, target)

        if self.l1_weight > 0:
            total_loss = total_loss + self.l1_weight * self.l1_loss(exp_pred, target)

        return total_loss


# ---------------------------------------------------------------------------
# Masked loss
# ---------------------------------------------------------------------------


class MaskedMSELoss(nn.Module):
    """MSE loss with mask support for bit2bit-style training."""

    def __init__(self, reduction: str = "mean"):
        super().__init__()
        self.reduction = reduction

    def forward(
        self,
        prediction: Tensor,
        target: Tensor,
        mask: Tensor | None = None,
    ) -> Tensor:
        """Compute masked MSE loss.

        :param prediction: Model output
        :param target: Ground truth
        :param mask: Binary mask — 1 = valid, 0 = ignore
        :returns: Scalar loss tensor
        """
        diff = prediction - target
        squared = diff * diff

        if mask is not None:
            squared = squared * mask
            if self.reduction == "mean":
                return squared.sum() / (mask.sum() + 1e-8)
            elif self.reduction == "sum":
                return squared.sum()
            else:
                return squared
        else:
            if self.reduction == "mean":
                return squared.mean()
            elif self.reduction == "sum":
                return squared.sum()
            else:
                return squared


# ---------------------------------------------------------------------------
# Normalized losses
# ---------------------------------------------------------------------------


class NormalizedMSELoss(nn.Module):
    """Normalized MSE loss with exponential transformation.

    Applies exp to prediction (log-space output), normalizes both by their
    respective means, then computes MSE. Scale-invariant.
    """

    def __init__(self, epsilon: float = EPSILON):
        super().__init__()
        self.epsilon = epsilon
        self._reduce_dims = (-1, -2, -3, -4)

    def forward(
        self,
        prediction: Tensor,
        target: Tensor,
        mask: Tensor | None = None,
    ) -> Tensor:
        """Compute normalized MSE loss.

        :param prediction: Model output in log-space
        :param target: Ground truth
        :param mask: Optional binary mask
        :returns: Scalar loss tensor
        """
        result = prediction * mask if mask is not None else prediction
        target_masked = target * mask if mask is not None else target

        exp_energy = safe_exp(result)

        exp_mean = torch.mean(exp_energy, dim=self._reduce_dims, keepdim=True)
        target_mean = torch.mean(target_masked, dim=self._reduce_dims, keepdim=True)

        exp_energy_norm = exp_energy / torch.clamp(exp_mean, min=self.epsilon)
        target_norm = target_masked / torch.clamp(target_mean, min=self.epsilon)

        diff = exp_energy_norm - target_norm
        return torch.mean(diff * diff)


class NormalizedL1Loss(nn.Module):
    """Normalized L1 loss with exponential transformation.

    Same as NormalizedMSELoss but uses L1 distance. More robust to outliers.
    """

    def __init__(self, epsilon: float = EPSILON):
        super().__init__()
        self.epsilon = epsilon
        self._reduce_dims = (-1, -2, -3, -4)

    def forward(
        self,
        prediction: Tensor,
        target: Tensor,
        mask: Tensor | None = None,
    ) -> Tensor:
        """Compute normalized L1 loss.

        :param prediction: Model output in log-space
        :param target: Ground truth
        :param mask: Optional binary mask
        :returns: Scalar loss tensor
        """
        result = prediction * mask if mask is not None else prediction
        target_masked = target * mask if mask is not None else target

        exp_energy = safe_exp(result)

        exp_mean = torch.mean(exp_energy, dim=self._reduce_dims, keepdim=True)
        target_mean = torch.mean(target_masked, dim=self._reduce_dims, keepdim=True)

        exp_energy_norm = exp_energy / torch.clamp(exp_mean, min=self.epsilon)
        target_norm = target_masked / torch.clamp(target_mean, min=self.epsilon)

        return torch.mean(torch.abs(exp_energy_norm - target_norm))


__all__ = [
    "EPSILON",
    "LOG_EPSILON",
    "MAX_EXP",
    "MIN_EXP",
    "CombinedPhotonLoss",
    "MaskedMSELoss",
    "NormalizedL1Loss",
    "NormalizedMSELoss",
    "PhotonLoss",
    "PhotonLoss2D",
    "logsumexp_mean",
    "safe_exp",
    "safe_log",
]
