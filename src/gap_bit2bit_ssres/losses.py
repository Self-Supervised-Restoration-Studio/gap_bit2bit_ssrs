"""Loss functions for GAP/Bit2Bit photon-limited denoising.

Provides photon distribution losses specific to photon-counting imaging.
Extracted from ssunet infrastructure/training/losses/ — fully standalone.

Citations:
    Liu et al., "bit2bit: 1-bit quanta video reconstruction via
    self-supervised photon prediction", NeurIPS 2024.
    arXiv: https://arxiv.org/abs/2410.23247
"""

import torch
import torch.nn as nn
from ssres_toolbox.losses import (
    EPSILON,
    LOG_EPSILON,
    MAX_EXP,
    MIN_EXP,
    logsumexp_mean,
    safe_exp,
    safe_log,
)
from torch import Tensor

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


__all__ = [
    "EPSILON",
    "LOG_EPSILON",
    "MAX_EXP",
    "MIN_EXP",
    "CombinedPhotonLoss",
    "PhotonLoss",
    "PhotonLoss2D",
    "logsumexp_mean",
    "safe_exp",
    "safe_log",
]
