"""GAP/Bit2Bit self-supervised denoising: photon-splitting strategies and losses.

Standalone package — no ssunet dependency.
"""

from .config import DataDimensionality, NormalizationParams, SplitParams, StrategyOutput
from .losses import (
    CombinedPhotonLoss,
    MaskedMSELoss,
    NormalizedL1Loss,
    NormalizedMSELoss,
    PhotonLoss,
    PhotonLoss2D,
)
from .strategies import (
    STRATEGIES,
    BaseSelfSupervisedStrategy,
    BaseSplittingStrategy,
    BernoulliStrategy,
    BernoulliValidationStrategy,
    BinomialStrategy,
    BinomialValidationStrategy,
)

__all__ = [
    # Config
    "DataDimensionality",
    "NormalizationParams",
    "SplitParams",
    "StrategyOutput",
    # Strategies
    "BaseSelfSupervisedStrategy",
    "BaseSplittingStrategy",
    "BernoulliStrategy",
    "BernoulliValidationStrategy",
    "BinomialStrategy",
    "BinomialValidationStrategy",
    "STRATEGIES",
    # Losses
    "CombinedPhotonLoss",
    "MaskedMSELoss",
    "NormalizedL1Loss",
    "NormalizedMSELoss",
    "PhotonLoss",
    "PhotonLoss2D",
]
