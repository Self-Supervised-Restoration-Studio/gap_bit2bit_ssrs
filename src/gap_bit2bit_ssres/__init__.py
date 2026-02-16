"""GAP/Bit2Bit self-supervised denoising: photon-splitting strategies and losses.

Standalone package — works independently or as an ssres plugin.
Install ssres to enable automatic plugin discovery via entry points.
"""

from .config import DataDimensionality, NormalizationParams, SplitParams, StrategyOutput
from .losses import (
    CombinedPhotonLoss,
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
    "PhotonLoss",
    "PhotonLoss2D",
    # Plugin
    "register",
]


def register():
    """Register GAP/Bit2Bit components as an ssres plugin.

    Called automatically by ssres plugin discovery via entry points.
    Returns None if ssres is not installed (standalone usage).
    """
    try:
        from core.plugin_discovery import PluginContribution, PluginManifest
    except ImportError:
        return None

    return PluginManifest(
        name="gap_bit2bit",
        version="0.1.0",
        description="Photon-splitting strategies and losses (GAP/Bit2Bit)",
        contributions=[
            # Strategies
            PluginContribution(
                category="strategy",
                name="binomial",
                factory=lambda: BinomialStrategy,
            ),
            PluginContribution(
                category="strategy",
                name="bernoulli",
                factory=lambda: BernoulliStrategy,
            ),
            # Losses
            PluginContribution(
                category="loss",
                name="photon",
                factory=lambda: PhotonLoss,
            ),
            PluginContribution(
                category="loss",
                name="photon_2d",
                factory=lambda: PhotonLoss2D,
            ),
            PluginContribution(
                category="loss",
                name="combined_photon",
                factory=lambda: CombinedPhotonLoss,
            ),
        ],
    )
