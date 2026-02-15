# gap-bit2bit-ssres

Photon-splitting strategies and losses for self-supervised denoising of photon-limited images. Part of the [Self-Supervised Restoration Studio](https://github.com/Self-Supervised-Restoration-Studio) ecosystem.

Works standalone or as an [ssres](https://github.com/Self-Supervised-Restoration-Studio/ssres) plugin (discovered automatically via entry points).

## Install

```bash
uv add gap-bit2bit-ssres
```

For development (editable, with local ssres_toolbox):

```bash
git clone https://github.com/Self-Supervised-Restoration-Studio/gap_bit2bit_ssres.git
cd gap_bit2bit_ssres
uv sync --extra dev
```

## What's included

| Module | Key exports | Description |
|--------|------------|-------------|
| `strategies` | `BinomialStrategy`, `BernoulliStrategy` | Photon-splitting strategies with train/validation variants |
| `losses` | `PhotonLoss`, `PhotonLoss2D`, `CombinedPhotonLoss` | Photon distribution losses for 2D and 3D data |
| `config` | `SplitParams`, `StrategyOutput`, `NormalizationParams` | Configuration dataclasses |

## Usage

```python
from gap_bit2bit_ssres import BinomialStrategy, PhotonLoss, SplitParams

strategy = BinomialStrategy(split_params=SplitParams(method="binomial"))
loss_fn = PhotonLoss()
```

## Dependencies

- [ssres_toolbox](https://github.com/Self-Supervised-Restoration-Studio/ssres_toolbox) — shared numerical utilities
- PyTorch >= 2.7.0
- NumPy

## Citation

Liu et al., "bit2bit: 1-bit quanta video reconstruction via self-supervised photon prediction", NeurIPS 2024. [arXiv:2410.23247](https://arxiv.org/abs/2410.23247)

## License

[MIT](LICENSE)
