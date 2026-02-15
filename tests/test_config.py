"""Tests for gap_bit2bit_ssres.config."""

import numpy as np
import pytest

from gap_bit2bit_ssres.config import (
    DataDimensionality,
    NormalizationParams,
    SplitParams,
    StrategyOutput,
)


class TestDataDimensionality:
    def test_enum_values(self):
        assert DataDimensionality.XY.value == "xy"
        assert DataDimensionality.XYZ.value == "xyz"
        assert DataDimensionality.XYT.value == "xyt"
        assert DataDimensionality.XYZT.value == "xyzt"
        assert DataDimensionality.AUTO.value == "auto"

    def test_from_string(self):
        assert DataDimensionality("xy") == DataDimensionality.XY
        assert DataDimensionality("auto") == DataDimensionality.AUTO


class TestSplitParams:
    def test_default_construction(self):
        sp = SplitParams()
        assert sp.method == "signal"
        assert sp.min_p == pytest.approx(1e-6)
        assert sp.max_p == pytest.approx(1.0 - 1e-6)
        assert sp.p_list == []

    def test_min_p_ge_max_p_raises(self):
        with pytest.raises(ValueError, match=r"min_p.*must be < max_p"):
            SplitParams(min_p=0.5, max_p=0.5)
        with pytest.raises(ValueError, match=r"min_p.*must be < max_p"):
            SplitParams(min_p=0.7, max_p=0.3)

    def test_min_p_out_of_range(self):
        with pytest.raises(ValueError, match="min_p must be in"):
            SplitParams(min_p=0.0)
        with pytest.raises(ValueError, match="min_p must be in"):
            SplitParams(min_p=1.0)

    def test_max_p_out_of_range(self):
        with pytest.raises(ValueError, match="max_p must be in"):
            SplitParams(max_p=0.0, min_p=1e-6)
        with pytest.raises(ValueError, match="max_p must be in"):
            SplitParams(max_p=1.0)

    def test_list_method_requires_p_list(self):
        with pytest.raises(ValueError, match="p_list cannot be empty"):
            SplitParams(method="list", p_list=[])

    def test_p_list_values_out_of_range(self):
        with pytest.raises(ValueError, match="All p_list values"):
            SplitParams(p_list=[0.5, 0.0, 0.3])

    def test_sample_p_signal(self):
        sp = SplitParams(method="signal", min_p=0.2, max_p=0.8)
        rng = np.random.default_rng(42)
        values = [sp.sample_p(rng) for _ in range(100)]
        assert all(0.2 <= v <= 0.8 for v in values)

    def test_sample_p_fixed(self):
        sp = SplitParams(method="fixed", p_list=[0.5])
        rng = np.random.default_rng(0)
        assert sp.sample_p(rng) == 0.5

    def test_sample_p_fixed_no_list(self):
        sp = SplitParams(method="fixed")
        rng = np.random.default_rng(0)
        assert sp.sample_p(rng) == sp.min_p

    def test_sample_p_list(self):
        sp = SplitParams(method="list", p_list=[0.1, 0.3, 0.5])
        rng = np.random.default_rng(42)
        values = [sp.sample_p(rng) for _ in range(50)]
        assert set(values).issubset({0.1, 0.3, 0.5})

    def test_to_dict_from_dict_roundtrip(self):
        sp = SplitParams(method="list", min_p=0.01, max_p=0.99, p_list=[0.3, 0.5])
        d = sp.to_dict()
        sp2 = SplitParams.from_dict(d)
        assert sp2.method == sp.method
        assert sp2.min_p == sp.min_p
        assert sp2.max_p == sp.max_p
        assert sp2.p_list == sp.p_list


class TestNormalizationParams:
    def test_defaults(self):
        np_ = NormalizationParams()
        assert np_.enabled is True
        assert np_.epsilon == pytest.approx(1e-8)

    def test_from_dict_legacy_normalize_key(self):
        np_ = NormalizationParams.from_dict({"normalize": False})
        assert np_.enabled is False

    def test_to_dict(self):
        np_ = NormalizationParams(enabled=False, epsilon=1e-6)
        d = np_.to_dict()
        assert d == {"enabled": False, "epsilon": 1e-6}


class TestStrategyOutput:
    def test_to_dict(self):
        import torch

        inp = torch.zeros(2)
        tgt = torch.ones(2)
        gt = torch.ones(2) * 2
        out = StrategyOutput(input=inp, target=tgt, ground_truth=gt)
        d = out.to_dict()
        assert set(d.keys()) == {"input", "target", "ground_truth", "mask"}
        assert d["mask"] is None
