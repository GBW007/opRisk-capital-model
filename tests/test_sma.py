"""
test_sma.py
===========
Unit tests for the SMA (Basel IV) model and PoissonLognormalModel.
Run with:  pytest tests/test_sma.py -v
"""

import pytest
import math
import numpy as np
import pandas as pd
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models.sma           import StandardisedMeasurementApproach
from src.models.compound_dist import PoissonLognormalModel, AggregateRiskModel
from src.data.sample_data     import get_historical_losses, get_bi_components
from src.data.constants       import SMA_BI_BUCKETS


# ─── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def bi_comps():
    return get_bi_components()

@pytest.fixture
def loss_hist():
    return get_historical_losses(n_years=10)

@pytest.fixture
def small_bank_bi():
    """BI = €450M → Bucket 1."""
    return {"ILDC": 200, "SC": 150, "FC": 100}

@pytest.fixture
def large_bank_bi():
    """BI = €12.5bn → Bucket 4."""
    return {"ILDC": 6_000, "SC": 4_000, "FC": 2_500}

@pytest.fixture
def min_loss():
    """Minimal history: €5M loss every year for 10 years."""
    rows = [{"year": y, "loss_eur": 5_000_000} for y in range(2015, 2025)]
    return pd.DataFrame(rows)

@pytest.fixture
def large_loss():
    """History including losses > €10M to test large-loss premium."""
    rows = []
    for y in range(2015, 2025):
        rows.append({"year": y, "loss_eur": 5_000_000})
        rows.append({"year": y, "loss_eur": 50_000_000})
    return pd.DataFrame(rows)


# ─── Business Indicator ───────────────────────────────────────────────────────

class TestBusinessIndicator:
    def test_bi_equals_sum_of_components(self, bi_comps, loss_hist):
        model = StandardisedMeasurementApproach(bi_comps, loss_hist)
        assert model.business_indicator() == pytest.approx(sum(bi_comps.values()), rel=1e-9)

    def test_bi_bucket_small_bank(self, small_bank_bi, min_loss):
        """€450M BI → Bucket 1."""
        model = StandardisedMeasurementApproach(small_bank_bi, min_loss)
        assert model.bi_bucket() == "Bucket 1"

    def test_bi_bucket_large_bank(self, large_bank_bi, min_loss):
        """€12.5bn BI → Bucket 4."""
        model = StandardisedMeasurementApproach(large_bank_bi, min_loss)
        assert model.bi_bucket() == "Bucket 4"

    def test_bi_bucket_boundary(self, min_loss):
        """BI exactly €1bn → Bucket 1 (inclusive upper bound)."""
        bi    = {"ILDC": 400, "SC": 300, "FC": 300}
        model = StandardisedMeasurementApproach(bi, min_loss)
        assert model.bi_bucket() == "Bucket 1"


# ─── BIC ──────────────────────────────────────────────────────────────────────

class TestBIC:
    def test_bic_bucket1_exact(self, min_loss):
        """BI = €500M → BIC = 12% × 500 = €60M."""
        bi    = {"ILDC": 200, "SC": 150, "FC": 150}
        model = StandardisedMeasurementApproach(bi, min_loss)
        assert model.bic() == pytest.approx(60.0, rel=1e-4)

    def test_bic_bucket2_marginal(self, min_loss):
        """
        BI = €2,000M → BIC = 12%×1,000 + 15%×1,000 = €270M.
        """
        bi    = {"ILDC": 800, "SC": 700, "FC": 500}
        model = StandardisedMeasurementApproach(bi, min_loss)
        assert model.bic() == pytest.approx(0.12*1_000 + 0.15*1_000, rel=1e-4)

    def test_bic_increases_with_bi(self, min_loss):
        """BIC is monotonically non-decreasing in BI."""
        bics = []
        for scale in [0.5, 1.0, 2.0, 5.0, 15.0, 35.0]:
            bi    = {k: v * scale for k, v in {"ILDC": 400, "SC": 300, "FC": 300}.items()}
            model = StandardisedMeasurementApproach(bi, min_loss)
            bics.append(model.bic())
        assert bics == sorted(bics)

    def test_bic_positive(self, bi_comps, loss_hist):
        assert StandardisedMeasurementApproach(bi_comps, loss_hist).bic() > 0


# ─── Loss Component ───────────────────────────────────────────────────────────

class TestLossComponent:
    def test_lc_with_known_history(self, small_bank_bi, min_loss):
        """
        Annual loss = €5M, 10 years, no large losses.
        LC = 7×5 + 7×0 + 5×5 = €60M.
        """
        model    = StandardisedMeasurementApproach(small_bank_bi, min_loss)
        expected = (7 * 5_000_000 + 7 * 0 + 5 * 5_000_000) / 1e6
        assert model.loss_component() == pytest.approx(expected, rel=1e-4)

    def test_lc_large_loss_premium(self, small_bank_bi, min_loss, large_loss):
        """Large losses (€50M > €10M) increase LC via the large-loss weight."""
        lc_base  = StandardisedMeasurementApproach(small_bank_bi, min_loss).loss_component()
        lc_large = StandardisedMeasurementApproach(small_bank_bi, large_loss).loss_component()
        assert lc_large > lc_base

    def test_lc_positive(self, bi_comps, loss_hist):
        assert StandardisedMeasurementApproach(bi_comps, loss_hist).loss_component() > 0

    def test_missing_columns_raises(self):
        with pytest.raises(ValueError, match="loss_history must contain columns"):
            StandardisedMeasurementApproach(
                {"ILDC": 100, "SC": 100, "FC": 100},
                pd.DataFrame({"year": [2020], "amount": [1_000]}),
            )


# ─── ILM ──────────────────────────────────────────────────────────────────────

class TestILM:
    def test_ilm_formula_when_ratio_is_1(self):
        """When LC = BIC, (LC/BIC)^0.8 = 1 → ILM = ln(e-1+1) = ln(e) = 1.0."""
        ratio = (1.0) ** 0.8
        ilm   = math.log(math.exp(1) - 1 + ratio)
        assert ilm == pytest.approx(1.0, rel=1e-9)

    def test_ilm_above_1_for_realistic_bank(self, bi_comps, loss_hist):
        """Realistic bank (Bucket 2+) should have ILM ≥ 1.0."""
        model = StandardisedMeasurementApproach(bi_comps, loss_hist)
        if model.bi_bucket() != "Bucket 1":
            assert model.ilm() >= 1.0

    def test_ilm_floor_bucket1(self, small_bank_bi, min_loss):
        """Bucket 1 banks: ILM floored at 1.0 even when LC < BIC."""
        model = StandardisedMeasurementApproach(small_bank_bi, min_loss, floor_ilm=True)
        assert model.ilm() >= 1.0

    def test_ilm_no_floor_below_1_large_bi(self, min_loss):
        """Very large BI, tiny losses → LC ≪ BIC → ILM < 1 (no floor)."""
        huge_bi = {"ILDC": 10_000, "SC": 8_000, "FC": 7_000}
        model   = StandardisedMeasurementApproach(huge_bi, min_loss, floor_ilm=False)
        assert model.ilm() < 1.0

    def test_ilm_sensitivity_returns_df(self, bi_comps, loss_hist):
        model = StandardisedMeasurementApproach(bi_comps, loss_hist)
        sens  = model.ilm_sensitivity()
        assert isinstance(sens, pd.DataFrame)
        assert "ILM" in sens.columns
        assert len(sens) == 8

    def test_ilm_sensitivity_monotone(self, bi_comps, loss_hist):
        """ILM must increase as LC multiplier increases (ILM is monotone in LC)."""
        model = StandardisedMeasurementApproach(bi_comps, loss_hist)
        ilms  = model.ilm_sensitivity()["ILM"].tolist()
        assert ilms == sorted(ilms)


# ─── Capital requirement ──────────────────────────────────────────────────────

class TestCapitalRequirement:
    def test_capital_equals_bic_times_ilm(self, bi_comps, loss_hist):
        model = StandardisedMeasurementApproach(bi_comps, loss_hist)
        assert model.capital_requirement() == pytest.approx(
            model.bic() * model.ilm(), rel=1e-4
        )

    def test_capital_positive(self, bi_comps, loss_hist):
        assert StandardisedMeasurementApproach(bi_comps, loss_hist).capital_requirement() > 0

    def test_worse_history_increases_capital(self, bi_comps):
        """Doubling loss history → higher SMA capital."""
        h_base   = get_historical_losses(n_years=10)
        h_double = h_base.copy()
        h_double["loss_eur"] *= 2
        k_base   = StandardisedMeasurementApproach(bi_comps, h_base).capital_requirement()
        k_double = StandardisedMeasurementApproach(bi_comps, h_double).capital_requirement()
        assert k_double > k_base


# ─── Compound Poisson-LogNormal ───────────────────────────────────────────────

class TestPoissonLognormalModel:
    def test_var_above_expected_loss(self):
        model = PoissonLognormalModel(2.0, 13.0, 2.0, n_simulations=50_000)
        assert model.var(0.999) > model.expected_loss()

    def test_expected_loss_analytical(self):
        """Simulated mean ≈ analytical E[S] = λ·exp(μ+σ²/2) within 3%."""
        lam, mu, sig = 3.0, 12.0, 1.5
        model = PoissonLognormalModel(lam, mu, sig, n_simulations=300_000, seed=0)
        model.simulate()
        analytical = lam * math.exp(mu + 0.5 * sig**2)
        sim_mean   = model._aggregate_losses.mean()
        assert sim_mean == pytest.approx(analytical, rel=0.03)

    def test_var_ordering(self):
        """VaR 99.9% > VaR 99.0% > VaR 95.0%."""
        model = PoissonLognormalModel(1.5, 11.0, 2.0, n_simulations=50_000)
        assert model.var(0.999) > model.var(0.990) > model.var(0.950)

    def test_negative_lambda_raises(self):
        with pytest.raises(ValueError):
            PoissonLognormalModel(-1.0, 10.0, 1.0)

    def test_zero_sigma_raises(self):
        with pytest.raises(ValueError):
            PoissonLognormalModel(1.0, 10.0, 0.0)

    def test_unexpected_loss_positive(self):
        model = PoissonLognormalModel(1.0, 12.0, 2.0, n_simulations=50_000)
        assert model.unexpected_loss() > 0

    def test_es_gte_var(self):
        """Expected Shortfall ≥ VaR by definition of ES."""
        model = PoissonLognormalModel(2.0, 13.0, 1.8, n_simulations=50_000)
        assert model.tail_expected_shortfall(0.999) >= model.var(0.999)

    def test_higher_lambda_increases_var(self):
        m1 = PoissonLognormalModel(1.0, 12.0, 2.0, n_simulations=50_000, seed=1)
        m2 = PoissonLognormalModel(5.0, 12.0, 2.0, n_simulations=50_000, seed=1)
        assert m2.var(0.999) > m1.var(0.999)

    def test_higher_sigma_increases_var(self):
        m1 = PoissonLognormalModel(2.0, 12.0, 1.0, n_simulations=50_000, seed=2)
        m2 = PoissonLognormalModel(2.0, 12.0, 3.0, n_simulations=50_000, seed=2)
        assert m2.var(0.999) > m1.var(0.999)

    def test_summary_keys(self):
        model = PoissonLognormalModel(1.5, 11.0, 2.0, n_simulations=20_000)
        s = model.summary()
        assert "VaR 99.9%" in s and "Expected Loss (EL)" in s


class TestAggregateRiskModel:
    def test_portfolio_var_lte_standalone_sum(self):
        """Diversification: portfolio VaR ≤ sum of standalone VaRs."""
        models = [
            PoissonLognormalModel(1.0, 12.0, 2.0, n_simulations=30_000, seed=i)
            for i in range(5)
        ]
        agg  = AggregateRiskModel(models)
        port = agg.portfolio_var()
        s_sum = sum(m.var(0.999) for m in models)
        assert port <= s_sum

    def test_diversification_benefit_non_negative(self):
        models = [
            PoissonLognormalModel(1.0, 12.0, 2.0, n_simulations=30_000, seed=i)
            for i in range(3)
        ]
        assert AggregateRiskModel(models).diversification_benefit() >= 0
