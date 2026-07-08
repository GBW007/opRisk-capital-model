"""
test_tsa.py
===========
Unit tests for The Standardised Approach (TSA) capital model.

Run with:  pytest tests/test_tsa.py -v
"""

import pytest
import numpy as np
import pandas as pd
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models.tsa      import StandardisedApproach
from src.data.constants  import BUSINESS_LINES, TSA_BETA_FACTORS


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def uniform_gi():
    """All BLs earn €100M/yr for 3 years — makes manual verification simple."""
    data = {bl: [100, 100, 100] for bl in BUSINESS_LINES}
    return pd.DataFrame(data, index=["Y1", "Y2", "Y3"]).T


@pytest.fixture
def realistic_gi():
    """Realistic bank GI as used in sample_data.py (single-year snapshot)."""
    from src.data.sample_data import get_gross_income
    return get_gross_income()


@pytest.fixture
def gi_with_one_negative_bl_year():
    """One BL has a negative GI year — tests annual floor logic."""
    data = {bl: [100, 100, 100] for bl in BUSINESS_LINES}
    data["Trading & Sales"] = [200, -500, 200]   # large negative middle year
    return pd.DataFrame(data, index=["Y1", "Y2", "Y3"]).T


# ── Beta factor tests ─────────────────────────────────────────────────────────

class TestBetaFactors:
    def test_beta_values_match_basel(self):
        """Verify β values against Basel II Annex 6."""
        expected = {
            "Corporate Finance":    0.18,
            "Trading & Sales":      0.18,
            "Retail Banking":       0.12,
            "Commercial Banking":   0.15,
            "Payment & Settlement": 0.18,
            "Agency Services":      0.15,
            "Asset Management":     0.12,
            "Retail Brokerage":     0.12,
        }
        for bl, beta in expected.items():
            assert TSA_BETA_FACTORS[bl] == pytest.approx(beta, rel=1e-9), \
                f"β mismatch for {bl}"

    def test_all_8_business_lines_present(self):
        assert len(TSA_BETA_FACTORS) == 8
        assert set(TSA_BETA_FACTORS.keys()) == set(BUSINESS_LINES)

    def test_betas_in_valid_range(self):
        """All β factors must be between 0% and 30%."""
        for bl, beta in TSA_BETA_FACTORS.items():
            assert 0 < beta <= 0.30, f"{bl} β={beta} out of range"


# ── Core formula tests ────────────────────────────────────────────────────────

class TestTSAFormula:
    def test_uniform_capital_calculation(self, uniform_gi):
        """
        Uniform €100M GI per BL:
        Annual = Σ(β_i × 100) = (18+18+12+15+18+15+12+12)% × 100 = 120% × 100 = €120M
        K_TSA  = avg(120, 120, 120) = €120M
        """
        model = StandardisedApproach(uniform_gi)
        expected_annual = sum(TSA_BETA_FACTORS.values()) * 100
        assert model.annual_capital_after_floor().mean() == \
               pytest.approx(expected_annual, rel=1e-6)
        assert model.capital_requirement() == pytest.approx(expected_annual, rel=1e-6)

    def test_weighted_gi_shape(self, uniform_gi):
        """Weighted GI DataFrame should have same shape as input."""
        model = StandardisedApproach(uniform_gi)
        wgi   = model.weighted_gi_by_bl()
        assert wgi.shape == uniform_gi.shape

    def test_annual_floor_prevents_negative_total(self, gi_with_one_negative_bl_year):
        """Even if within-year netting yields <0, annual charge is floored at 0."""
        model  = StandardisedApproach(gi_with_one_negative_bl_year)
        annual = model.annual_capital_after_floor()
        assert (annual >= 0).all(), "Annual capital charges must be non-negative"

    def test_three_year_average(self, realistic_gi):
        """K_TSA = average of 3 annual floored charges."""
        model  = StandardisedApproach(realistic_gi)
        manual = model.annual_capital_after_floor().mean()
        assert model.capital_requirement() == pytest.approx(manual, rel=1e-9)

    def test_capital_greater_than_zero(self, realistic_gi):
        model = StandardisedApproach(realistic_gi)
        assert model.capital_requirement() > 0

    def test_realistic_capital_order_of_magnitude(self, realistic_gi):
        """Realistic mid-size bank: TSA capital should be in €500M–€900M range."""
        model = StandardisedApproach(realistic_gi)
        k = model.capital_requirement()
        assert 400 < k < 1_000, f"Capital {k:.2f}M outside expected range"


# ── Attribution tests ─────────────────────────────────────────────────────────

class TestAttribution:
    def test_capital_by_bl_returns_series(self, uniform_gi):
        model = StandardisedApproach(uniform_gi)
        cb    = model.capital_by_bl()
        assert isinstance(cb, pd.Series)
        assert len(cb) == 8

    def test_capital_by_bl_proportional_to_beta(self, uniform_gi):
        """With uniform GI, contribution is proportional to β."""
        model   = StandardisedApproach(uniform_gi)
        cb      = model.capital_by_bl()
        for bl in BUSINESS_LINES:
            expected = TSA_BETA_FACTORS[bl] * 100
            assert cb[bl] == pytest.approx(expected, rel=1e-6)

    def test_capital_share_sums_to_100(self, uniform_gi):
        model = StandardisedApproach(uniform_gi)
        share = model.capital_share_by_bl()
        # Shares of positive contributors should sum to ~100%
        pos_sum = share[share > 0].sum()
        assert pos_sum == pytest.approx(100.0, rel=1e-4)


# ── Sensitivity analysis ──────────────────────────────────────────────────────

class TestSensitivity:
    def test_beta_sensitivity_returns_df(self, uniform_gi):
        model = StandardisedApproach(uniform_gi)
        sens  = model.beta_sensitivity()
        assert isinstance(sens, pd.DataFrame)
        assert len(sens) == 8

    def test_beta_sensitivity_positive_shock_increases_capital(self, uniform_gi):
        model = StandardisedApproach(uniform_gi)
        sens  = model.beta_sensitivity(shock_pct=0.02)
        assert (sens["Delta (€M)"] > 0).all(), \
            "A positive β shock should always increase capital"

    def test_beta_sensitivity_shock_magnitude(self, uniform_gi):
        """
        With uniform €100M GI, a +2pp β shock on one BL adds €2M to that BL's
        contribution, so K_TSA increases by €2M.
        """
        model = StandardisedApproach(uniform_gi)
        sens  = model.beta_sensitivity(shock_pct=0.02)
        for _, row in sens.iterrows():
            assert row["Delta (€M)"] == pytest.approx(2.0, abs=0.01), \
                f"Unexpected delta for {row['Business Line']}"


# ── Custom beta overrides ─────────────────────────────────────────────────────

class TestCustomBetas:
    def test_custom_beta_overrides(self, uniform_gi):
        """User can pass custom β factors (e.g. for jurisdictional variation)."""
        custom_betas = {bl: 0.20 for bl in BUSINESS_LINES}  # all 20%
        model = StandardisedApproach(uniform_gi, beta_factors=custom_betas)
        expected = 0.20 * 8 * 100   # 8 BLs × 20% × €100M
        assert model.capital_requirement() == pytest.approx(expected, rel=1e-6)

    def test_unknown_bl_raises_error(self, uniform_gi):
        """Passing a GI DataFrame with an unrecognised BL should raise ValueError."""
        bad_gi = uniform_gi.copy()
        bad_gi.index = list(bad_gi.index[:-1]) + ["Unknown BL"]
        with pytest.raises(ValueError, match="Unknown business lines"):
            StandardisedApproach(bad_gi)


# ── Summary / display ─────────────────────────────────────────────────────────

class TestSummary:
    def test_summary_keys(self, uniform_gi):
        model = StandardisedApproach(uniform_gi)
        s = model.summary()
        assert "Capital Requirement K_TSA (€M)" in s
        assert s["Number of Business Lines"] == 8

    def test_show_runs_without_error(self, uniform_gi, capsys):
        model = StandardisedApproach(uniform_gi)
        model.show()
        captured = capsys.readouterr()
        assert "TSA" in captured.out
