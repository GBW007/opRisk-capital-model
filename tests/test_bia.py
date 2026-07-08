"""
test_bia.py
===========
Unit tests for the Basic Indicator Approach (BIA) capital model.

Run with:  pytest tests/test_bia.py -v
"""

import pytest
import numpy as np
import pandas as pd
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models.bia import BasicIndicatorApproach
from src.data.constants import BIA_ALPHA


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def simple_gi():
    """Three years of equal positive GI → easy manual verification."""
    return pd.Series({"Year-3": 100, "Year-2": 100, "Year-1": 100})


@pytest.fixture
def gi_with_negative():
    """One negative year → excluded from BIA average."""
    return pd.Series({"Year-3": 120, "Year-2": -30, "Year-1": 90})


@pytest.fixture
def gi_all_negative():
    """Edge case: all years negative → capital should be 0."""
    return pd.Series({"Year-3": -50, "Year-2": -20, "Year-1": -10})


@pytest.fixture
def realistic_gi():
    """Realistic bank gross income values (€M)."""
    return pd.Series({"Year-3": 3_850, "Year-2": 4_100, "Year-1": 3_950})


# ── Core formula tests ────────────────────────────────────────────────────────

class TestBIAFormula:
    """Verify the BIA formula: K = α × avg_positive_GI."""

    def test_simple_capital(self, simple_gi):
        """100 × 3 years → avg = 100 → capital = 15% × 100 = 15."""
        model = BasicIndicatorApproach(simple_gi)
        assert model.capital_requirement() == pytest.approx(15.0, rel=1e-6)

    def test_negative_year_excluded(self, gi_with_negative):
        """Negative year excluded: avg = (120 + 90) / 2 = 105 → capital = 15.75."""
        model = BasicIndicatorApproach(gi_with_negative)
        assert model.average_gi() == pytest.approx(105.0, rel=1e-6)
        assert model.capital_requirement() == pytest.approx(105 * BIA_ALPHA, rel=1e-6)

    def test_all_negative_returns_zero(self, gi_all_negative):
        """No positive years → capital = 0."""
        model = BasicIndicatorApproach(gi_all_negative)
        assert model.capital_requirement() == 0.0
        assert model.average_gi() == 0.0

    def test_alpha_applied_correctly(self, simple_gi):
        """Changing alpha should scale capital proportionally."""
        model_15 = BasicIndicatorApproach(simple_gi, alpha=0.15)
        model_20 = BasicIndicatorApproach(simple_gi, alpha=0.20)
        ratio = model_20.capital_requirement() / model_15.capital_requirement()
        assert ratio == pytest.approx(0.20 / 0.15, rel=1e-6)

    def test_default_alpha_is_15_pct(self, simple_gi):
        """Default alpha must be 15% (Basel standard)."""
        model = BasicIndicatorApproach(simple_gi)
        assert model.alpha == pytest.approx(BIA_ALPHA, rel=1e-9)
        assert BIA_ALPHA == 0.15

    def test_realistic_capital_range(self, realistic_gi):
        """Realistic bank: capital should be ~580–620M on €3.9bn avg GI."""
        model = BasicIndicatorApproach(realistic_gi)
        k = model.capital_requirement()
        assert 550 < k < 650, f"Capital {k:.2f}M outside expected range"


# ── Positive year counting ────────────────────────────────────────────────────

class TestPositiveYearCounting:
    def test_counts_only_positive_years(self, gi_with_negative):
        model = BasicIndicatorApproach(gi_with_negative)
        assert len(model.positive_years()) == 2

    def test_zero_gi_excluded(self):
        """A year with exactly GI = 0 should NOT be included (strictly positive)."""
        gi    = pd.Series({"Y1": 100, "Y2": 0, "Y3": 100})
        model = BasicIndicatorApproach(gi)
        assert len(model.positive_years()) == 2

    def test_all_positive(self, simple_gi):
        model = BasicIndicatorApproach(simple_gi)
        assert len(model.positive_years()) == 3


# ── Input flexibility ─────────────────────────────────────────────────────────

class TestInputFormats:
    def test_dict_input(self):
        """BIA should accept a plain dict."""
        model = BasicIndicatorApproach({"Y1": 200, "Y2": 300, "Y3": 250})
        assert model.capital_requirement() == pytest.approx(250 * 0.15, rel=1e-6)

    def test_series_input(self, simple_gi):
        """BIA should accept a pd.Series."""
        model = BasicIndicatorApproach(simple_gi)
        assert isinstance(model.capital_requirement(), float)

    def test_single_year(self):
        """Single year of GI data (e.g. new bank)."""
        model = BasicIndicatorApproach({"Y1": 500})
        assert model.capital_requirement() == pytest.approx(500 * 0.15, rel=1e-6)


# ── Summary / display ─────────────────────────────────────────────────────────

class TestSummary:
    def test_summary_keys(self, simple_gi):
        model = BasicIndicatorApproach(simple_gi)
        s     = model.summary()
        expected_keys = {
            "Approach", "Alpha (α)", "Years provided",
            "Years with positive GI", "Years excluded (negative GI)",
            "Average positive GI (€M)", "Capital Requirement K_BIA (€M)",
        }
        assert expected_keys.issubset(set(s.keys()))

    def test_summary_capital_matches_method(self, realistic_gi):
        model = BasicIndicatorApproach(realistic_gi)
        assert model.summary()["Capital Requirement K_BIA (€M)"] == \
               round(model.capital_requirement(), 2)

    def test_show_runs_without_error(self, simple_gi, capsys):
        model = BasicIndicatorApproach(simple_gi)
        model.show()
        captured = capsys.readouterr()
        assert "BIA" in captured.out
        assert "15" in captured.out


# ── Edge cases ────────────────────────────────────────────────────────────────

class TestEdgeCases:
    def test_very_large_gi(self):
        """G-SIB scale: €100bn GI → capital ~€15bn."""
        gi    = pd.Series({"Y1": 100_000, "Y2": 100_000, "Y3": 100_000})
        model = BasicIndicatorApproach(gi)
        assert model.capital_requirement() == pytest.approx(15_000, rel=1e-6)

    def test_very_small_gi(self):
        """Community bank: €10M GI → €1.5M capital."""
        gi    = pd.Series({"Y1": 10, "Y2": 10, "Y3": 10})
        model = BasicIndicatorApproach(gi)
        assert model.capital_requirement() == pytest.approx(1.5, rel=1e-6)

    def test_capital_non_negative(self, gi_all_negative):
        """Capital can never be negative."""
        model = BasicIndicatorApproach(gi_all_negative)
        assert model.capital_requirement() >= 0.0

    def test_many_years_uses_mean(self):
        """With more than 3 years, all positive years are still averaged."""
        gi    = pd.Series({f"Y{i}": 100 * i for i in range(1, 11)})
        model = BasicIndicatorApproach(gi)
        expected_avg = sum(100 * i for i in range(1, 11)) / 10
        assert model.average_gi() == pytest.approx(expected_avg, rel=1e-6)
