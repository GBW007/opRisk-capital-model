"""
tsa.py — The Standardized Approach (TSA)
=========================================
A refinement over BIA that disaggregates Gross Income across Basel's
8 business lines and applies differentiated beta (β) factors to each.

FORMULA (Basel II, para. 654):
    K_TSA = { Σ_years [ Σ_BL max(GI_BL × β_BL, 0) ] } / 3

where:
    K_TSA  = TSA capital requirement
    GI_BL  = annual Gross Income for each of the 8 business lines
    β_BL   = Basel-prescribed beta factor for that business line
    The outer average is taken over 3 years

KEY DIFFERENCES FROM BIA
--------------------------
1. Requires mapping ALL income to one of 8 Basel business lines.
2. Uses line-specific β factors (12%–18%) rather than a flat 15%.
3. Year-level netting: negative β×GI contributions from some BLs can offset
   positive ones within the same year — but the total per year is floored at 0.
4. The 3-year average is computed on the annual totals (not individual BLs).

BETA FACTORS
------------
Business Line              β      Rationale
Corporate Finance         18%    High-risk, advisory revenues
Trading & Sales           18%    Market-making, prop trading exposure
Retail Banking            12%    High volume, lower unit risk
Commercial Banking        15%    Lending, credit-adjacent ops risk
Payment & Settlement      18%    High frequency, systemic risk
Agency Services           15%    Custody, fiduciary services
Asset Management          12%    Fee-based, moderate tail risk
Retail Brokerage          12%    High volume, lower unit risk

IMPORTANT NOTES
---------------
- The floor of 0 per year prevents multi-year loss years from reducing capital
  below what a pure positive-GI year would produce.
- Negative BL contributions in a given year net against positive BLs, but
  the annual aggregate is floored at 0 before averaging.
- In practice: banks using TSA must have robust BL-level P&L attribution.
"""

import numpy as np
import pandas as pd
from ..data.constants import BUSINESS_LINES, TSA_BETA_FACTORS


class StandardisedApproach:
    """
    Computes the TSA operational risk capital charge.

    Parameters
    ----------
    gi_by_bl : pd.DataFrame
        Gross Income by (Business Line × Year) in EUR millions.
        Shape: (n_business_lines, n_years).
        Rows  = Business Lines (must match BUSINESS_LINES names).
        Cols  = Year labels (e.g. "Year-3", "Year-2", "Year-1").
    beta_factors : dict, optional
        Override default beta factors (e.g. for sensitivity analysis).
    """

    def __init__(self, gi_by_bl: pd.DataFrame, beta_factors: dict = None):
        self.gi_by_bl     = gi_by_bl
        self.beta_factors = beta_factors or TSA_BETA_FACTORS

        # Validate business lines
        missing = set(gi_by_bl.index) - set(self.beta_factors.keys())
        if missing:
            raise ValueError(f"Unknown business lines: {missing}")

    # ------------------------------------------------------------------
    # Core calculation
    # ------------------------------------------------------------------
    def weighted_gi_by_bl(self) -> pd.DataFrame:
        """
        Apply β factors to each business line's Gross Income.

        Returns
        -------
        pd.DataFrame — β × GI, shape (n_BL, n_years).
        """
        betas = pd.Series(self.beta_factors)
        return self.gi_by_bl.mul(betas, axis=0)

    def annual_capital_before_floor(self) -> pd.Series:
        """
        Sum β×GI across all business lines per year (before 0-floor).

        Returns
        -------
        pd.Series — one value per year.
        """
        return self.weighted_gi_by_bl().sum(axis=0)

    def annual_capital_after_floor(self) -> pd.Series:
        """
        Apply the Basel 0-floor per year (max(annual_sum, 0)).

        Returns
        -------
        pd.Series — one value per year, non-negative.
        """
        return self.annual_capital_before_floor().clip(lower=0)

    def capital_requirement(self) -> float:
        """
        TSA capital = average of floored annual capital charges over 3 years.

        Returns
        -------
        float — K_TSA in EUR millions.
        """
        return float(self.annual_capital_after_floor().mean())

    # ------------------------------------------------------------------
    # Attribution
    # ------------------------------------------------------------------
    def capital_by_bl(self) -> pd.Series:
        """
        Average β×GI contribution per business line (EUR millions).

        Useful for attributing the capital charge back to originating desks.
        """
        return self.weighted_gi_by_bl().mean(axis=1).rename("Avg Capital Contribution (€M)")

    def capital_share_by_bl(self) -> pd.Series:
        """
        Each BL's share of total capital (%), based on average contribution.

        Note: proportions are computed on raw contributions (can be negative),
        so shares are illustrative for positive-contribution BLs.
        """
        contribs = self.capital_by_bl()
        total = contribs[contribs > 0].sum()
        return (contribs / total * 100).rename("Capital Share (%)")

    # ------------------------------------------------------------------
    # Sensitivity analysis
    # ------------------------------------------------------------------
    def beta_sensitivity(self, shock_pct: float = 0.02) -> pd.DataFrame:
        """
        One-at-a-time beta sensitivity: what if each β rises by shock_pct?

        Parameters
        ----------
        shock_pct : float
            Additive shock to each β in turn (default +2pp).

        Returns
        -------
        pd.DataFrame with columns [Business Line, Base K_TSA, Shocked K_TSA, Delta].
        """
        base_k = self.capital_requirement()
        rows   = []
        for bl in BUSINESS_LINES:
            shocked_betas = dict(self.beta_factors)
            shocked_betas[bl] += shock_pct
            shocked_model = StandardisedApproach(self.gi_by_bl, shocked_betas)
            shocked_k     = shocked_model.capital_requirement()
            rows.append({
                "Business Line":   bl,
                "Beta (base)":     f"{self.beta_factors[bl]:.0%}",
                "Beta (shocked)":  f"{shocked_betas[bl]:.0%}",
                "Base K_TSA (€M)": round(base_k, 2),
                "Shocked K_TSA (€M)": round(shocked_k, 2),
                "Delta (€M)":      round(shocked_k - base_k, 2),
            })
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------
    def summary(self) -> dict:
        """Return a diagnostic breakdown of the TSA calculation."""
        return {
            "Approach":                       "The Standardised Approach (TSA)",
            "Number of Business Lines":       len(self.gi_by_bl),
            "Years in average":               len(self.gi_by_bl.columns),
            "Annual charges (pre-floor) (€M)": self.annual_capital_before_floor()
                                                   .round(2).to_dict(),
            "Annual charges (post-floor) (€M)": self.annual_capital_after_floor()
                                                    .round(2).to_dict(),
            "Capital Requirement K_TSA (€M)": round(self.capital_requirement(), 2),
        }

    def show(self):
        """Pretty-print TSA results with BL attribution."""
        print("\n" + "=" * 60)
        print("  THE STANDARDISED APPROACH (TSA)")
        print("=" * 60)
        s = self.summary()
        print(f"  {'Approach':<42} {s['Approach']}")
        print(f"  {'Business Lines':<42} {s['Number of Business Lines']}")
        print(f"  {'Years in average':<42} {s['Years in average']}")
        print()
        print("  Annual Capital Charges (€M):")
        for yr, val in s["Annual charges (post-floor) (€M)"].items():
            print(f"    {yr:<38} {val:,.2f}")
        print()
        print("  Business Line Attribution (3yr avg, €M):")
        for bl, val in self.capital_by_bl().items():
            share = self.capital_share_by_bl().get(bl, 0)
            print(f"    {bl:<38} {val:>8,.2f}  ({share:>5.1f}%)")
        print()
        print(f"  {'Capital Requirement K_TSA (€M)':<42} {s['Capital Requirement K_TSA (€M)']:,.2f}")
        print("=" * 60 + "\n")
