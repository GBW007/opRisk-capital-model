"""
bia.py — Basic Indicator Approach (BIA)
========================================
The simplest Basel operational risk capital method.

FORMULA (Basel II, para. 649):
    K_BIA = α × GI_avg

where:
    K_BIA  = operational risk capital requirement
    α      = 15% (fixed by the Basel Committee)
    GI_avg = average positive annual Gross Income over the most recent 3 years

GROSS INCOME (GI) DEFINITION
-----------------------------
GI = Net Interest Income
   + Net Non-Interest Income

It excludes:
  - Realized profits/losses from the banking book
  - Extraordinary/irregular items
  - Income from insurance activities

ELIGIBILITY / SCOPE
-------------------
- Available to all banks, but typically used only by smaller or less complex
  institutions (regulators often require TSA or AMA/SMA for large banks).
- Negative GI years are excluded from the 3-year average (the count of
  positive years is reduced accordingly).

LIMITATIONS
-----------
- Single alpha factor ignores the bank's actual risk profile.
- Rewards banks with low GI even if they have poor risk controls.
- Does not differentiate by business line or event type.
- Tends to produce lower capital than TSA for universal banks.
"""

import numpy as np
import pandas as pd
from ..data.constants import BIA_ALPHA


class BasicIndicatorApproach:
    """
    Computes the BIA operational risk capital charge.

    Parameters
    ----------
    gross_income : pd.Series or dict
        Annual Gross Income values (EUR millions).  Keys/index are year labels.
        Can contain negative values (those years are excluded from the average).
    alpha : float
        Basel α factor (default 15%).  Change only for jurisdictional overrides.
    """

    def __init__(self, gross_income, alpha: float = BIA_ALPHA):
        if isinstance(gross_income, dict):
            gross_income = pd.Series(gross_income)
        self.gross_income = gross_income
        self.alpha        = alpha

    # ------------------------------------------------------------------
    # Core calculation
    # ------------------------------------------------------------------
    def positive_years(self) -> pd.Series:
        """Return only years with GI > 0 (Basel excludes negative years)."""
        return self.gross_income[self.gross_income > 0]

    def average_gi(self) -> float:
        """
        Average GI over positive years.

        Basel rule: divide by the number of positive-GI years, not always 3.
        Example: if 1 of 3 years has negative GI → divide by 2.
        """
        pos = self.positive_years()
        if len(pos) == 0:
            return 0.0
        return float(pos.mean())

    def capital_requirement(self) -> float:
        """
        BIA capital requirement (EUR millions).

        Returns
        -------
        float — K_BIA in EUR millions.
        """
        return self.alpha * self.average_gi()

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------
    def summary(self) -> dict:
        """Return a diagnostic breakdown of the BIA calculation."""
        pos = self.positive_years()
        return {
            "Approach":                     "Basic Indicator Approach (BIA)",
            "Alpha (α)":                    f"{self.alpha:.0%}",
            "Years provided":               len(self.gross_income),
            "Years with positive GI":       len(pos),
            "Years excluded (negative GI)": len(self.gross_income) - len(pos),
            "Average positive GI (€M)":     round(self.average_gi(), 2),
            "Capital Requirement K_BIA (€M)": round(self.capital_requirement(), 2),
        }

    def show(self):
        """Pretty-print the BIA results."""
        print("\n" + "=" * 55)
        print("  BASIC INDICATOR APPROACH (BIA)")
        print("=" * 55)
        for k, v in self.summary().items():
            print(f"  {k:<42} {v}")
        print("=" * 55 + "\n")
