"""
sma.py — Standardised Measurement Approach (SMA)
==================================================
The Basel IV (BCBS Dec 2017) replacement for BIA, TSA, and AMA.
Mandatory for G-SIBs and large banks from Jan 2023 (phased-in by jurisdiction).

FORMULA (BCBS 2017, para. 102-118):
    K_SMA = BIC × ILM

where:
    K_SMA  = SMA capital requirement
    BIC    = Business Indicator Component (income-based external measure)
    ILM    = Internal Loss Multiplier (loss-history-based scaling factor)

════════════════════════════════════════════════════════════
STEP 1 — Business Indicator (BI)
════════════════════════════════════════════════════════════
The Business Indicator is the sum of three absolute P&L components:

    BI = ILDC + SC + FC

    ILDC (Interest, Leases & Dividends Component):
        = min(|Net Interest Income|, 2.25% × Interest-Earning Assets)
          + |Net Lease Income|
          + |Dividend Income|

    SC (Services Component):
        = max(|Fee Income|, |Fee Expense|)
          + max(|Other Operating Income|, |Other Operating Expense|)

    FC (Financial Component):
        = |Net P&L Trading Book|
          + |Net P&L Banking Book|

Using absolute values prevents under-stating risk from banks that naturally
offset income/expenses.

════════════════════════════════════════════════════════════
STEP 2 — Business Indicator Component (BIC)
════════════════════════════════════════════════════════════
Marginal coefficients are applied to BI in a bucketed (progressive) fashion:

    BI Bucket    Range (€bn)     Marginal Coeff
    ─────────────────────────────────────────
    Bucket 1     ≤ 1             12%
    Bucket 2     1 – 3           15%
    Bucket 3     3 – 10          18%
    Bucket 4     10 – 30         19%
    Bucket 5     > 30            20%

    BIC = Σ_i coeff_i × (min(BI, upper_i) − lower_i)

════════════════════════════════════════════════════════════
STEP 3 — Loss Component (LC)
════════════════════════════════════════════════════════════
Derived from 10-year internal loss history:

    LC = 7 × avg_annual_losses
       + 7 × avg_annual_losses_exceeding_€10M   (large-loss premium)
       + 5 × max_single_year_loss               (extreme event premium)

Multipliers reflect empirical research that large losses are underweighted
by simple averages.

════════════════════════════════════════════════════════════
STEP 4 — Internal Loss Multiplier (ILM)
════════════════════════════════════════════════════════════
    ILM = ln( e − 1 + (LC / BIC)^0.8 )

Properties:
    - ILM = 1.0   when LC = BIC   (loss history exactly matches BI-implied risk)
    - ILM < 1.0   when LC < BIC   (good loss history → capital relief)
    - ILM > 1.0   when LC > BIC   (bad loss history → capital add-on)

    ILM is floored at 1.0 for Bucket 1 banks (≤€1bn BI) per para. 116.

════════════════════════════════════════════════════════════
WHY SMA REPLACED AMA (Advanced Measurement Approach)?
════════════════════════════════════════════════════════════
The AMA allowed banks to use internal models to calculate capital, leading to
massive capital variability across banks and widespread "gaming" of models.
The Basel Committee's 2016 analysis showed AMA capital ranged from 20%–250%
of SA capital for similar risk profiles. SMA eliminates model discretion while
still rewarding good loss history via ILM.
"""

import numpy as np
import pandas as pd
from math import log, exp
from ..data.constants import (
    SMA_BI_BUCKETS,
    SMA_ILM_LARGE_LOSS_THRESHOLD,
    SMA_LC_AVG_LOSS_WEIGHT,
    SMA_LC_LARGE_LOSS_WEIGHT,
    SMA_LC_MAX_LOSS_WEIGHT,
)


class StandardisedMeasurementApproach:
    """
    Computes the SMA capital requirement.

    Parameters
    ----------
    bi_components : dict
        Keys: "ILDC", "SC", "FC" — Business Indicator sub-components (EUR millions).
    loss_history : pd.DataFrame
        Historical loss events with columns: ['year', 'loss_eur'].
        loss_eur should be in EUR (not millions).
    bi_buckets : list of tuples, optional
        Override BI bucket schedule for jurisdiction-specific rules.
    floor_ilm : bool
        If True (default), floors ILM at 1.0 for Bucket 1 banks per Basel para. 116.
    """

    def __init__(
        self,
        bi_components: dict,
        loss_history: pd.DataFrame,
        bi_buckets: list = None,
        floor_ilm: bool = True,
    ):
        self.bi_components = bi_components
        self.loss_history  = loss_history.copy()
        self.bi_buckets    = bi_buckets or SMA_BI_BUCKETS
        self.floor_ilm     = floor_ilm

        # Validate required columns
        required = {"year", "loss_eur"}
        if not required.issubset(self.loss_history.columns):
            raise ValueError(f"loss_history must contain columns: {required}")

    # ══════════════════════════════════════════════════════════════════
    # STEP 1 — Business Indicator
    # ══════════════════════════════════════════════════════════════════
    def business_indicator(self) -> float:
        """
        BI = ILDC + SC + FC (EUR millions).

        In this implementation the three components are passed in pre-computed.
        A more detailed implementation would compute each sub-component from
        granular P&L line items.
        """
        return sum(self.bi_components.values())

    def bi_bucket(self) -> str:
        """Identify which BI bucket this bank falls into."""
        bi_bn = self.business_indicator() / 1_000  # convert €M → €bn
        for label, upper, _ in self.bi_buckets:
            if bi_bn <= upper:
                return label
        return self.bi_buckets[-1][0]

    # ══════════════════════════════════════════════════════════════════
    # STEP 2 — Business Indicator Component (BIC)
    # ══════════════════════════════════════════════════════════════════
    def bic(self) -> float:
        """
        BIC = Σ marginal_coeff_i × incremental BI in each bucket (EUR millions).

        The progressive marginal structure is analogous to a tax bracket system:
        - First €1bn of BI taxed at 12%
        - Next €2bn taxed at 15%  (the €1bn → €3bn slice)
        - And so on...
        """
        bi_m   = self.business_indicator()                  # EUR millions
        bi_bn  = bi_m / 1_000                               # EUR billions
        bic    = 0.0
        prev   = 0.0

        for _, upper_bn, coeff in self.bi_buckets:
            slice_upper = min(bi_bn, upper_bn)
            if slice_upper <= prev:
                break
            bic += coeff * (slice_upper - prev) * 1_000     # back to €M
            prev = upper_bn
            if bi_bn <= upper_bn:
                break

        return bic

    # ══════════════════════════════════════════════════════════════════
    # STEP 3 — Loss Component (LC)
    # ══════════════════════════════════════════════════════════════════
    def _annual_loss_summary(self) -> pd.DataFrame:
        """Aggregate loss history to annual totals and large-loss totals."""
        df = self.loss_history.copy()

        annual = df.groupby("year")["loss_eur"].sum().rename("total_loss")
        large  = (
            df[df["loss_eur"] > SMA_ILM_LARGE_LOSS_THRESHOLD]
            .groupby("year")["loss_eur"].sum()
            .rename("large_loss")
        )
        summary = pd.concat([annual, large], axis=1).fillna(0)
        return summary

    def loss_component(self) -> float:
        """
        LC = 7 × avg_annual_loss
           + 7 × avg_annual_large_loss   (events > €10M)
           + 5 × max_annual_loss

        Returns EUR millions.
        """
        summary = self._annual_loss_summary()

        avg_total = summary["total_loss"].mean()
        avg_large = summary["large_loss"].mean()
        max_loss  = summary["total_loss"].max()

        lc_eur = (
            SMA_LC_AVG_LOSS_WEIGHT   * avg_total
            + SMA_LC_LARGE_LOSS_WEIGHT * avg_large
            + SMA_LC_MAX_LOSS_WEIGHT   * max_loss
        )
        return lc_eur / 1e6   # convert EUR → EUR millions

    # ══════════════════════════════════════════════════════════════════
    # STEP 4 — Internal Loss Multiplier (ILM)
    # ══════════════════════════════════════════════════════════════════
    def ilm(self) -> float:
        """
        ILM = ln( e − 1 + (LC / BIC)^0.8 )

        The function is concave in LC/BIC, providing diminishing returns for
        progressively worse loss histories — a form of regulatory risk-weighting.
        """
        lc  = self.loss_component()
        bic = self.bic()

        if bic == 0:
            return 1.0

        ratio = (lc / bic) ** 0.8
        ilm_value = log(exp(1) - 1 + ratio)

        # Floor at 1.0 for Bucket 1 banks per Basel para. 116
        if self.floor_ilm and self.bi_bucket() == "Bucket 1":
            ilm_value = max(ilm_value, 1.0)

        return round(ilm_value, 6)

    # ══════════════════════════════════════════════════════════════════
    # STEP 5 — Capital Requirement
    # ══════════════════════════════════════════════════════════════════
    def capital_requirement(self) -> float:
        """
        K_SMA = BIC × ILM (EUR millions).

        Returns
        -------
        float — K_SMA in EUR millions.
        """
        return round(self.bic() * self.ilm(), 2)

    # ══════════════════════════════════════════════════════════════════
    # ILM sensitivity (scenario analysis)
    # ══════════════════════════════════════════════════════════════════
    def ilm_sensitivity(self, lc_shocks: list = None) -> pd.DataFrame:
        """
        Show how K_SMA changes for different LC/BIC ratios.

        Useful for stress-testing: "what if our loss history were 2× worse?"

        Parameters
        ----------
        lc_shocks : list of float
            Multipliers applied to the base LC (e.g. [0.5, 1.0, 2.0, 5.0]).

        Returns
        -------
        pd.DataFrame with ILM and K_SMA for each LC shock scenario.
        """
        if lc_shocks is None:
            lc_shocks = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]

        base_lc  = self.loss_component()
        bic      = self.bic()
        rows     = []

        for mult in lc_shocks:
            lc_shocked = base_lc * mult
            ratio      = (lc_shocked / bic) ** 0.8 if bic > 0 else 1.0
            ilm_shocked = log(exp(1) - 1 + ratio)
            k_shocked   = bic * ilm_shocked
            rows.append({
                "LC Multiplier":    mult,
                "Loss Component (€M)": round(lc_shocked, 2),
                "LC / BIC Ratio":   round(lc_shocked / bic, 4) if bic > 0 else None,
                "ILM":              round(ilm_shocked, 4),
                "K_SMA (€M)":      round(k_shocked, 2),
            })

        return pd.DataFrame(rows)

    # ══════════════════════════════════════════════════════════════════
    # Diagnostics
    # ══════════════════════════════════════════════════════════════════
    def summary(self) -> dict:
        """Full diagnostic breakdown of the SMA calculation."""
        annual = self._annual_loss_summary()
        return {
            "Approach":                          "Standardised Measurement Approach (SMA)",
            "BI Components (€M)":               {k: round(v, 2) for k, v in self.bi_components.items()},
            "Business Indicator (BI) (€M)":     round(self.business_indicator(), 2),
            "BI Bucket":                         self.bi_bucket(),
            "BIC (€M)":                          round(self.bic(), 2),
            "Loss History Years":                len(annual),
            "Avg Annual Loss (€M)":              round(annual["total_loss"].mean() / 1e6, 2),
            "Avg Annual Large Loss >€10M (€M)":  round(annual["large_loss"].mean() / 1e6, 2),
            "Max Single Year Loss (€M)":         round(annual["total_loss"].max() / 1e6, 2),
            "Loss Component LC (€M)":            round(self.loss_component(), 2),
            "LC / BIC Ratio":                    round(self.loss_component() / self.bic(), 4)
                                                 if self.bic() > 0 else "N/A",
            "Internal Loss Multiplier (ILM)":    self.ilm(),
            "Capital Requirement K_SMA (€M)":    self.capital_requirement(),
        }

    def show(self):
        """Pretty-print the full SMA waterfall."""
        print("\n" + "=" * 62)
        print("  STANDARDISED MEASUREMENT APPROACH (SMA) — Basel IV")
        print("=" * 62)
        s = self.summary()
        skip = {"BI Components (€M)"}
        print(f"  {'Approach':<44} {s['Approach']}")
        print(f"\n  ── Business Indicator ──────────────────────────────────")
        for comp, val in s["BI Components (€M)"].items():
            print(f"    {comp:<42} {val:>10,.2f}")
        print(f"    {'Business Indicator (BI) (€M)':<42} {s['Business Indicator (BI) (€M)']:>10,.2f}")
        print(f"    {'BI Bucket':<42} {s['BI Bucket']}")
        print(f"    {'BIC (€M)':<42} {s['BIC (€M)']:>10,.2f}")

        print(f"\n  ── Loss Component ──────────────────────────────────────")
        for key in [
            "Loss History Years",
            "Avg Annual Loss (€M)",
            "Avg Annual Large Loss >€10M (€M)",
            "Max Single Year Loss (€M)",
            "Loss Component LC (€M)",
            "LC / BIC Ratio",
        ]:
            print(f"    {key:<42} {str(s[key]):>10}")

        print(f"\n  ── Capital Calculation ─────────────────────────────────")
        print(f"    {'Internal Loss Multiplier (ILM)':<42} {s['Internal Loss Multiplier (ILM)']:>10.4f}")
        print(f"    {'Capital Requirement K_SMA (€M)':<42} {s['Capital Requirement K_SMA (€M)']:>10,.2f}")
        print("=" * 62 + "\n")
