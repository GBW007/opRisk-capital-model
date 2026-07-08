"""
sample_data.py
==============
Generates realistic synthetic financial data for demonstration purposes.

In a real bank this module would be replaced by data loaders that connect to
the internal loss database (e.g. ORX feed, SAS OpRisk, or an internal DWH).

All monetary values are in EUR millions unless stated otherwise.
"""

import numpy as np
import pandas as pd
from .constants import BUSINESS_LINES, EVENT_TYPES

RNG = np.random.default_rng(seed=2024)


# ---------------------------------------------------------------------------
# Gross Income by Business Line (3 years of history for BIA / TSA)
# ---------------------------------------------------------------------------
def get_gross_income() -> pd.DataFrame:
    """
    Returns a DataFrame of annual Gross Income (EUR millions) for each of the
    8 Basel business lines over 3 fiscal years.

    Gross Income = Net Interest Income + Net Non-Interest Income
    (negative GI years are excluded from BIA/TSA averages per Basel rules)
    """
    base_gi = {
        "Corporate Finance":     [320, 290, 340],
        "Trading & Sales":       [510, -40, 580],   # one loss year → excluded in BIA
        "Retail Banking":        [1_200, 1_150, 1_280],
        "Commercial Banking":    [760, 800, 820],
        "Payment & Settlement":  [430, 410, 450],
        "Agency Services":       [180, 190, 175],
        "Asset Management":      [260, 245, 270],
        "Retail Brokerage":      [95, 88, 102],
    }
    df = pd.DataFrame(base_gi, index=["Year-3", "Year-2", "Year-1"]).T
    df.index.name = "Business Line"
    return df


# ---------------------------------------------------------------------------
# Poisson-LogNormal frequency/severity parameters by BL × ET cell
# ---------------------------------------------------------------------------
def get_fl_parameters() -> pd.DataFrame:
    """
    Returns calibrated Poisson-LogNormal (frequency-severity) parameters for
    each (Business Line, Event Type) cell.

    Columns:
        lambda  – Poisson frequency parameter (avg events per year)
        mu      – LogNormal log-mean of individual loss (in EUR)
        sigma   – LogNormal log-std of individual loss

    These are illustrative values consistent with industry benchmarks.
    For real calibration see ORX / QIS data.
    """
    rows = []
    for bl in BUSINESS_LINES:
        for et in EVENT_TYPES:
            # --- Frequency calibration (events/year) ---
            # Execution errors dominate; fraud less frequent but fat-tailed
            base_lambda = {
                "Internal Fraud":                            0.5,
                "External Fraud":                            2.0,
                "Employment Practices & Workplace Safety":   0.3,
                "Clients, Products & Business Practices":    1.2,
                "Damage to Physical Assets":                 0.1,
                "Business Disruption & System Failures":     0.8,
                "Execution, Delivery & Process Management":  4.0,
            }[et]

            # Business line scaling of frequency
            bl_scale = {
                "Corporate Finance":     0.6,
                "Trading & Sales":       1.4,
                "Retail Banking":        1.8,   # high volume → more execution errors
                "Commercial Banking":    1.0,
                "Payment & Settlement":  2.2,   # very high transaction volume
                "Agency Services":       0.5,
                "Asset Management":      0.7,
                "Retail Brokerage":      0.9,
            }[bl]

            lam = round(base_lambda * bl_scale, 3)

            # --- Severity calibration (log-mean, log-std in log-EUR) ---
            # mu drives expected loss; sigma drives tail fatness
            base_mu = {
                "Internal Fraud":                            13.5,   # ~$730k median
                "External Fraud":                            11.5,   # ~$100k median
                "Employment Practices & Workplace Safety":   12.0,
                "Clients, Products & Business Practices":    14.5,   # fat regulatory fines
                "Damage to Physical Assets":                 12.5,
                "Business Disruption & System Failures":     13.0,
                "Execution, Delivery & Process Management":  11.0,
            }[et]

            base_sigma = {
                "Internal Fraud":                            2.2,
                "External Fraud":                            1.8,
                "Employment Practices & Workplace Safety":   1.5,
                "Clients, Products & Business Practices":    2.5,   # very fat tail
                "Damage to Physical Assets":                 1.6,
                "Business Disruption & System Failures":     2.0,
                "Execution, Delivery & Process Management":  1.4,
            }[et]

            rows.append({
                "Business Line": bl,
                "Event Type":    et,
                "lambda":        lam,
                "mu":            base_mu,
                "sigma":         base_sigma,
            })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Historical loss event database (10-year look-back for SMA ILM)
# ---------------------------------------------------------------------------
def get_historical_losses(n_years: int = 10) -> pd.DataFrame:
    """
    Generates a synthetic loss event database.

    Returns a DataFrame where each row is one loss event with columns:
        year, business_line, event_type, loss_amount_eur

    In practice this comes from the internal loss database, validated against
    ORX industry consortium data for completeness.
    """
    records = []
    for year in range(2014, 2014 + n_years):
        for bl in BUSINESS_LINES:
            for et in EVENT_TYPES:
                params = get_fl_parameters()
                row = params[(params["Business Line"] == bl) &
                             (params["Event Type"] == et)].iloc[0]

                n_events = RNG.poisson(row["lambda"])
                if n_events > 0:
                    losses = RNG.lognormal(mean=row["mu"],
                                           sigma=row["sigma"],
                                           size=n_events)
                    for loss in losses:
                        records.append({
                            "year":           year,
                            "business_line":  bl,
                            "event_type":     et,
                            "loss_eur":       round(loss, 2),
                        })

    df = pd.DataFrame(records)
    df = df.sort_values(["year", "business_line", "event_type"]).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Business Indicator components for SMA
# ---------------------------------------------------------------------------
def get_bi_components() -> dict:
    """
    Returns the three Business Indicator sub-components (EUR millions):
        ILDC  – Interest, Leases & Dividends Component
        SC    – Services Component
        FC    – Financial Component

    BI = ILDC + SC + FC
    """
    return {
        "ILDC": 1_850,    # Interest, lease, dividend income/expenses (absolute)
        "SC":   1_200,    # Fee income + other operating income (absolute)
        "FC":     950,    # Net P&L from trading book + banking book (absolute)
    }
