"""
constants.py
============
Basel III / Basel IV regulatory constants for Operational Risk Capital Models.

Sources:
  - Basel III: "International Convergence of Capital Measurement and Capital
    Standards" (June 2006), Annex 6 and 9
  - Basel IV (SMA): BCBS "Basel III: Finalising post-crisis reforms" (Dec 2017)
    Chapter 3 - Operational Risk
"""

# ---------------------------------------------------------------------------
# 8 Basel Business Lines (BL)
# ---------------------------------------------------------------------------
# Used by TSA to disaggregate Gross Income and apply differentiated β-factors
BUSINESS_LINES = [
    "Corporate Finance",          # BL1
    "Trading & Sales",            # BL2
    "Retail Banking",             # BL3
    "Commercial Banking",         # BL4
    "Payment & Settlement",       # BL5
    "Agency Services",            # BL6
    "Asset Management",           # BL7
    "Retail Brokerage",           # BL8
]

# TSA β-factors (beta): % of Gross Income that becomes capital charge per BL
# Source: Basel II Annex 6, Table 2
TSA_BETA_FACTORS = {
    "Corporate Finance":     0.18,   # 18%
    "Trading & Sales":       0.18,   # 18%
    "Retail Banking":        0.12,   # 12%
    "Commercial Banking":    0.15,   # 15%
    "Payment & Settlement":  0.18,   # 18%
    "Agency Services":       0.15,   # 15%
    "Asset Management":      0.12,   # 12%
    "Retail Brokerage":      0.12,   # 12%
}

# ---------------------------------------------------------------------------
# 7 Basel Event Types (ET)
# ---------------------------------------------------------------------------
# Used to classify individual loss events in the SMA Internal Loss Multiplier
EVENT_TYPES = [
    "Internal Fraud",                                # ET1
    "External Fraud",                                # ET2
    "Employment Practices & Workplace Safety",       # ET3
    "Clients, Products & Business Practices",        # ET4
    "Damage to Physical Assets",                     # ET5
    "Business Disruption & System Failures",         # ET6
    "Execution, Delivery & Process Management",      # ET7
]

# ---------------------------------------------------------------------------
# BIA (Basic Indicator Approach) constants
# ---------------------------------------------------------------------------
# Capital = α × avg(max(GI_t, 0)) over 3 years
# α = 15% fixed, regardless of business mix
BIA_ALPHA = 0.15   # 15%

# ---------------------------------------------------------------------------
# SMA Business Indicator (BI) marginal coefficient table
# ---------------------------------------------------------------------------
# BI is split into three sub-components: ILDC, SC, FC (see sma.py)
# Marginal coefficient applied to each BI bucket to get the BIC
# Source: BCBS Dec 2017, Table 2
SMA_BI_BUCKETS = [
    # (bucket_label,  BI_upper_bound_EUR_bn,  marginal_coefficient)
    ("Bucket 1",  1.0,   0.12),   # BI ≤ €1bn   → 12%
    ("Bucket 2",  3.0,   0.15),   # €1bn < BI ≤ €3bn → 15% on incremental
    ("Bucket 3",  10.0,  0.18),   # €3bn < BI ≤ €10bn → 18%
    ("Bucket 4",  30.0,  0.19),   # €10bn < BI ≤ €30bn → 19%
    ("Bucket 5",  float("inf"), 0.20),  # BI > €30bn → 20%
]

# SMA Internal Loss Multiplier (ILM) thresholds
SMA_ILM_LARGE_LOSS_THRESHOLD = 10_000_000   # €10 million — "large loss" flag

# Loss Component weights for ILM calculation
SMA_LC_AVG_LOSS_WEIGHT    = 7   # 7× average annual losses (10-year history)
SMA_LC_LARGE_LOSS_WEIGHT  = 7   # 7× avg losses above €10M threshold
SMA_LC_MAX_LOSS_WEIGHT    = 5   # 5× single largest annual loss

# ---------------------------------------------------------------------------
# Scenario severity labels (for heatmap / reporting)
# ---------------------------------------------------------------------------
SEVERITY_LABELS = {
    1: "Low",
    2: "Medium-Low",
    3: "Medium",
    4: "Medium-High",
    5: "High",
}

# Heatmap color scale (matplotlib hex colors, low → high severity)
HEATMAP_COLORS = ["#d4f1d4", "#ffffb3", "#fdbf6f", "#f46d43", "#a50026"]
