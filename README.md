# Operational Risk Capital Model — Basel BIA / TSA / SMA

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://python.org)
[![Basel](https://img.shields.io/badge/Basel-IV%20%7C%20SMA-darkblue.svg)](https://www.bis.org/bcbs/publ/d424.htm)
[![Tests](https://img.shields.io/badge/Tests-71%20passed-brightgreen.svg)](#testing)
[![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

A fully documented Python implementation of Basel II/III/IV operational risk
capital models, complete with Monte Carlo simulation, stress scenario analysis,
and an automated Excel reporting tool.

---

## What This Project Covers

| Component | Description |
|---|---|
| **BIA** | Basic Indicator Approach — single α factor on 3-year avg GI |
| **TSA** | The Standardised Approach — β-weighted across 8 business lines |
| **SMA** | Standardised Measurement Approach (Basel IV) — BIC × ILM |
| **Monte Carlo** | Poisson-LogNormal compound distribution, 99.9th-pct VaR |
| **Scenarios** | Fraud / Cyber / Legal tail-event stress tests |
| **Excel Report** | Auto-generated workbook with heatmap + scenario comparison |

---

## Concepts You Will Learn

### Basel Operational Risk Framework

**Operational Risk** is defined by the Basel Committee as:
> "The risk of loss resulting from inadequate or failed internal processes,
> people and systems, or from external events."

It is distinct from credit risk and market risk and requires its own capital
buffer under Pillar 1 of the Basel Accord.

#### Regulatory Evolution

```
Basel II (2006)  →  Three approaches: BIA, TSA, AMA
Basel III (2010) →  Tightened AMA rules, added loss data requirements
Basel IV (2017)  →  AMA abolished, SMA mandatory for all banks (Jan 2023)
```

The AMA (Advanced Measurement Approach) was abolished because internal models
produced wildly inconsistent capital numbers across banks, making comparisons
impossible. The Basel Committee found a 10× spread in AMA-calculated capital
for equivalent portfolios. SMA eliminates this by standardising the formula
while still rewarding banks with good loss histories.

---

### BIA — Basic Indicator Approach

The simplest method. A fixed 15% charge on average annual Gross Income.

```
K_BIA = α × avg(GI_t)   where α = 15%
```

**What GI includes:** net interest income + net non-interest income.  
**Key rule:** years with negative GI are excluded (denominator shrinks).

```python
from src.models.bia import BasicIndicatorApproach
import pandas as pd

gi = pd.Series({"Year-3": 1_200, "Year-2": -150, "Year-1": 1_350})
model = BasicIndicatorApproach(gi)
model.show()
# Average positive GI = (1200 + 1350) / 2 = 1275
# K_BIA = 15% × 1275 = €191.25M
```

**Limitation:** ignores business mix. A bank 100% in retail banking and one
100% in trading get the same α, despite very different risk profiles.

---

### TSA — The Standardised Approach

Decomposes GI across 8 Basel business lines and applies differentiated β factors:

| Business Line | β | Rationale |
|---|---|---|
| Corporate Finance | 18% | Advisory risk, deal-level concentration |
| Trading & Sales | 18% | Fat-tail market/operational losses |
| Retail Banking | 12% | High volume, lower unit risk |
| Commercial Banking | 15% | Lending operations risk |
| Payment & Settlement | 18% | Systemic importance, high frequency |
| Agency Services | 15% | Fiduciary, custody risk |
| Asset Management | 12% | Fee-based, lower tail risk |
| Retail Brokerage | 12% | High volume, lower unit risk |

```
K_TSA = avg_3yr( max( Σ_BL [β_BL × GI_BL], 0 ) )
```

Key nuance: within a year, negative BL contributions *can* net against positive
ones, but the annual total is floored at zero.

```python
from src.models.tsa import StandardisedApproach
from src.data.sample_data import get_gross_income

model = StandardisedApproach(get_gross_income())
model.show()
model.beta_sensitivity(shock_pct=0.02)   # what if each β rises by +2pp?
```

---

### SMA — Standardised Measurement Approach (Basel IV)

The mandatory Basel IV method, introduced in BCBS December 2017 and
phased in from January 2023. Capital = BIC × ILM.

#### Step 1 — Business Indicator (BI)
```
BI = ILDC + SC + FC
```
- **ILDC** — Interest, Leases & Dividends Component (absolute values)
- **SC**   — Services Component (fee income, other operating income)
- **FC**   — Financial Component (trading & banking book P&L)

Using absolute values means banks cannot reduce BI by having offsetting P&L.

#### Step 2 — Business Indicator Component (BIC)
BI is taxed like progressive income brackets:

```
BI ≤ €1bn     →  12% × BI
€1–3bn        →  12% × 1bn + 15% × (BI − 1bn)
€3–10bn       →  above + 18% × (BI − 3bn)
€10–30bn      →  above + 19% × (BI − 10bn)
> €30bn       →  above + 20% × (BI − 30bn)
```

#### Step 3 — Loss Component (LC)
Derived from 10-year internal loss history:
```
LC = 7 × avg_annual_losses
   + 7 × avg_annual_losses_above_€10M   ← large-loss premium
   + 5 × max_single_year_loss           ← extreme-event premium
```
The asymmetric weights (7×, 7×, 5×) reflect empirical research that simple
averaging underweights tail events.

#### Step 4 — Internal Loss Multiplier (ILM)
```
ILM = ln( e − 1 + (LC/BIC)^0.8 )
```

| LC / BIC | ILM | Interpretation |
|---|---|---|
| 0.0 | 0.0 | No historical losses (unrealistic; floored) |
| 1.0 | **1.0** | Loss history matches BI-implied risk |
| 2.0 | 1.53 | 53% capital add-on for bad history |
| 0.5 | 0.70 | 30% capital relief for good history |

```python
from src.models.sma import StandardisedMeasurementApproach
from src.data.sample_data import get_bi_components, get_historical_losses

model = StandardisedMeasurementApproach(get_bi_components(), get_historical_losses())
model.show()
model.ilm_sensitivity()    # how does K_SMA move as loss history worsens?
```

---

### Compound Poisson-LogNormal Distribution

The industry-standard model for operational risk frequency-severity analysis:

```
S = X₁ + X₂ + ... + X_N

N ~ Poisson(λ)          → frequency (loss events per year)
Xᵢ ~ LogNormal(μ, σ)   → individual loss severity (EUR)
```

**Why Poisson?** Loss events arrive independently and randomly — this is the
defining property of a Poisson process. Common in insurance and OpRisk.

**Why LogNormal?** Empirically, operational losses are highly skewed with
a heavy right tail. The log-normal's multiplicative structure means a few
catastrophic events dominate the tail — consistent with real bank loss data
(e.g., LIBOR scandal: $9bn+; NotPetya: $10bn+ economic damage).

**Monte Carlo approach:** since there is no closed-form CDF for the aggregate
loss S when σ is large, we simulate N independently for each of 100,000+
annual scenarios and compute the empirical 99.9th percentile.

```python
from src.models.compound_dist import PoissonLognormalModel

model = PoissonLognormalModel(
    lambda_freq = 2.5,     # 2.5 loss events per year on average
    mu_sev      = 13.0,    # log-mean severity: median loss ≈ exp(13) ≈ €442k
    sigma_sev   = 2.0,     # fat tail (σ > 1.5 signals heavy tail in practice)
    n_simulations = 200_000,
)

print(f"Expected Loss:      €{model.expected_loss()/1e6:.2f}M")
print(f"VaR 99.9%:          €{model.var(0.999)/1e6:.2f}M")
print(f"Unexpected Loss:    €{model.unexpected_loss()/1e6:.2f}M")
print(f"Expected Shortfall: €{model.tail_expected_shortfall()/1e6:.2f}M")
```

**Key insight — diversification:**
When you sum many independent cells (56 = 8 BLs × 7 ETs), the portfolio VaR is
always **less** than the sum of standalone VaRs. This diversification benefit
quantifies how much capital you save by recognising that not all worst-case
scenarios happen simultaneously.

---

### Scenario Analysis

Three ICAAP-style tail-event scenarios applied as shocks to the Poisson-LogNormal
parameters in the affected cells:

| Scenario | Affected Cells | λ shock | μ shock | σ shock |
|---|---|---|---|---|
| **Fraud** | Trading & Sales, Asset Mgmt, Comm. Banking (ET1) | ×3 | +1.5 | +0.3 |
| **Cyber** | Payment & Settlement, Retail Banking (ET6 + ET2) | ×5 | +2.0 | +0.5 |
| **Legal** | All BLs (ET4 — Clients, Products) | ×1 | +3.0 | +0.8 |

The shocks increase μ (larger individual losses) and σ (fatter tail).
The Legal scenario's μ+3.0 shock reflects that regulatory fines have a
fundamentally different severity distribution from routine losses.

```python
from src.analysis.scenario_analysis import ScenarioAnalysis

sa = ScenarioAnalysis(n_simulations=100_000)
sa.run_all_scenarios()
sa.print_report()
sa.plot_scenario_bar()
sa.cell_delta_heatmap("Cyber")
```

---

## Project Structure

```
operational-risk-capital-model/
│
├── main.py                          ← Entry point (run this first)
├── requirements.txt
├── .gitignore
│
├── src/
│   ├── data/
│   │   ├── constants.py             ← Basel constants: BLs, ETs, β factors, SMA buckets
│   │   └── sample_data.py           ← Synthetic GI, loss events, BI components
│   │
│   ├── models/
│   │   ├── bia.py                   ← Basic Indicator Approach
│   │   ├── tsa.py                   ← The Standardised Approach
│   │   ├── sma.py                   ← Standardised Measurement Approach (Basel IV)
│   │   └── compound_dist.py         ← Poisson-LogNormal MC engine
│   │
│   ├── analysis/
│   │   ├── capital_calculator.py    ← Orchestrates all models + visualisations
│   │   └── scenario_analysis.py     ← Fraud / Cyber / Legal stress tests
│   │
│   └── excel/
│       └── excel_report.py          ← Auto-generates 4-sheet Excel workbook
│
├── tests/
│   ├── test_bia.py                  ← 19 unit tests
│   ├── test_tsa.py                  ← 19 unit tests
│   └── test_sma.py                  ← 33 unit tests  (71 total, all passing)
│
└── outputs/                         ← Generated charts + Excel (git-ignored)
```

---

## Quickstart

### 1. Clone and install
```bash
git clone https://github.com/GBW007/operational-risk-capital-model.git
cd operational-risk-capital-model
pip install -r requirements.txt
```

### 2. Run the full pipeline
```bash
# Full run — capital models + scenarios + Excel report
python main.py

# Quick run (fewer MC simulations, faster)
python main.py --quick

# Save PNG charts to outputs/
python main.py --quick --save-charts

# Capital comparison only (skip Excel generation)
python main.py --no-excel

# Custom simulation count
python main.py --sims 500000
```

### 3. Run tests
```bash
pytest tests/ -v
# 71 passed in ~6s
```

### 4. Interactive — individual models
```python
from src.models.bia  import BasicIndicatorApproach
from src.models.tsa  import StandardisedApproach
from src.models.sma  import StandardisedMeasurementApproach
from src.data.sample_data import get_gross_income, get_historical_losses, get_bi_components

# BIA
BasicIndicatorApproach(get_gross_income().sum()).show()

# TSA
StandardisedApproach(get_gross_income()).show()

# SMA
StandardisedMeasurementApproach(get_bi_components(), get_historical_losses()).show()
```

### 5. Generate the Excel report only
```python
from src.excel.excel_report import generate_report
generate_report("outputs/MyReport.xlsx", n_simulations=100_000)
```

---

## Excel Report (outputs/OpRisk_Capital_Report.xlsx)

The report is generated by `src/excel/excel_report.py` using `openpyxl`.
It replaces a typical manual workflow where analysts copy-paste capital figures
each quarter and manually colour a heatmap in Excel.

| Sheet | Contents |
|---|---|
| **1. Capital Summary** | BIA / TSA / SMA / MC VaR side-by-side; highest figure highlighted |
| **2. Business Lines** | TSA attribution — GI × β per BL for each year; totals row |
| **3. Scenario Analysis** | Fraud/Cyber/Legal comparison table; shock parameter reference |
| **4. Loss Heatmap** | 8×7 colour-coded 99.9% VaR matrix; green→red conditional formatting |

---

## Learning Path

If you are new to this domain, work through the code in this order:

1. **`src/data/constants.py`** — Understand the Basel taxonomy: 8 BLs, 7 ETs, β factors.
2. **`src/models/bia.py`** — Simplest model; understand Gross Income rules.
3. **`src/models/tsa.py`** — Business line mapping and β-weighting logic.
4. **`src/models/compound_dist.py`** — Core quant: Poisson-LogNormal Monte Carlo.
5. **`src/models/sma.py`** — Read the step-by-step docstring; trace the BIC waterfall.
6. **`src/analysis/scenario_analysis.py`** — SCENARIOS dict; understand parameter shocks.
7. **`src/excel/excel_report.py`** — `openpyxl` patterns for conditional formatting.
8. **`tests/`** — Every test is a concise specification of correct model behaviour.

### Key Formulas Cheatsheet

```
BIA:   K = 0.15 × avg(GI+)

TSA:   K = avg_3yr( max( Σ_BL β_BL × GI_BL, 0 ) )

SMA:   BI  = ILDC + SC + FC
       BIC = Σ_buckets coeff_i × (min(BI, upper_i) − lower_i)
       LC  = 7×avg_loss + 7×avg_large_loss + 5×max_loss
       ILM = ln(e − 1 + (LC/BIC)^0.8)
       K   = BIC × ILM

MC:    S = Σ^N Xᵢ,  N~Poisson(λ),  X~LogNormal(μ,σ)
       Capital = VaR₉₉.₉%(S) = 99.9th percentile of simulated S
```

---

## Design Choices & Extensions

### Independence assumption
The Monte Carlo aggregates 56 cell models assuming independence. In reality,
systemic events (e.g., a global pandemic causing simultaneous external fraud
spikes across all business lines) create positive correlation.

**Extension:** Layer a Gaussian copula on the aggregate simulation:
```python
from scipy.stats import norm, multivariate_normal
# Sample correlated uniforms → invert through per-cell marginal CDFs
```

### Parameter calibration
The `mu` and `sigma` parameters in `sample_data.py` are illustrative.
For production calibration:
- Internal loss data (OpRisk database, filtered for data collection threshold)
- ORX consortium data for Bayesian prior
- Maximum Likelihood Estimation: `scipy.stats.lognorm.fit(losses)`

### Additional extensions to implement
- **Bayesian parameter estimation** with `PyMC` or `numpyro`
- **Extreme Value Theory (EVT)** — GPD for the upper tail beyond the dataset
- **Copula-based aggregation** — `scipy.stats.gaussian_kde` + rank correlation
- **Real data loader** — replace `sample_data.py` with a SQL/CSV connector
- **ICAAP report template** — extend `excel_report.py` with a cover sheet + charts

---

## References

| Source | Link |
|---|---|
| BCBS Dec 2017 — Basel III Finalisation (SMA) | https://www.bis.org/bcbs/publ/d424.htm |
| Basel II (2006) — Original BIA/TSA/AMA text | https://www.bis.org/publ/bcbs128.htm |
| ORX OpRisk consortium | https://orx.org |
| BCBS 2016 — AMA review / SMA rationale | https://www.bis.org/bcbs/publ/d355.htm |

---

## License

MIT — free to use for educational and professional purposes.
Replace the synthetic data in `src/data/sample_data.py` with your institution's
real data before any regulatory submission.
