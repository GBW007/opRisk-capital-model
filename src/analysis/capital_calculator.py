"""
capital_calculator.py
=====================
Orchestrates the full capital calculation pipeline:

  1. Load synthetic data (swap for real data loaders in production)
  2. Compute BIA, TSA, SMA capital requirements
  3. Run Compound Poisson-LogNormal Monte Carlo → 99.9th-percentile VaR
  4. Compare approaches and produce a structured results dictionary

This is the main entry point used by:
  - scenario_analysis.py (stress scenarios)
  - The Excel report generator
  - The Jupyter notebook
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from ..models.bia           import BasicIndicatorApproach
from ..models.tsa           import StandardisedApproach
from ..models.sma           import StandardisedMeasurementApproach
from ..models.compound_dist import PoissonLognormalModel, AggregateRiskModel
from ..data.sample_data     import (
    get_gross_income,
    get_fl_parameters,
    get_historical_losses,
    get_bi_components,
)
from ..data.constants       import BUSINESS_LINES, EVENT_TYPES


class CapitalCalculator:
    """
    End-to-end operational risk capital calculation engine.

    Parameters
    ----------
    n_simulations : int
        Number of Monte Carlo scenarios per cell (default 200,000).
        Increase to 500k+ for production accuracy; lower for quick runs.
    confidence : float
        VaR confidence level (default 0.999 = 99.9%, Basel standard).
    seed : int
        Master random seed (per-cell seeds are derived from this).
    """

    def __init__(
        self,
        n_simulations: int = 200_000,
        confidence: float = 0.999,
        seed: int = 42,
    ):
        self.n_simulations = n_simulations
        self.confidence    = confidence
        self.seed          = seed

        # Load data
        self._gi          = get_gross_income()
        self._fl_params   = get_fl_parameters()
        self._loss_hist   = get_historical_losses()
        self._bi_comps    = get_bi_components()

        # Results cache
        self._bia_result  = None
        self._tsa_result  = None
        self._sma_result  = None
        self._mc_results  = None
        self._cell_models = None

    # ══════════════════════════════════════════════════════════════════
    # Regulatory approaches
    # ══════════════════════════════════════════════════════════════════
    def run_bia(self) -> BasicIndicatorApproach:
        """Run Basic Indicator Approach on total (bank-wide) Gross Income."""
        total_gi = self._gi.sum(axis=0)           # sum all 8 BLs per year
        model    = BasicIndicatorApproach(total_gi)
        self._bia_result = model
        return model

    def run_tsa(self) -> StandardisedApproach:
        """Run The Standardised Approach with full BL × year GI matrix."""
        model = StandardisedApproach(self._gi)
        self._tsa_result = model
        return model

    def run_sma(self) -> StandardisedMeasurementApproach:
        """Run SMA (Basel IV) using BI components and 10-year loss history."""
        model = StandardisedMeasurementApproach(
            bi_components=self._bi_comps,
            loss_history=self._loss_hist,
        )
        self._sma_result = model
        return model

    # ══════════════════════════════════════════════════════════════════
    # Compound Poisson-LogNormal Monte Carlo
    # ══════════════════════════════════════════════════════════════════
    def run_monte_carlo(self) -> dict:
        """
        Build one PoissonLognormalModel per (Business Line × Event Type) cell
        and simulate the 99.9th-percentile aggregate capital requirement.

        Returns
        -------
        dict with keys:
            cell_vars   – pd.DataFrame (8×7) of per-cell 99.9% VaR (€M)
            cell_el     – pd.DataFrame (8×7) of per-cell Expected Loss (€M)
            portfolio_var – float, diversified portfolio VaR (€M)
            standalone_sum – float, undiversified sum of cell VaRs (€M)
            diversification_benefit – float (€M)
        """
        params     = self._fl_params
        cell_vars  = {}
        cell_el    = {}
        all_models = []

        for bl_idx, bl in enumerate(BUSINESS_LINES):
            cell_vars[bl] = {}
            cell_el[bl]   = {}

            for et_idx, et in enumerate(EVENT_TYPES):
                row = params[(params["Business Line"] == bl) &
                             (params["Event Type"] == et)].iloc[0]

                # Unique seed per cell to ensure independence
                cell_seed = self.seed + bl_idx * 100 + et_idx

                model = PoissonLognormalModel(
                    lambda_freq   = row["lambda"],
                    mu_sev        = row["mu"],
                    sigma_sev     = row["sigma"],
                    n_simulations = self.n_simulations,
                    seed          = cell_seed,
                )

                var_m = model.var(self.confidence) / 1e6   # EUR → €M
                el_m  = model.expected_loss()             / 1e6

                cell_vars[bl][et] = round(var_m, 3)
                cell_el[bl][et]   = round(el_m, 3)
                all_models.append(model)

        self._cell_models = all_models

        # Portfolio aggregation (independence assumption)
        agg_model = AggregateRiskModel(all_models, seed=self.seed)
        port_var  = agg_model.portfolio_var(self.confidence) / 1e6
        sa_sum    = sum(m.var(self.confidence) / 1e6 for m in all_models)

        self._mc_results = {
            "cell_vars":               pd.DataFrame(cell_vars).T,
            "cell_el":                 pd.DataFrame(cell_el).T,
            "portfolio_var":           round(port_var, 2),
            "standalone_sum":          round(sa_sum, 2),
            "diversification_benefit": round(sa_sum - port_var, 2),
        }

        return self._mc_results

    # ══════════════════════════════════════════════════════════════════
    # Capital comparison table
    # ══════════════════════════════════════════════════════════════════
    def capital_comparison(self) -> pd.DataFrame:
        """
        Compare all four capital figures side-by-side (EUR millions).

        Approach            Capital (€M)   Notes
        ─────────────────────────────────────────────────────────────
        BIA                 xxx.x          Simple, no BL split
        TSA                 xxx.x          8 BL β-weighted
        SMA (Basel IV)      xxx.x          BI × ILM, loss-adjusted
        MC 99.9% VaR        xxx.x          Simulation (independence)
        ─────────────────────────────────────────────────────────────
        """
        if self._bia_result is None:
            self.run_bia()
        if self._tsa_result is None:
            self.run_tsa()
        if self._sma_result is None:
            self.run_sma()
        if self._mc_results is None:
            self.run_monte_carlo()

        rows = [
            {
                "Approach":        "Basic Indicator Approach (BIA)",
                "Capital (€M)":    round(self._bia_result.capital_requirement(), 2),
                "Basel Version":   "Basel II",
                "Notes":           "α=15% × avg positive GI",
            },
            {
                "Approach":        "The Standardised Approach (TSA)",
                "Capital (€M)":    round(self._tsa_result.capital_requirement(), 2),
                "Basel Version":   "Basel II / III",
                "Notes":           "β-weighted by 8 business lines",
            },
            {
                "Approach":        "Standardised Measurement Approach (SMA)",
                "Capital (€M)":    round(self._sma_result.capital_requirement(), 2),
                "Basel Version":   "Basel IV",
                "Notes":           "BIC × ILM (loss-history adjusted)",
            },
            {
                "Approach":        f"MC Aggregate VaR {self.confidence*100:.1f}%",
                "Capital (€M)":    self._mc_results["portfolio_var"],
                "Basel Version":   "Internal Model",
                "Notes":           f"Poisson-LogNormal, {self.n_simulations:,} sims",
            },
        ]
        return pd.DataFrame(rows).set_index("Approach")

    # ══════════════════════════════════════════════════════════════════
    # Visualisation
    # ══════════════════════════════════════════════════════════════════
    def plot_capital_comparison(self, save_path: str = None):
        """Bar chart comparing all capital approaches."""
        df = self.capital_comparison()

        colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
        fig, ax = plt.subplots(figsize=(10, 5))

        bars = ax.bar(
            range(len(df)),
            df["Capital (€M)"],
            color=colors,
            width=0.55,
            edgecolor="white",
            linewidth=1.2,
        )
        ax.bar_label(bars, fmt="€%.0fM", padding=5, fontsize=11, fontweight="bold")

        ax.set_xticks(range(len(df)))
        ax.set_xticklabels(df.index, rotation=15, ha="right", fontsize=10)
        ax.set_ylabel("Capital Requirement (EUR millions)")
        ax.set_title("Operational Risk Capital: BIA vs TSA vs SMA vs MC VaR 99.9%",
                     fontsize=13, fontweight="bold")
        ax.set_ylim(0, df["Capital (€M)"].max() * 1.18)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        ax.spines[["top", "right"]].set_visible(False)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        return fig

    def plot_cell_heatmap(self, metric: str = "VaR", save_path: str = None):
        """
        Heatmap of 99.9% VaR (or Expected Loss) across 8 BLs × 7 ETs.

        Parameters
        ----------
        metric : str
            "VaR" (default) or "EL" (Expected Loss).
        save_path : str or None
            File path to save the figure (PNG/SVG).
        """
        if self._mc_results is None:
            self.run_monte_carlo()

        data = (self._mc_results["cell_vars"] if metric == "VaR"
                else self._mc_results["cell_el"])

        fig, ax = plt.subplots(figsize=(14, 6))
        im = ax.imshow(data.values, cmap="YlOrRd", aspect="auto")

        ax.set_xticks(range(len(EVENT_TYPES)))
        ax.set_xticklabels(EVENT_TYPES, rotation=35, ha="right", fontsize=9)
        ax.set_yticks(range(len(BUSINESS_LINES)))
        ax.set_yticklabels(BUSINESS_LINES, fontsize=9)

        # Annotate each cell
        for i in range(len(BUSINESS_LINES)):
            for j in range(len(EVENT_TYPES)):
                val = data.iloc[i, j]
                color = "white" if val > data.values.max() * 0.65 else "black"
                ax.text(j, i, f"€{val:.1f}M", ha="center", va="center",
                        fontsize=7.5, color=color, fontweight="bold")

        cbar = plt.colorbar(im, ax=ax, pad=0.01)
        cbar.set_label(f"99.9% VaR (€M)" if metric == "VaR" else "Expected Loss (€M)",
                       fontsize=10)

        title = (f"Loss Event Heatmap — {'99.9% VaR' if metric == 'VaR' else 'Expected Loss'} "
                 f"by Business Line × Event Type (€M)")
        ax.set_title(title, fontsize=12, fontweight="bold", pad=12)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        return fig

    # ══════════════════════════════════════════════════════════════════
    # Full report
    # ══════════════════════════════════════════════════════════════════
    def print_full_report(self):
        """Print all three regulatory approach summaries to console."""
        if self._bia_result is None:
            self.run_bia()
        if self._tsa_result is None:
            self.run_tsa()
        if self._sma_result is None:
            self.run_sma()
        if self._mc_results is None:
            self.run_monte_carlo()

        self._bia_result.show()
        self._tsa_result.show()
        self._sma_result.show()

        print("\n" + "=" * 60)
        print("  CAPITAL COMPARISON SUMMARY")
        print("=" * 60)
        print(self.capital_comparison().to_string())

        mc = self._mc_results
        print(f"\n  MC Portfolio VaR 99.9%:        €{mc['portfolio_var']:,.2f}M")
        print(f"  MC Standalone Sum:             €{mc['standalone_sum']:,.2f}M")
        print(f"  Diversification Benefit:       €{mc['diversification_benefit']:,.2f}M")
        print("=" * 60 + "\n")
