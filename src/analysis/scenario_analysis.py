"""
scenario_analysis.py
=====================
Stress-test the capital model under three tail-event scenarios:
  1. FRAUD — Rogue trader / internal fraud spike
  2. CYBER — Ransomware / system-wide outage
  3. LEGAL — Regulatory sanction / class-action settlement
"""

from __future__ import annotations
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ..models.compound_dist import PoissonLognormalModel, AggregateRiskModel
from ..models.sma            import StandardisedMeasurementApproach
from ..data.sample_data      import get_fl_parameters, get_historical_losses, get_bi_components
from ..data.constants        import BUSINESS_LINES, EVENT_TYPES

SCENARIOS = {
    "Base": {},
    "Fraud": {
        "affected_cells": [
            ("Trading & Sales",    "Internal Fraud"),
            ("Asset Management",   "Internal Fraud"),
            ("Commercial Banking", "Internal Fraud"),
        ],
        "lambda_multiplier": 3.0,
        "mu_additive":       1.5,
        "sigma_additive":    0.3,
        "color":             "#C44E52",
        "description":       "Rogue-trader / internal fraud spike",
        "real_world_ref":    "SocGen (€4.9bn, 2008), Barings (£827m, 1995)",
    },
    "Cyber": {
        "affected_cells": [
            ("Payment & Settlement", "Business Disruption & System Failures"),
            ("Retail Banking",       "Business Disruption & System Failures"),
            ("Trading & Sales",      "Business Disruption & System Failures"),
            ("Retail Banking",       "External Fraud"),
        ],
        "lambda_multiplier": 5.0,
        "mu_additive":       2.0,
        "sigma_additive":    0.5,
        "color":             "#4C72B0",
        "description":       "Ransomware / system-wide cyber outage",
        "real_world_ref":    "Bangladesh Bank heist ($81M, 2016), NotPetya",
    },
    "Legal": {
        "affected_cells": [
            (bl, "Clients, Products & Business Practices")
            for bl in BUSINESS_LINES
        ],
        "lambda_multiplier": 1.0,
        "mu_additive":       3.0,
        "sigma_additive":    0.8,
        "color":             "#55A868",
        "description":       "Regulatory sanction / class-action settlement",
        "real_world_ref":    "LIBOR fines (>$9bn), PPI mis-selling (£40bn+)",
    },
}


class ScenarioAnalysis:
    """
    Runs stress scenarios on the capital model.

    Parameters
    ----------
    n_simulations : int
        MC simulations per scenario (default 50,000).
    confidence : float
        VaR confidence level (default 99.9%).
    seed : int
        Master random seed.
    """

    def __init__(self, n_simulations: int = 50_000, confidence: float = 0.999, seed: int = 42):
        self.n_simulations = n_simulations
        self.confidence    = confidence
        self.seed          = seed

        self._base_params  = get_fl_parameters()
        self._loss_hist    = get_historical_losses()
        self._bi_comps     = get_bi_components()
        self._results: dict = {}

    def _apply_shocks(self, scenario_key: str) -> pd.DataFrame:
        """Return a copy of fl_params with scenario shocks applied."""
        params   = self._base_params.copy()
        scenario = SCENARIOS.get(scenario_key, {})
        if not scenario:
            return params

        for (bl, et) in scenario.get("affected_cells", []):
            mask = (params["Business Line"] == bl) & (params["Event Type"] == et)
            params.loc[mask, "lambda"] *= scenario.get("lambda_multiplier", 1.0)
            params.loc[mask, "mu"]     += scenario.get("mu_additive", 0.0)
            params.loc[mask, "sigma"]  += scenario.get("sigma_additive", 0.0)

        return params

    def _build_cell_models(self, shocked_params: pd.DataFrame) -> list:
        """Build all BL×ET cell models from a params DataFrame."""
        models = []
        for bl_idx, bl in enumerate(BUSINESS_LINES):
            for et_idx, et in enumerate(EVENT_TYPES):
                row = shocked_params[
                    (shocked_params["Business Line"] == bl) &
                    (shocked_params["Event Type"] == et)
                ].iloc[0]
                cell_seed = self.seed + bl_idx * 100 + et_idx
                models.append(PoissonLognormalModel(
                    lambda_freq   = row["lambda"],
                    mu_sev        = row["mu"],
                    sigma_sev     = row["sigma"],
                    n_simulations = self.n_simulations,
                    seed          = cell_seed,
                ))
        return models

    def _compute_sma_capital(self, portfolio_var_m: float, base_var_m: float) -> float:
        """Compute shocked SMA capital by scaling LC proportionally to VaR uplift."""
        sma_base = StandardisedMeasurementApproach(self._bi_comps, self._loss_hist)
        bic      = sma_base.bic()
        if bic == 0 or base_var_m == 0:
            return sma_base.capital_requirement()
        scale     = portfolio_var_m / base_var_m
        lc_shock  = sma_base.loss_component() * scale
        ratio     = (lc_shock / bic) ** 0.8
        ilm_shock = math.log(math.exp(1) - 1 + ratio)
        return round(bic * ilm_shock, 2)

    def run_scenario(self, scenario_key: str) -> dict:
        """Run Monte Carlo for a single scenario."""
        if scenario_key in self._results:
            return self._results[scenario_key]

        shocked_params = self._apply_shocks(scenario_key)
        models         = self._build_cell_models(shocked_params)

        agg   = AggregateRiskModel(models, seed=self.seed)
        p_var = agg.portfolio_var(self.confidence) / 1e6
        s_sum = sum(m.var(self.confidence) / 1e6 for m in models)

        # Compute SMA capital (use base VaR for scaling; run base first if needed)
        if scenario_key == "Base":
            base_var_m = p_var
        else:
            # Ensure base is run first
            if "Base" not in self._results:
                self.run_scenario("Base")
            base_var_m = self._results["Base"]["portfolio_var"]

        sma_cap = self._compute_sma_capital(p_var, base_var_m)

        # Cell-level VaR matrix
        cell_vars = {}
        idx = 0
        for bl in BUSINESS_LINES:
            cell_vars[bl] = {}
            for et in EVENT_TYPES:
                cell_vars[bl][et] = round(models[idx].var(self.confidence) / 1e6, 3)
                idx += 1

        result = {
            "scenario":        scenario_key,
            "portfolio_var":   round(p_var, 2),
            "standalone_sum":  round(s_sum, 2),
            "sma_capital":     sma_cap,
            "cell_vars_df":    pd.DataFrame(cell_vars).T,
        }
        self._results[scenario_key] = result
        return result

    def run_all_scenarios(self) -> dict:
        """Run all 4 scenarios (Base + 3 stress)."""
        for key in SCENARIOS:
            self.run_scenario(key)
        return self._results

    def scenario_comparison_table(self) -> pd.DataFrame:
        """Summary table of capital impact across scenarios."""
        if not self._results:
            self.run_all_scenarios()

        base_var = self._results["Base"]["portfolio_var"]
        base_sma = self._results["Base"]["sma_capital"]
        rows = []
        for key, res in self._results.items():
            rows.append({
                "Scenario":            key,
                "Description":         SCENARIOS[key].get("description", "Base case"),
                "MC VaR 99.9% (€M)":  res["portfolio_var"],
                "SMA Capital (€M)":    res["sma_capital"],
                "ΔVaR vs Base (€M)":  round(res["portfolio_var"] - base_var, 2),
                "ΔSMA vs Base (€M)":  round(res["sma_capital"] - base_sma, 2),
                "VaR Uplift %":       f"{(res['portfolio_var']/base_var - 1)*100:.1f}%",
            })
        return pd.DataFrame(rows).set_index("Scenario")

    def cell_delta_heatmap(self, scenario_key: str, save_path: str = None):
        """Heatmap of VaR change (scenario − base) per BL × ET cell."""
        if "Base" not in self._results:
            self.run_scenario("Base")
        if scenario_key not in self._results:
            self.run_scenario(scenario_key)

        base_df  = self._results["Base"]["cell_vars_df"]
        scen_df  = self._results[scenario_key]["cell_vars_df"]
        delta_df = scen_df - base_df
        vmax     = max(abs(delta_df.values.min()), abs(delta_df.values.max()), 1e-9)

        fig, ax = plt.subplots(figsize=(14, 6))
        im = ax.imshow(delta_df.values, cmap="RdYlGn_r", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(EVENT_TYPES)))
        ax.set_xticklabels(EVENT_TYPES, rotation=35, ha="right", fontsize=9)
        ax.set_yticks(range(len(BUSINESS_LINES)))
        ax.set_yticklabels(BUSINESS_LINES, fontsize=9)
        for i in range(len(BUSINESS_LINES)):
            for j in range(len(EVENT_TYPES)):
                val = delta_df.iloc[i, j]
                col = "white" if abs(val) > vmax * 0.6 else "black"
                ax.text(j, i, f"+{val:.1f}" if val > 0 else f"{val:.1f}",
                        ha="center", va="center", fontsize=7.5, color=col, fontweight="bold")
        plt.colorbar(im, ax=ax, label="VaR Change vs Base (€M)")
        ax.set_title(
            f"Capital Uplift Heatmap — {scenario_key} Scenario\n"
            f"({SCENARIOS[scenario_key].get('description', '')})",
            fontsize=12, fontweight="bold", pad=12,
        )
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        return fig

    def plot_scenario_bar(self, save_path: str = None):
        """Grouped bar chart of MC VaR and SMA capital per scenario."""
        if not self._results:
            self.run_all_scenarios()
        df     = self.scenario_comparison_table()
        x      = np.arange(len(df))
        width  = 0.38
        colors = [SCENARIOS[k].get("color", "#777") for k in df.index]

        fig, ax = plt.subplots(figsize=(11, 6))
        bars1 = ax.bar(x - width/2, df["MC VaR 99.9% (€M)"], width,
                       label="MC VaR 99.9%", color=colors, alpha=0.85, edgecolor="white")
        bars2 = ax.bar(x + width/2, df["SMA Capital (€M)"], width,
                       label="SMA Capital",  color=colors, alpha=0.45, edgecolor="black", linewidth=0.8)
        ax.bar_label(bars1, fmt="€%.0fM", padding=4, fontsize=9, fontweight="bold")
        ax.bar_label(bars2, fmt="€%.0fM", padding=4, fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(df.index, fontsize=11)
        ax.set_ylabel("Capital (€M)")
        ax.set_title("Scenario Analysis: Fraud, Cyber, Legal Tail Events", fontsize=13, fontweight="bold")
        ax.legend(fontsize=10)
        ax.set_ylim(0, max(df["MC VaR 99.9% (€M)"].max(), df["SMA Capital (€M)"].max()) * 1.20)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        return fig

    def print_report(self):
        """Print scenario comparison table to console."""
        print("\n" + "=" * 75)
        print("  SCENARIO ANALYSIS — Fraud / Cyber / Legal Tail Events")
        print("=" * 75)
        print(self.scenario_comparison_table().to_string())
        print()
        for key in ["Fraud", "Cyber", "Legal"]:
            ref = SCENARIOS[key].get("real_world_ref", "")
            print(f"  {key:8s} ─ Real-world references: {ref}")
        print("=" * 75 + "\n")
