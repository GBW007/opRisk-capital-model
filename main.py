"""
main.py
=======
Entry point for the Operational Risk Capital Model.

Usage
-----
  # Full run — capital models + scenarios + Excel report + charts
  python main.py

  # Quick run (fewer MC simulations, faster)
  python main.py --quick

  # Capital comparison only (no Excel output)
  python main.py --no-excel

  # Save all charts to outputs/
  python main.py --save-charts

  # Custom MC simulation count
  python main.py --sims 500000
"""

import argparse
import os
import sys
import time

# Make src importable when running from project root
sys.path.insert(0, os.path.dirname(__file__))

from src.analysis.capital_calculator import CapitalCalculator
from src.analysis.scenario_analysis  import ScenarioAnalysis


def parse_args():
    p = argparse.ArgumentParser(description="Operational Risk Capital Model")
    p.add_argument("--quick",       action="store_true",
                   help="Use fewer simulations for speed (50k instead of 200k)")
    p.add_argument("--no-excel",    action="store_true",
                   help="Skip Excel report generation")
    p.add_argument("--save-charts", action="store_true",
                   help="Save PNG charts to outputs/")
    p.add_argument("--sims",        type=int, default=None,
                   help="Override Monte Carlo simulation count")
    p.add_argument("--confidence",  type=float, default=0.999,
                   help="VaR confidence level (default: 0.999)")
    return p.parse_args()


def banner():
    print()
    print("╔══════════════════════════════════════════════════════════╗")
    print("║   Operational Risk Capital Model                        ║")
    print("║   Basel BIA / TSA / SMA (Basel IV) + Monte Carlo        ║")
    print("║   8 Business Lines × 7 Event Types                      ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()


def run_capital_models(n_sims: int, confidence: float, save_charts: bool):
    """Run BIA, TSA, SMA, and Monte Carlo capital models."""
    print("━" * 60)
    print(" STEP 1 — Regulatory Capital Approaches")
    print("━" * 60)

    t0   = time.time()
    calc = CapitalCalculator(n_simulations=n_sims, confidence=confidence)

    calc.run_bia()
    calc.run_tsa()
    calc.run_sma()

    print(f"  BIA capital:  €{calc._bia_result.capital_requirement():>8,.2f}M")
    print(f"  TSA capital:  €{calc._tsa_result.capital_requirement():>8,.2f}M")
    print(f"  SMA capital:  €{calc._sma_result.capital_requirement():>8,.2f}M")

    print(f"\n  Running {n_sims:,} Monte Carlo scenarios …")
    calc.run_monte_carlo()
    mc = calc._mc_results
    print(f"  MC VaR 99.9%: €{mc['portfolio_var']:>8,.2f}M")
    print(f"  (diversification benefit: €{mc['diversification_benefit']:,.2f}M)")
    print(f"  ✓ Completed in {time.time() - t0:.1f}s")

    calc.print_full_report()

    if save_charts:
        os.makedirs("outputs", exist_ok=True)
        fig1 = calc.plot_capital_comparison(save_path="outputs/capital_comparison.png")
        fig2 = calc.plot_cell_heatmap(save_path="outputs/heatmap_var.png")
        fig3 = calc.plot_cell_heatmap(metric="EL", save_path="outputs/heatmap_el.png")
        print("  📊 Charts saved to outputs/")

    return calc


def run_scenarios(n_sims: int, confidence: float, save_charts: bool):
    """Run Fraud / Cyber / Legal scenario analysis."""
    print("\n" + "━" * 60)
    print(" STEP 2 — Scenario Analysis (Stress Testing)")
    print("━" * 60)

    t0 = time.time()
    sa = ScenarioAnalysis(n_simulations=n_sims, confidence=confidence)
    sa.run_all_scenarios()
    sa.print_report()

    if save_charts:
        sa.plot_scenario_bar(save_path="outputs/scenario_bar.png")
        for scen in ["Fraud", "Cyber", "Legal"]:
            sa.cell_delta_heatmap(
                scen, save_path=f"outputs/delta_heatmap_{scen.lower()}.png"
            )
        print("  📊 Scenario charts saved to outputs/")

    print(f"  ✓ Scenarios completed in {time.time() - t0:.1f}s")
    return sa


def run_excel_report(n_sims: int):
    """Generate the Excel scenario analysis and heatmap workbook."""
    print("\n" + "━" * 60)
    print(" STEP 3 — Excel Report Generation")
    print("━" * 60)

    from src.excel.excel_report import generate_report
    out = generate_report(
        output_path="outputs/OpRisk_Capital_Report.xlsx",
        n_simulations=n_sims,
    )
    print(f"  📁 Excel report: {out}")


def main():
    banner()
    args = parse_args()

    # Simulation count
    if args.sims is not None:
        n_sims = args.sims
    elif args.quick:
        n_sims = 20_000
        print("  [Quick mode: 20,000 simulations — use default for production]\n")
    else:
        n_sims = 100_000

    # Run models
    run_capital_models(n_sims, args.confidence, args.save_charts)
    run_scenarios(n_sims, args.confidence, args.save_charts)

    if not args.no_excel:
        run_excel_report(n_sims)

    print("\n  ✅ All steps complete.\n")


if __name__ == "__main__":
    main()
