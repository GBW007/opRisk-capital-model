"""
excel_report.py
===============
Generates a fully formatted Excel workbook (.xlsx) with four sheets:

  Sheet 1 — Capital Summary     BIA / TSA / SMA / MC VaR comparison table
  Sheet 2 — Business Lines      TSA attribution: GI × β by BL
  Sheet 3 — Scenario Analysis   Fraud / Cyber / Legal capital impact table
  Sheet 4 — Loss Heatmap        8 BL × 7 ET colour-coded VaR matrix

Uses openpyxl for cell formatting, conditional formatting, charts, and
data bars — replacing the need for manual Excel/VBA work.

HOW THIS REPLACES MANUAL REPORTING
-----------------------------------
  Before: Analyst copy-pastes capital figures from model → Excel, manually
          colours heatmap cells, recreates scenario table each quarter.
  After:  Run generate_report() → fully formatted .xlsx ready for Risk Committee.
"""

from __future__ import annotations

import os
import pandas as pd
import openpyxl
from openpyxl                          import Workbook
from openpyxl.styles                   import (
    Font, PatternFill, Alignment, Border, Side, GradientFill,
    numbers as num_styles,
)
from openpyxl.styles.numbers           import FORMAT_NUMBER_COMMA_SEPARATED1
from openpyxl.formatting.rule          import ColorScaleRule, DataBarRule
from openpyxl.chart                    import BarChart, Reference
from openpyxl.chart.series             import SeriesLabel
from openpyxl.utils                    import get_column_letter
from openpyxl.utils.dataframe          import dataframe_to_rows

from ..analysis.capital_calculator     import CapitalCalculator
from ..analysis.scenario_analysis      import ScenarioAnalysis, SCENARIOS
from ..data.constants                  import BUSINESS_LINES, EVENT_TYPES


# ── Style helpers ────────────────────────────────────────────────────────────

def _hdr_fill(hex_color: str) -> PatternFill:
    return PatternFill("solid", fgColor=hex_color)

def _font(bold=False, size=11, color="000000", italic=False):
    return Font(bold=bold, size=size, color=color, italic=italic)

def _border(style="thin"):
    s = Side(border_style=style)
    return Border(left=s, right=s, top=s, bottom=s)

def _center():
    return Alignment(horizontal="center", vertical="center", wrap_text=True)

def _right():
    return Alignment(horizontal="right", vertical="center")

HEADER_FILL   = _hdr_fill("1F3864")   # dark navy
SUBHDR_FILL   = _hdr_fill("2E75B6")   # medium blue
ACCENT_FILL   = _hdr_fill("D6E4F0")   # light blue
GOOD_FILL     = _hdr_fill("C6EFCE")   # green
BAD_FILL      = _hdr_fill("FFC7CE")   # red
NEUTRAL_FILL  = _hdr_fill("FFEB9C")   # yellow

WHITE_FONT  = _font(bold=True, color="FFFFFF", size=11)
TITLE_FONT  = _font(bold=True, size=13, color="1F3864")
BOLD_FONT   = _font(bold=True)
NORMAL_FONT = _font()
MONEY_FMT   = '#,##0.00'
PCT_FMT     = '0.00%'
INT_FMT     = '#,##0'


def _write_title(ws, row: int, col: int, text: str, merge_to_col: int = None):
    cell = ws.cell(row=row, column=col, value=text)
    cell.font      = TITLE_FONT
    cell.alignment = _center()
    if merge_to_col:
        ws.merge_cells(
            start_row=row, start_column=col,
            end_row=row,   end_column=merge_to_col,
        )


def _write_header_row(ws, row: int, headers: list[str], start_col: int = 1,
                      fill=HEADER_FILL, font=WHITE_FONT):
    for i, h in enumerate(headers):
        c            = ws.cell(row=row, column=start_col + i, value=h)
        c.fill       = fill
        c.font       = font
        c.alignment  = _center()
        c.border     = _border()


def _autofit_columns(ws, min_w=12, max_w=45):
    for col in ws.columns:
        max_len = 0
        col_letter = get_column_letter(col[0].column)
        for cell in col:
            try:
                max_len = max(max_len, len(str(cell.value or "")))
            except Exception:
                pass
        ws.column_dimensions[col_letter].width = min(max(max_len + 2, min_w), max_w)


# ── Sheet builders ───────────────────────────────────────────────────────────

def _sheet_capital_summary(wb: Workbook, calc: CapitalCalculator):
    ws = wb.create_sheet("1. Capital Summary")
    ws.sheet_view.showGridLines = False

    _write_title(ws, 1, 1, "Operational Risk Capital — Method Comparison", merge_to_col=5)

    headers = ["Approach", "Capital (€M)", "Basel Version", "Notes"]
    _write_header_row(ws, 3, headers)

    df = calc.capital_comparison().reset_index()
    colors = ["D6E4F0", "FDEBD0", "D5F5E3", "FADBD8"]

    for r_idx, (_, row) in enumerate(df.iterrows(), start=4):
        fill = _hdr_fill(colors[r_idx - 4])
        for c_idx, val in enumerate(row, start=1):
            cell          = ws.cell(row=r_idx, column=c_idx, value=val)
            cell.fill     = fill
            cell.border   = _border()
            cell.font     = BOLD_FONT if c_idx == 1 else NORMAL_FONT
            if c_idx == 2:
                cell.number_format = MONEY_FMT
                cell.alignment     = _right()

    # Highlight the highest capital figure in red
    capital_cells = [ws.cell(row=r, column=2) for r in range(4, 4 + len(df))]
    max_val       = max(c.value for c in capital_cells if isinstance(c.value, (int, float)))
    for c in capital_cells:
        if c.value == max_val:
            c.fill = _hdr_fill("FFC7CE")
            c.font = _font(bold=True, color="9C0006")

    # MC summary box
    ws.cell(row=9,  column=1, value="Monte Carlo Details").font = BOLD_FONT
    mc = calc._mc_results or {}
    details = [
        ("Portfolio VaR 99.9% (€M)",        mc.get("portfolio_var", "—")),
        ("Standalone Sum of Cell VaRs (€M)", mc.get("standalone_sum", "—")),
        ("Diversification Benefit (€M)",     mc.get("diversification_benefit", "—")),
    ]
    for i, (label, val) in enumerate(details, start=10):
        ws.cell(row=i, column=1, value=label).font   = BOLD_FONT
        c = ws.cell(row=i, column=2, value=val)
        c.number_format = MONEY_FMT
        c.alignment     = _right()

    _autofit_columns(ws)


def _sheet_business_lines(wb: Workbook, calc: CapitalCalculator):
    ws = wb.create_sheet("2. Business Lines")
    ws.sheet_view.showGridLines = False

    _write_title(ws, 1, 1, "TSA Attribution — Gross Income & Beta Factors by Business Line",
                 merge_to_col=7)

    gi_df   = calc._gi
    tsa     = calc._tsa_result
    betas   = tsa.beta_factors

    years = list(gi_df.columns)
    headers = ["Business Line", "β Factor"] + [f"GI {y} (€M)" for y in years] \
              + ["Avg β×GI (€M)", "Capital Share"]
    _write_header_row(ws, 3, headers)

    contrib  = tsa.capital_by_bl()
    share    = tsa.capital_share_by_bl()

    row_colors = ["EBF5FB", "FDFEFE"]
    for r_idx, bl in enumerate(BUSINESS_LINES, start=4):
        fill = _hdr_fill(row_colors[r_idx % 2])
        data = [bl, betas[bl]] + [gi_df.loc[bl, y] for y in years] \
               + [round(contrib[bl], 2), round(share.get(bl, 0) / 100, 4)]
        for c_idx, val in enumerate(data, start=1):
            cell          = ws.cell(row=r_idx, column=c_idx, value=val)
            cell.fill     = fill
            cell.border   = _border("thin")
            if c_idx == 2:
                cell.number_format = PCT_FMT
                cell.alignment     = _center()
            elif c_idx >= 3:
                cell.number_format = MONEY_FMT if c_idx < len(data) else PCT_FMT
                cell.alignment     = _right()

    # Totals row
    tr = 4 + len(BUSINESS_LINES)
    ws.cell(row=tr, column=1, value="TOTAL").font = BOLD_FONT
    for c_idx in range(3, 3 + len(years)):
        total = sum(gi_df.iloc[r, c_idx - 3] for r in range(len(BUSINESS_LINES)))
        cell  = ws.cell(row=tr, column=c_idx, value=round(total, 2))
        cell.number_format = MONEY_FMT
        cell.fill  = _hdr_fill("2E75B6")
        cell.font  = WHITE_FONT
        cell.border = _border()

    cap_total = ws.cell(row=tr, column=len(headers),   value=tsa.capital_requirement())
    cap_total.number_format = MONEY_FMT
    cap_total.fill  = _hdr_fill("1F3864")
    cap_total.font  = WHITE_FONT
    cap_total.border = _border()

    _autofit_columns(ws)


def _sheet_scenarios(wb: Workbook, sa: ScenarioAnalysis):
    ws = wb.create_sheet("3. Scenario Analysis")
    ws.sheet_view.showGridLines = False

    _write_title(ws, 1, 1,
                 "Scenario Analysis — Fraud / Cyber / Legal Tail Events",
                 merge_to_col=7)

    # Scenario definitions box
    ws.cell(row=3, column=1, value="Scenario Definitions").font = _font(bold=True, size=12)
    defs = [("Fraud", SCENARIOS["Fraud"]["description"],
             SCENARIOS["Fraud"]["real_world_ref"]),
            ("Cyber", SCENARIOS["Cyber"]["description"],
             SCENARIOS["Cyber"]["real_world_ref"]),
            ("Legal", SCENARIOS["Legal"]["description"],
             SCENARIOS["Legal"]["real_world_ref"])]
    fills = {"Fraud": "FADBD8", "Cyber": "D6EAF8", "Legal": "D5F5E3"}
    for i, (name, desc, ref) in enumerate(defs, start=4):
        ws.cell(row=i, column=1, value=name).font   = BOLD_FONT
        ws.cell(row=i, column=1).fill               = _hdr_fill(fills[name])
        ws.cell(row=i, column=2, value=desc).font   = NORMAL_FONT
        ws.cell(row=i, column=4, value=f"Ref: {ref}").font = _font(italic=True, size=9)

    # Results table
    headers = ["Scenario", "Description", "MC VaR 99.9% (€M)", "SMA Capital (€M)",
               "ΔVaR vs Base (€M)", "ΔSMA vs Base (€M)", "VaR Uplift %"]
    _write_header_row(ws, 8, headers)

    df = sa.scenario_comparison_table().reset_index()
    scen_fills = {"Base": "FFFFFF", "Fraud": "FFC7CE", "Cyber": "BDD7EE", "Legal": "C6EFCE"}

    for r_idx, (_, row) in enumerate(df.iterrows(), start=9):
        fill = _hdr_fill(scen_fills.get(row["Scenario"], "FFFFFF"))
        for c_idx, val in enumerate(row, start=1):
            cell          = ws.cell(row=r_idx, column=c_idx, value=val)
            cell.fill     = fill
            cell.border   = _border()
            if c_idx in (3, 4, 5, 6):
                try:
                    cell.number_format = MONEY_FMT
                    cell.alignment     = _right()
                except Exception:
                    pass
            if c_idx in (5, 6) and isinstance(val, (int, float)) and val > 0:
                cell.fill = _hdr_fill("FFC7CE")
                cell.font = _font(bold=True, color="9C0006")

    # Shock parameter table
    ws.cell(row=14, column=1, value="Shock Parameters Applied").font = _font(bold=True, size=12)
    shock_headers = ["Scenario", "Affected Cells (count)", "λ Multiplier", "μ Additive", "σ Additive"]
    _write_header_row(ws, 15, shock_headers, fill=SUBHDR_FILL)
    for i, (key, scen) in enumerate(SCENARIOS.items(), start=16):
        if key == "Base":
            continue
        n_cells = len(scen.get("affected_cells", []))
        data = [key, n_cells, scen.get("lambda_multiplier", 1.0),
                scen.get("mu_additive", 0.0), scen.get("sigma_additive", 0.0)]
        for c_idx, val in enumerate(data, start=1):
            cell = ws.cell(row=i, column=c_idx, value=val)
            cell.fill   = _hdr_fill(fills.get(key, "FFFFFF"))
            cell.border = _border()

    _autofit_columns(ws)


def _sheet_heatmap(wb: Workbook, calc: CapitalCalculator):
    ws = wb.create_sheet("4. Loss Heatmap")
    ws.sheet_view.showGridLines = False

    _write_title(ws, 1, 1,
                 "Loss Event Heatmap — 99.9% VaR by Business Line × Event Type (€M)",
                 merge_to_col=9)

    # Column headers = Event Types
    ws.cell(row=3, column=1, value="Business Line \\ Event Type").fill  = _hdr_fill("1F3864")
    ws.cell(row=3, column=1).font      = WHITE_FONT
    ws.cell(row=3, column=1).alignment = _center()
    ws.cell(row=3, column=1).border    = _border()

    for j, et in enumerate(EVENT_TYPES, start=2):
        c               = ws.cell(row=3, column=j, value=et)
        c.fill          = _hdr_fill("2E75B6")
        c.font          = WHITE_FONT
        c.alignment     = _center()
        c.border        = _border()

    # Totals column header
    tot_col = len(EVENT_TYPES) + 2
    ws.cell(row=3, column=tot_col, value="BL Total").fill  = _hdr_fill("1F3864")
    ws.cell(row=3, column=tot_col).font      = WHITE_FONT
    ws.cell(row=3, column=tot_col).alignment = _center()
    ws.cell(row=3, column=tot_col).border    = _border()

    cell_vars = calc._mc_results["cell_vars"]  # DataFrame (8 BLs × 7 ETs)

    # Row labels and data
    for i, bl in enumerate(BUSINESS_LINES, start=4):
        # BL label
        c            = ws.cell(row=i, column=1, value=bl)
        c.fill       = _hdr_fill("D6E4F0")
        c.font       = BOLD_FONT
        c.alignment  = _center()
        c.border     = _border()

        row_total = 0.0
        for j, et in enumerate(EVENT_TYPES, start=2):
            val  = cell_vars.loc[bl, et]
            row_total += val
            cell = ws.cell(row=i, column=j, value=round(val, 2))
            cell.number_format = MONEY_FMT
            cell.alignment     = _right()
            cell.border        = _border()

        # Row total
        rt               = ws.cell(row=i, column=tot_col, value=round(row_total, 2))
        rt.number_format = MONEY_FMT
        rt.fill          = _hdr_fill("EBF5FB")
        rt.font          = BOLD_FONT
        rt.alignment     = _right()
        rt.border        = _border()

    # ET totals row
    tot_row = 4 + len(BUSINESS_LINES)
    ws.cell(row=tot_row, column=1, value="ET Total").fill  = _hdr_fill("1F3864")
    ws.cell(row=tot_row, column=1).font      = WHITE_FONT
    ws.cell(row=tot_row, column=1).alignment = _center()
    ws.cell(row=tot_row, column=1).border    = _border()

    grand_total = 0.0
    for j, et in enumerate(EVENT_TYPES, start=2):
        col_sum = cell_vars[et].sum()
        grand_total += col_sum
        ct               = ws.cell(row=tot_row, column=j, value=round(col_sum, 2))
        ct.number_format = MONEY_FMT
        ct.fill          = _hdr_fill("2E75B6")
        ct.font          = WHITE_FONT
        ct.alignment     = _right()
        ct.border        = _border()

    gt               = ws.cell(row=tot_row, column=tot_col, value=round(grand_total, 2))
    gt.number_format = MONEY_FMT
    gt.fill          = _hdr_fill("1F3864")
    gt.font          = WHITE_FONT
    gt.alignment     = _right()
    gt.border        = _border()

    # ── Conditional formatting: 3-colour scale on data cells ──────────────
    data_range = (
        f"B4:{get_column_letter(len(EVENT_TYPES) + 1)}{3 + len(BUSINESS_LINES)}"
    )
    ws.conditional_formatting.add(
        data_range,
        ColorScaleRule(
            start_type="min",  start_color="63BE7B",   # green  = low VaR
            mid_type="percentile", mid_value=50, mid_color="FFEB84",  # yellow
            end_type="max",    end_color="F8696B",      # red    = high VaR
        ),
    )

    # Row height / column width
    for i in range(3, tot_row + 1):
        ws.row_dimensions[i].height = 22
    ws.column_dimensions["A"].width = 26
    for j in range(2, len(EVENT_TYPES) + 2):
        ws.column_dimensions[get_column_letter(j)].width = 18
    ws.column_dimensions[get_column_letter(tot_col)].width = 14

    # Legend note
    note_row = tot_row + 2
    ws.cell(row=note_row, column=1,
            value="Colour scale: Green = low 99.9% VaR  →  Red = high 99.9% VaR").font = \
        _font(italic=True, size=9, color="595959")


# ── Main entry point ─────────────────────────────────────────────────────────

def generate_report(output_path: str = "outputs/OpRisk_Capital_Report.xlsx",
                    n_simulations: int = 200_000) -> str:
    """
    Build the full Excel report and save to output_path.

    Parameters
    ----------
    output_path : str
        Destination .xlsx file path (created if it doesn't exist).
    n_simulations : int
        MC simulation count (trade off speed vs accuracy).

    Returns
    -------
    str — absolute path of the generated file.
    """
    print("▶ Running capital models …")
    calc = CapitalCalculator(n_simulations=n_simulations)
    calc.run_bia()
    calc.run_tsa()
    calc.run_sma()

    print("▶ Running Monte Carlo simulation …")
    calc.run_monte_carlo()

    print("▶ Running scenario analysis …")
    sa = ScenarioAnalysis(n_simulations=n_simulations)
    sa.run_all_scenarios()

    print("▶ Building Excel workbook …")
    wb = Workbook()
    wb.remove(wb.active)   # remove default blank sheet

    _sheet_capital_summary(wb, calc)
    _sheet_business_lines(wb, calc)
    _sheet_scenarios(wb, sa)
    _sheet_heatmap(wb, calc)

    # Document properties
    wb.properties.title   = "Operational Risk Capital Model"
    wb.properties.subject = "Basel BIA / TSA / SMA"
    wb.properties.creator = "OpRisk Capital Model"

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    wb.save(output_path)

    abs_path = os.path.abspath(output_path)
    print(f"✔ Report saved → {abs_path}")
    return abs_path
