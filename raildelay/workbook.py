"""Excel workbook of the reconciliation with live formulas (openpyxl), and an evaluator for testing them.

Inputs (submitted and recomputed durations, evidence test results, train-km) are values; every derived column,
the monthly roll-up and the ILLUSTRATIVE payment are formulas, so a reader can change an input and see the effect.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill

from . import params as P

PARAMS = [("rate_per_place_km", P.PAY["rate_per_place_km"], "ILLUSTRATIVE; equals the published 2020-2023 RRI rate (fact F34)"),
          ("places_per_train", P.PAY["places_per_train"], "ASSUMPTION"),
          ("mkbf_floor", P.PAY["mkbf_floor"], "ILLUSTRATIVE; mirrors the published RRI qualifying level (fact F33)"),
          ("mkbf_full", P.PAY["mkbf_full"], "ILLUSTRATIVE; mirrors the published RRI full-payment level (fact F33)"),
          ("deduction_per_delay_min", P.PAY["deduction_per_delay_min"], "ILLUSTRATIVE"),
          ("count_over_s", P.COUNT_OVER_S, "REAL threshold: more than five minutes (fact F01)"),
          ("register_min_s", P.REGISTER_MIN_S, "ILLUSTRATIVE register threshold"),
          ("severe_s", P.SEVERE_S, "REAL threshold: more than 30 minutes (fact F05)"),
          ("duration_tol_s", P.DURATION_TOL_S, "ASSUMPTION"),
          ("km_tol", P.KM_TOL, "ASSUMPTION")]
PCELL = {name: f"Parameters!$B${i + 2}" for i, (name, _, _) in enumerate(PARAMS)}
HEAD = Font(bold=True)
INPUT = PatternFill("solid", fgColor="FFF2CC")


def _band(cell: str) -> str:
    return f"(({cell}>={PCELL['register_min_s']})+({cell}>{PCELL['count_over_s']})+({cell}>{PCELL['severe_s']}))"


def build(lines: pd.DataFrame, km: pd.DataFrame, path: Path) -> dict:
    wb = Workbook()
    ws = wb.active
    ws.title = "Read me"
    for row in [
        ["Reconciliation of a SYNTHETIC rail performance submission with an independent recomputation"],
        ["Personal portfolio project, built with AI assistance. Not affiliated with or endorsed by LTA or any operator."],
        ["Every operator figure here is SYNTHETIC. The payment formula is ILLUSTRATIVE and is not an LTA scheme."],
        ["Yellow cells are inputs (values). All other numeric cells are formulas."],
        ["Incidents: one row per reconciliation line. DailyKm: one row per service day. Monthly: roll-up. Payment: result."],
        ["Check codes are explained in the README of the repository."],
    ]:
        ws.append(row)
    ws["A1"].font = HEAD

    ps = wb.create_sheet("Parameters")
    ps.append(["parameter", "value", "label"])
    for name, value, label in PARAMS:
        ps.append([name, value, label])
    for c in ps[1]:
        c.font = HEAD
    for r in range(2, len(PARAMS) + 2):
        ps.cell(row=r, column=2).fill = INPUT

    inc = wb.create_sheet("Incidents")
    inc.append(["line_id", "op_ref", "det_id", "service_date", "direction", "station", "sub_duration_s",
                "rec_duration_s", "exclusion_ground", "exclusion_valid", "flags", "in_register", "in_log", "diff_s",
                "adopted_duration_s", "sub_count", "sub_minutes", "rec_count", "rec_minutes", "adj_count",
                "adj_minutes", "month"])
    for i, ln in enumerate(lines.itertuples(), start=2):
        inc.append([ln.line_id, ln.op_ref, ln.det_id, ln.service_date, ln.direction, ln.station,
                    int(ln.sub_duration_s), int(ln.rec_duration_s), ln.exclusion_ground, bool(ln.exclusion_valid),
                    ln.flags, int(ln.op_ref != ""), int(ln.det_id != "")])
        g, h = f"G{i}", f"H{i}"
        inc[f"N{i}"] = f'=IF(AND(L{i}=1,M{i}=1),{g}-{h},0)'
        inc[f"O{i}"] = (f'=IF(M{i}=0,0,IF(L{i}=0,{h},IF(OR({_band(g)}<>{_band(h)},'
                        f'ABS({g}-{h})>{PCELL["duration_tol_s"]}),{h},{g})))')
        inc[f"P{i}"] = f'=IF(AND(L{i}=1,I{i}="",{g}>{PCELL["count_over_s"]}),1,0)'
        inc[f"Q{i}"] = f'=IF(AND(L{i}=1,I{i}="",{g}>={PCELL["register_min_s"]}),{g}/60,0)'
        inc[f"R{i}"] = f'=IF(AND(M{i}=1,NOT(J{i}),O{i}>{PCELL["count_over_s"]}),1,0)'
        inc[f"S{i}"] = f'=IF(AND(M{i}=1,NOT(J{i}),O{i}>={PCELL["register_min_s"]}),O{i}/60,0)'
        inc[f"T{i}"] = f"=R{i}-P{i}"
        inc[f"U{i}"] = f"=S{i}-Q{i}"
        inc[f"V{i}"] = f"=LEFT(D{i},7)"
        for col in "GHIJ":
            inc[f"{col}{i}"].fill = INPUT
    n_inc = len(lines) + 1

    dk = wb.create_sheet("DailyKm")
    dk.append(["service_date", "sub_rows", "sub_km", "rec_km", "in_log", "diff_km", "flag", "adj_km", "month"])
    for i, k in enumerate(km.itertuples(), start=2):
        in_log = int(k.flag != "K4")
        dk.append([k.service_date, int(k.sub_rows), float(k.sub_km), float(k.rec_km), in_log])
        dk[f"F{i}"] = f"=D{i}-C{i}"
        dk[f"G{i}"] = (f'=IF(E{i}=0,"K4",IF(B{i}=0,"K1",IF(B{i}>1,"K2",'
                       f'IF(ABS(F{i})>{PCELL["km_tol"]},"K3",""))))')
        dk[f"H{i}"] = f'=IF(G{i}<>"",F{i},0)'
        dk[f"I{i}"] = f"=LEFT(A{i},7)"
        for col in "BCDE":
            dk[f"{col}{i}"].fill = INPUT
    n_km = len(km) + 1

    mo = wb.create_sheet("Monthly")
    mo.append(["month", "sub_km", "rec_km", "sub_delays_over_5min", "rec_delays_over_5min", "sub_delay_min",
               "rec_delay_min"])
    months = sorted(set(km["service_date"].str[:7]))
    for i, m in enumerate(months, start=2):
        mo.append([m])
        mo[f"B{i}"] = f"=SUMIFS(DailyKm!$C$2:$C${n_km},DailyKm!$I$2:$I${n_km},A{i})"
        mo[f"C{i}"] = f"=B{i}+SUMIFS(DailyKm!$H$2:$H${n_km},DailyKm!$I$2:$I${n_km},A{i})"
        for col, src in zip("DEFG", "PRQS"):
            mo[f"{col}{i}"] = f"=SUMIFS(Incidents!${src}$2:${src}${n_inc},Incidents!$V$2:$V${n_inc},A{i})"
    n_mo = len(months) + 1

    pay = wb.create_sheet("Payment")
    pay.append(["ILLUSTRATIVE payment (not an LTA scheme)", "Submitted", "Recomputed", "Difference"])
    rows = [("train_km", f"=SUM(Monthly!B2:B{n_mo})", f"=SUM(Monthly!C2:C{n_mo})"),
            ("delays_over_5min", f"=SUM(Monthly!D2:D{n_mo})", f"=SUM(Monthly!E2:E{n_mo})"),
            ("delay_minutes", f"=SUM(Monthly!F2:F{n_mo})", f"=SUM(Monthly!G2:G{n_mo})"),
            ("mkbf_train_km", "=IF({c}3=0,0,{c}2/{c}3)", None),
            ("tier", f"=IF({{c}}3=0,1,MAX(0,MIN(1,({{c}}5-{PCELL['mkbf_floor']})/({PCELL['mkbf_full']}-{PCELL['mkbf_floor']}))))", None),
            ("full_amount", f"={PCELL['rate_per_place_km']}*{PCELL['places_per_train']}*{{c}}2", None),
            ("reliability_payment", "={c}7*{c}6", None),
            ("deduction", f"={PCELL['deduction_per_delay_min']}*{{c}}4", None),
            ("payment", "=MAX(0,{c}8-{c}9)", None)]
    for r, (name, sub, rec) in enumerate(rows, start=2):
        pay.cell(row=r, column=1, value=name)
        pay.cell(row=r, column=2, value=sub.format(c="B"))
        pay.cell(row=r, column=3, value=(rec or sub).format(c="C"))
        pay.cell(row=r, column=4, value=f"=C{r}-B{r}")
    pay.append(["Note: mkbf_train_km shows 0 when there is no counted delay; the tier is then 1."])
    for sheet in (inc, dk, mo, pay):
        for c in sheet[1]:
            c.font = HEAD
        sheet.freeze_panes = "A2"
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return {"incident_rows": len(lines), "km_rows": len(km), "months": len(months)}


def formula_cells(path: Path) -> int:
    """Number of cells that hold a formula (inputs, labels and headings are not counted)."""
    wb = load_workbook(path)
    return sum(c.data_type == "f" for ws in wb for row in ws.iter_rows() for c in row)


def evaluate(path: Path) -> dict:
    """Evaluate every formula with the `formulas` package. Returns {(SHEET, cell): value}."""
    import formulas

    model = formulas.ExcelModel().loads(str(path)).finish()
    sol = model.calculate()
    out = {}
    for key, rng in sol.items():
        try:
            sheet, cell = str(key).rsplit("!", 1)
        except ValueError:
            continue
        if ":" in cell:
            continue
        sheet = sheet.strip("'").split("]")[-1].upper()
        val = rng.value[0, 0] if hasattr(rng, "value") else rng
        out[(sheet, cell.replace("$", ""))] = val
    return out
