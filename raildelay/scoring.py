"""Mark the validator against the answer key. Only this module (and the sampling demonstration) may read the
ground truth; validator.py and reconcile.py never import it."""
from __future__ import annotations

import pandas as pd

from . import params as P
from .submission import EXPECTED_FLAGS, Case


def _truth_line(truth_row, lines: pd.DataFrame, op_ref: str) -> pd.Series | None:
    if op_ref:
        hit = lines[lines["op_ref"] == op_ref]
    else:
        hit = lines[(lines["service_date"] == truth_row["service_date"]) & (lines["direction"] == truth_row["direction"])
                    & ((lines["rec_start_s"] - truth_row["start_s"]).abs() <= P.MATCH_WINDOW_S)]
    return None if hit.empty else hit.iloc[0]


def score(case: Case, lines: pd.DataFrame, km: pd.DataFrame, op_to_truth: dict[str, str]) -> dict:
    planted = case.planted
    rows, hit_lines, hit_days = [], set(), set()
    for p in planted.itertuples():
        expected = EXPECTED_FLAGS[p.error_type]
        flags: set[str] = set()
        if p.error_type.startswith(("E4", "E5_missing_day")) and p.truth_id == "":
            k = km[km["service_date"].str.startswith(p.service_date)]     # a day, or a whole month
            flags = set(k["flag"]) if len(k) and (k["flag"] != "").all() else set()
            hit_days.update(k.loc[k["flag"] != "", "service_date"])
        else:
            line = _truth_line({"service_date": p.service_date, "direction": p.direction, "start_s": p.start_s},
                               lines, p.op_ref)
            if line is not None:
                flags = set(filter(None, line["flags"].split(";")))
                if flags:
                    hit_lines.add(line["line_id"])
        rows.append({"planted_id": p.planted_id, "error_type": p.error_type, "detected": bool(flags & expected),
                     "flagged_for_other_reason": bool(flags and not flags & expected), "flags": ";".join(sorted(flags)),
                     "true_effect_minutes": p.d_minutes, "true_effect_count": p.d_count, "true_effect_km": p.d_km})
    marks = pd.DataFrame(rows, columns=["planted_id", "error_type", "detected", "flagged_for_other_reason", "flags",
                                        "true_effect_minutes", "true_effect_count", "true_effect_km"])
    marks = marks.astype({"detected": bool, "flagged_for_other_reason": bool})

    # flags raised on lines that carry no planted error
    truth = case.truth.set_index("truth_id")
    alarms = []
    for line in lines[(lines["primary_flag"] != "") & ~lines["line_id"].isin(hit_lines)].itertuples():
        tid = op_to_truth.get(line.op_ref, "")
        if not tid:
            near = case.truth[(case.truth["service_date"] == line.service_date)
                              & (case.truth["direction"] == line.direction)
                              & ((case.truth["start_s"] - line.rec_start_s).abs() <= P.MATCH_WINDOW_S)]
            tid = near["truth_id"].iat[0] if len(near) else ""
        agrees = False
        if tid:
            t = truth.loc[tid]
            true_min = 0.0 if t["excluded_true"] else t["duration_s"] / 60.0
            agrees = abs(line.rec_minutes - true_min) <= P.DURATION_TOL_S / 60.0
        alarms.append({"line_id": line.line_id, "check": line.primary_flag, "truth_id": tid,
                       "adjustment_agrees_with_truth": bool(agrees), "adj_minutes": line.adj_minutes,
                       "adj_count": int(line.adj_count)})
    for k in km[(km["flag"] != "") & ~km["service_date"].isin(hit_days)].itertuples():
        alarms.append({"line_id": k.service_date, "check": k.flag, "truth_id": "",
                       "adjustment_agrees_with_truth": False, "adj_minutes": 0.0, "adj_count": 0})
    alarms = pd.DataFrame(alarms, columns=["line_id", "check", "truth_id", "adjustment_agrees_with_truth",
                                           "adj_minutes", "adj_count"])
    by_type = marks.groupby("error_type").agg(planted=("detected", "size"), detected=("detected", "sum"),
                                              flagged_for_other_reason=("flagged_for_other_reason", "sum"))
    by_type["missed"] = by_type["planted"] - by_type["detected"] - by_type["flagged_for_other_reason"]
    flagged_total = int((lines["primary_flag"] != "").sum() + (km["flag"] != "").sum())
    return {"marks": marks, "alarms": alarms, "by_type": by_type.reset_index(),
            "summary": {"planted": int(len(marks)), "detected": int(marks["detected"].sum()),
                        "flagged_for_other_reason": int(marks["flagged_for_other_reason"].sum()),
                        "missed": int((~marks["detected"] & ~marks["flagged_for_other_reason"]).sum()),
                        "detection_rate": float(marks["detected"].mean()) if len(marks) else None,
                        "lines_flagged": flagged_total, "false_alarms": int(len(alarms)),
                        "false_alarms_adjustment_agrees_with_truth": int(alarms["adjustment_agrees_with_truth"].sum()),
                        "precision": float(1 - len(alarms) / flagged_total) if flagged_total else None}}
