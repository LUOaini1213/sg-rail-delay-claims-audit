"""Line-by-line reconciliation of the operator's submission with the validator's figures, and the effect of each
discrepancy on the ILLUSTRATIVE payment.

Check codes
  D1  duration differs from the log by more than the tolerance (same band)
  D2  duration falls in a different band (under 2 min / 2 to 5 min / over 5 min / over 30 min) than the log shows
  C1  reported cause differs from the subsystem of the linked fault record
  X1  exclusion claimed as external, but an equipment fault record sits in the evidence window
  X2  exclusion claimed as external, but no external record corroborates it
  X3  exclusion claimed for planned works, but no notice covers that date, time and station
  R1  incident of two minutes or more in the log, not in the register
  R2  register row with no counterpart in the log
  K1  day in the log, missing from the daily train-km table
  K2  day entered more than once
  K3  train-km differ from the log
  K4  day in the table, not in the log
ILLUSTRATIVE exclusion rule: an incident does not count if (G1) an external record corroborates it and no
equipment fault record sits in the evidence window, or (G2) a planned-works notice covers its date, time and
station. Where the log and the register disagree on a duration beyond the tolerance or across a band, the log
figure is used.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import params as P
from . import payment

PRIORITY = ["R1", "R2", "X1", "X2", "X3", "D2", "D1", "C1", "K1", "K2", "K3", "K4"]
FINDING_TEXT = {
    "D1": "Duration differs from the log by more than the tolerance",
    "D2": "Duration falls in a different band than the log shows",
    "C1": "Reported cause differs from the linked fault record",
    "X1": "Exclusion claimed although an equipment fault record is linked",
    "X2": "Exclusion claimed without a corroborating external record",
    "X3": "Planned-works exclusion without a matching notice",
    "R1": "Incident in the log but not in the register",
    "R2": "Register row with no counterpart in the log",
    "K1": "Day missing from the train-km table",
    "K2": "Day entered more than once in the train-km table",
    "K3": "Train-km differ from the log",
    "K4": "Day in the train-km table but not in the log",
}


def to_seconds(clock: str) -> int:
    h, m, s = (int(x) for x in clock.split(":"))
    return h * 3600 + m * 60 + s


def band(duration_s: float) -> int:
    if duration_s < P.REGISTER_MIN_S:
        return 0
    if duration_s <= P.COUNT_OVER_S:
        return 1
    if duration_s <= P.SEVERE_S:
        return 2
    return 3


def match(register: pd.DataFrame, incidents: pd.DataFrame, stations: list[str]) -> list[tuple[int, int]]:
    """One-to-one pairs (register index, incident index): same day and direction, neighbouring station at most,
    starts within the window; closest starts are paired first."""
    pos = {s: i for i, s in enumerate(stations)}
    reg = register.assign(start_s=register["start_time"].map(to_seconds), _r=np.arange(len(register)))
    inc = incidents.assign(_i=np.arange(len(incidents)))
    pairs = reg.merge(inc, on=["service_date", "direction"], suffixes=("_r", "_i"))
    pairs["gap"] = (pairs["start_s_r"] - pairs["start_s_i"]).abs()
    pairs["dist"] = (pairs["station_r"].map(pos) - pairs["station_i"].map(pos)).abs()
    pairs = pairs[(pairs["gap"] <= P.MATCH_WINDOW_S) & (pairs["dist"] <= 1)].sort_values(["gap", "dist", "_r", "_i"])
    used_r, used_i, out = set(), set(), []
    for r, i in zip(pairs["_r"], pairs["_i"]):
        if r not in used_r and i not in used_i:
            used_r.add(r)
            used_i.add(i)
            out.append((int(r), int(i)))
    return out


def notice_covers(works: pd.DataFrame, notice_ref: str, service_date: str, start_s: int, station: str,
                  stations: list[str]) -> bool:
    w = works[works["notice_ref"] == notice_ref]
    if w.empty:
        return False
    w = w.iloc[0]
    pos = {s: i for i, s in enumerate(stations)}
    lo, hi = sorted((pos[w["from_station"]], pos[w["to_station"]]))
    return bool(w["service_date"] == service_date and w["start_s"] <= start_s <= w["end_s"]
                and lo <= pos[station] <= hi)


def _contribution(duration_s: float, excluded: bool) -> tuple[int, float]:
    if excluded:
        return 0, 0.0
    return int(duration_s > P.COUNT_OVER_S), (duration_s / 60.0 if duration_s >= P.REGISTER_MIN_S else 0.0)


def reconcile_incidents(register: pd.DataFrame, incidents: pd.DataFrame, works: pd.DataFrame,
                        stations: list[str]) -> pd.DataFrame:
    pairs = match(register, incidents, stations)
    matched_r = {r for r, _ in pairs}
    matched_i = {i for _, i in pairs}
    lines = []
    for r, i in pairs:
        s, d = register.iloc[r], incidents.iloc[i]
        flags = []
        sub_d, rec_d = int(s["duration_s"]), int(d["duration_s"])
        if band(sub_d) != band(rec_d):
            flags.append("D2")
        elif abs(sub_d - rec_d) > P.DURATION_TOL_S:
            flags.append("D1")
        adopted = rec_d if flags else sub_d
        ground = s["exclusion_ground"]
        claimed, valid = ground != "", False
        if ground == "G1":
            valid = bool(d["external_in_window"]) and not bool(d["equipment_in_window"])
            if d["equipment_in_window"]:
                flags.append("X1")
            elif not d["external_in_window"]:
                flags.append("X2")
        elif claimed:
            valid = notice_covers(works, s["notice_ref"], s["service_date"], int(d["start_s"]), d["station"], stations)
            if not valid:
                flags.append("X3")
        if not any(f.startswith("X") for f in flags) and d["linked_sub"] and s["cause"] != d["linked_sub"]:
            flags.append("C1")
        sub_c, sub_m = _contribution(sub_d, claimed)
        rec_c, rec_m = _contribution(adopted, claimed and valid)
        lines.append({"op_ref": s["op_ref"], "det_id": d["det_id"], "service_date": s["service_date"],
                      "direction": s["direction"], "station": d["station"],
                      "sub_start_s": to_seconds(s["start_time"]), "rec_start_s": int(d["start_s"]),
                      "sub_duration_s": sub_d, "rec_duration_s": rec_d, "adopted_duration_s": adopted,
                      "sub_cause": s["cause"], "linked_sub": d["linked_sub"], "linked_event": d["linked_event"],
                      "linked_asset": d["linked_asset"], "exclusion_ground": ground, "notice_ref": s["notice_ref"],
                      "exclusion_valid": bool(claimed and valid), "flags": flags, "sub_count": sub_c,
                      "sub_minutes": sub_m, "rec_count": rec_c, "rec_minutes": rec_m})
    for i in range(len(incidents)):
        d = incidents.iloc[i]
        if i in matched_i or d["duration_s"] < P.REGISTER_MIN_S:
            continue
        excluded = bool(d["external_in_window"]) and not bool(d["equipment_in_window"])
        rec_c, rec_m = _contribution(int(d["duration_s"]), excluded)
        lines.append({"op_ref": "", "det_id": d["det_id"], "service_date": d["service_date"],
                      "direction": d["direction"], "station": d["station"], "sub_start_s": -1,
                      "rec_start_s": int(d["start_s"]), "sub_duration_s": 0, "rec_duration_s": int(d["duration_s"]),
                      "adopted_duration_s": int(d["duration_s"]), "sub_cause": "", "linked_sub": d["linked_sub"],
                      "linked_event": d["linked_event"], "linked_asset": d["linked_asset"], "exclusion_ground": "",
                      "notice_ref": "", "exclusion_valid": excluded, "flags": ["R1"], "sub_count": 0,
                      "sub_minutes": 0.0, "rec_count": rec_c, "rec_minutes": rec_m})
    for r in range(len(register)):
        if r in matched_r:
            continue
        s = register.iloc[r]
        sub_c, sub_m = _contribution(int(s["duration_s"]), s["exclusion_ground"] != "")
        lines.append({"op_ref": s["op_ref"], "det_id": "", "service_date": s["service_date"],
                      "direction": s["direction"], "station": s["station"],
                      "sub_start_s": to_seconds(s["start_time"]), "rec_start_s": -1,
                      "sub_duration_s": int(s["duration_s"]), "rec_duration_s": 0, "adopted_duration_s": 0,
                      "sub_cause": s["cause"], "linked_sub": "", "linked_event": "", "linked_asset": "",
                      "exclusion_ground": s["exclusion_ground"], "notice_ref": s["notice_ref"],
                      "exclusion_valid": False, "flags": ["R2"], "sub_count": sub_c, "sub_minutes": sub_m,
                      "rec_count": 0, "rec_minutes": 0.0})
    out = pd.DataFrame(lines)
    out["adj_count"] = out["rec_count"] - out["sub_count"]
    out["adj_minutes"] = out["rec_minutes"] - out["sub_minutes"]
    out["primary_flag"] = out["flags"].map(primary)
    out["flags"] = out["flags"].map(";".join)
    out = out.sort_values(["service_date", "rec_start_s", "sub_start_s", "direction"], kind="stable")
    out = out.reset_index(drop=True)
    out.insert(0, "line_id", [f"L{i + 1:04d}" for i in range(len(out))])
    return out


def primary(flags: list[str]) -> str:
    return next((f for f in PRIORITY if f in flags), "")


def reconcile_km(sub_daily: pd.DataFrame, rec_daily: pd.DataFrame) -> pd.DataFrame:
    sub = sub_daily.groupby("service_date").agg(sub_rows=("revenue_train_km", "size"),
                                                sub_km=("revenue_train_km", "sum"))
    rec = rec_daily.set_index("service_date")[["revenue_train_km"]].rename(columns={"revenue_train_km": "rec_km"})
    both = sub.join(rec, how="outer")
    both["in_log"] = both["rec_km"].notna()
    both = both.fillna({"sub_rows": 0, "sub_km": 0.0, "rec_km": 0.0}).reset_index()
    both["sub_rows"] = both["sub_rows"].astype(int)

    def flag(row) -> str:
        if not row["in_log"]:
            return "K4"
        if row["sub_rows"] == 0:
            return "K1"
        if row["sub_rows"] > 1:
            return "K2"
        return "K3" if abs(row["sub_km"] - row["rec_km"]) > P.KM_TOL else ""

    both["flag"] = both.apply(flag, axis=1)
    both["adj_km"] = np.where(both["flag"] != "", both["rec_km"] - both["sub_km"], 0.0)
    return both.drop(columns="in_log")


def totals(lines: pd.DataFrame, km: pd.DataFrame) -> dict:
    sub = {"train_km": float(km["sub_km"].sum()), "delays_over_5min": int(lines["sub_count"].sum()),
           "delay_minutes": float(lines["sub_minutes"].sum())}
    rec = {"train_km": float(km["sub_km"].sum() + km["adj_km"].sum()),
           "delays_over_5min": int(lines["rec_count"].sum()), "delay_minutes": float(lines["rec_minutes"].sum())}
    return {"submitted": payment.payment(**sub), "recomputed": payment.payment(**rec)}


def adjustments(lines: pd.DataFrame, km: pd.DataFrame) -> pd.DataFrame:
    """One row per discrepancy that changes an input of the payment."""
    a = lines[lines["primary_flag"] != ""][["line_id", "primary_flag", "adj_count", "adj_minutes"]].copy()
    a = a.rename(columns={"line_id": "ref", "primary_flag": "check", "adj_count": "d_count", "adj_minutes": "d_minutes"})
    a["d_km"] = 0.0
    k = km[km["flag"] != ""][["service_date", "flag", "adj_km"]].rename(
        columns={"service_date": "ref", "flag": "check", "adj_km": "d_km"})
    k["d_count"], k["d_minutes"] = 0, 0.0
    return pd.concat([a, k], ignore_index=True)[["ref", "check", "d_km", "d_count", "d_minutes"]]


def _pay(base: dict, d_km: float, d_count: float, d_minutes: float) -> float:
    return payment.payment(base["train_km"] + d_km, int(round(base["delays_over_5min"] + d_count)),
                           base["delay_minutes"] + d_minutes)["payment"]


def effects(submitted: dict, adj: pd.DataFrame, by: str = "check") -> pd.DataFrame:
    """Payment effect of each group of discrepancies, two ways.

    alone          correct only this group in the submission
    leave_one_out  correct everything, then put this group's error back; the sign is flipped so that both
                   columns read 'change in payment caused by correcting the group'
    The two differ whenever the payment is not a straight line in its inputs, as with a tier threshold.
    """
    all_km, all_c, all_m = adj["d_km"].sum(), adj["d_count"].sum(), adj["d_minutes"].sum()
    p_sub = _pay(submitted, 0.0, 0, 0.0)
    p_all = _pay(submitted, all_km, all_c, all_m)
    rows = []
    for key, g in adj.groupby(by, sort=False):
        km, c, m = g["d_km"].sum(), g["d_count"].sum(), g["d_minutes"].sum()
        rows.append({by: key, "lines": len(g), "d_km": float(km), "d_count": int(c), "d_minutes": float(m),
                     "effect_alone": _pay(submitted, km, c, m) - p_sub,
                     "effect_leave_one_out": p_all - _pay(submitted, all_km - km, all_c - c, all_m - m)})
    out = pd.DataFrame(rows, columns=[by, "lines", "d_km", "d_count", "d_minutes", "effect_alone",
                                      "effect_leave_one_out"])
    out.attrs["total_effect"] = p_all - p_sub
    return out


def classify(check: str, effect: float, materiality: dict = P.MATERIALITY) -> str:
    """Findings classification (the auditor's ASSUMPTION): money first, then the nature of the failure.

    High    payment effect of S$100,000 or more, or a delay moved across the five-minute line (D2 / R1 over 5 min
            are caught by the money test through the tier), or a whole day missing
    Medium  payment effect of S$10,000 or more, or any exclusion that fails the rule, or any unreported incident
    Low     everything else (recorded so that patterns can be seen)
    """
    size = abs(effect)
    if size >= materiality["high"] or check == "K1":
        return "High"
    if size >= materiality["medium"] or check in ("X1", "X2", "X3", "R1", "K2"):
        return "Medium"
    return "Low"
