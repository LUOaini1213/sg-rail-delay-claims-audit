"""SYNTHETIC operator submission with planted errors, built from the generator's ground truth.

The planted errors are test material for the validator. They say nothing about how any real operator reports.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import params as P
from . import payment, synth

EQUIPMENT = [c for c in P.CAUSE_MIX if c != "EXT"]
EXPECTED_FLAGS = {
    "E1_cause_swapped": {"C1"},
    "E2a_excl_equipment_record": {"X1"},
    "E2b_excl_no_record": {"X2"},
    "E2c_excl_works_no_notice": {"X3"},
    "E2d_excl_source_wrong": {"X1", "X2"},
    "E3_rounded_down": {"D1", "D2"},
    "E4a_km_duplicate_day": {"K2"},
    "E4b_km_non_revenue": {"K3"},
    "E5_missing_day": {"K1"},
    "E5_missing_day_incident": {"R1"},
}


@dataclass
class Case:
    register: pd.DataFrame
    daily: pd.DataFrame
    monthly: pd.DataFrame
    claim: dict
    planted: pd.DataFrame        # answer key
    truth: pd.DataFrame          # ground truth with the correct treatment of every incident
    truth_claim: dict
    op_to_truth: dict            # register reference -> ground-truth incident (answer key)


def validly_excluded(truth: pd.DataFrame) -> pd.Series:
    """Ground truth: external causes and delays inside a notified planned-works window do not count."""
    return truth["cause"].isin(["EXT", "WRK"])


def build_case(world: synth.World, seed: int = P.SEED + 1, plant: dict | None = None) -> Case:
    """Plant errors, rewrite the fault log where a source-data error is planted, and derive the submission."""
    rng = np.random.default_rng(seed)
    plant = dict(P.PLANT if plant is None else plant)
    truth = world.truth.copy()
    truth["excluded_true"] = validly_excluded(truth)
    minor_eq = truth[(truth["key"] == "") & truth["cause"].isin(EQUIPMENT)]
    pool = list(rng.permutation(minor_eq["truth_id"].to_numpy()))
    chosen: dict[str, str] = {}
    for kind, n in plant.items():
        for _ in range(min(n, len(pool))):
            chosen[pool.pop()] = kind
    by_key = dict(zip(truth["key"], truth["truth_id"]))
    if "M4" in by_key and plant.get("E2a_excl_equipment_record", 0):
        chosen[by_key["M4"]] = "E2a_excl_equipment_record"
    if "M3" in by_key and plant.get("E3_rounded_down", 0):
        chosen[by_key["M3"]] = "E3_rounded_down"
    missing_date = None
    if "M5" in by_key and plant.get("E5_missing_day", 1):
        missing_date = truth.loc[truth["truth_id"] == by_key["M5"], "service_date"].iat[0]

    override = {tid: "NONE" for tid, k in chosen.items() if k == "E2b_excl_no_record"}
    override.update({tid: "EXT" for tid, k in chosen.items() if k == "E2d_excl_source_wrong"})
    world.fault_log = synth.build_fault_log(world, rng, override)

    works = world.planned_works
    rows, planted = [], []
    for t in truth.sort_values(["service_date", "start_s"]).itertuples():
        kind = chosen.get(t.truth_id, "")
        duration = t.duration_s + int(rng.integers(-P.OPERATOR_DURATION_NOISE_S, P.OPERATOR_DURATION_NOISE_S + 1))
        start = t.start_s + int(rng.integers(-P.OPERATOR_START_NOISE_S, P.OPERATOR_START_NOISE_S + 1))
        cause, ground, notice = t.cause, "", ""
        if t.cause == "EXT":
            ground = "G1"
        if t.cause == "WRK":
            ground, notice = "G2", t.notice_ref
        d_count = d_min = 0.0
        if kind == "E1_cause_swapped":
            cause = EQUIPMENT[(EQUIPMENT.index(t.cause) + 1 + int(rng.integers(0, len(EQUIPMENT) - 1))) % len(EQUIPMENT)]
        elif kind in ("E2a_excl_equipment_record", "E2b_excl_no_record", "E2d_excl_source_wrong"):
            duration, cause, ground = t.duration_s, "EXT", "G1"
            d_count, d_min = float(t.duration_s > P.COUNT_OVER_S), t.duration_s / 60.0
        elif kind == "E2c_excl_works_no_notice":
            duration, cause, ground = t.duration_s, "WRK", "G2"
            other = works[works["service_date"] != t.service_date]
            notice = other["notice_ref"].iat[int(rng.integers(len(other)))] if len(other) else "PW-99"
            d_count, d_min = float(t.duration_s > P.COUNT_OVER_S), t.duration_s / 60.0
        elif kind == "E3_rounded_down":
            duration = t.duration_s // 60 * 60
            d_count = float(t.duration_s > P.COUNT_OVER_S and not duration > P.COUNT_OVER_S)
            d_min = (t.duration_s - duration) / 60.0
        on_missing_day = t.service_date == missing_date
        if kind == "E3_rounded_down" and duration == t.duration_s:
            kind = ""                                  # already a whole minute: nothing was changed
        if kind and not on_missing_day:
            planted.append({"error_type": kind, "truth_id": t.truth_id, "service_date": t.service_date,
                            "direction": t.direction, "start_s": t.start_s, "true_duration_s": t.duration_s,
                            "reported_duration_s": duration, "d_count": d_count, "d_minutes": d_min, "d_km": 0.0})
        if on_missing_day:
            excl = bool(t.excluded_true)
            planted.append({"error_type": "E5_missing_day_incident", "truth_id": t.truth_id,
                            "service_date": t.service_date, "direction": t.direction, "start_s": t.start_s,
                            "true_duration_s": t.duration_s, "reported_duration_s": 0,
                            "d_count": float(t.duration_s > P.COUNT_OVER_S and not excl),
                            "d_minutes": 0.0 if excl else t.duration_s / 60.0, "d_km": 0.0})
            continue
        if duration < P.REGISTER_MIN_S:
            continue                                   # honest recording noise took it under the register threshold
        rows.append({"service_date": t.service_date, "start_time": synth.clock(start), "station": t.station,
                     "direction": t.direction, "train_id": t.train_id, "duration_s": int(duration), "cause": cause,
                     "exclusion_ground": ground, "notice_ref": notice, "truth_id": t.truth_id})
    register = pd.DataFrame(rows)
    register.insert(0, "op_ref", [f"OP-{i + 1:04d}" for i in range(len(register))])
    register["counted_over_5min"] = np.where((register["duration_s"] > P.COUNT_OVER_S)
                                             & (register["exclusion_ground"] == ""), "Y", "N")

    daily = synth.operator_daily_km(world)
    line_km = sum(P.SEG_M) / 1000.0
    if missing_date is not None:
        gone = daily[daily["service_date"] == missing_date]
        planted.append({"error_type": "E5_missing_day", "truth_id": "", "service_date": missing_date,
                        "direction": "", "start_s": -1, "true_duration_s": 0, "reported_duration_s": 0,
                        "d_count": 0.0, "d_minutes": 0.0, "d_km": float(gone["revenue_train_km"].sum())})
        daily = daily[daily["service_date"] != missing_date]
    if plant.get("E4b_km_non_revenue", 1):
        month = synth.month_start(6).isoformat()[:7]
        m = daily["service_date"].str.startswith(month)
        n_nr = len(P.NON_REVENUE_DEPARTURES)
        daily.loc[m, "revenue_trips"] += n_nr
        daily.loc[m, "revenue_train_km"] += n_nr * line_km
        if m.any():                                    # one systematic error covering every day of the month
            planted.append({"error_type": "E4b_km_non_revenue", "truth_id": "", "service_date": month,
                            "direction": "", "start_s": -1, "true_duration_s": 0, "reported_duration_s": 0,
                            "d_count": 0.0, "d_minutes": 0.0, "d_km": -n_nr * line_km * int(m.sum())})
    if plant.get("E4a_km_duplicate_day", 1):
        candidates = daily[~daily["service_date"].str.startswith(synth.month_start(6).isoformat()[:7])]
        dup = candidates.iloc[[int(rng.integers(len(candidates)))]]
        daily = pd.concat([daily, dup]).sort_values("service_date", kind="stable")
        planted.append({"error_type": "E4a_km_duplicate_day", "truth_id": "", "service_date": dup["service_date"].iat[0],
                        "direction": "", "start_s": -1, "true_duration_s": 0, "reported_duration_s": 0,
                        "d_count": 0.0, "d_minutes": 0.0, "d_km": -float(dup["revenue_train_km"].iat[0])})
    daily = daily.reset_index(drop=True)
    planted = pd.DataFrame(planted, columns=["error_type", "truth_id", "service_date", "direction", "start_s",
                                             "true_duration_s", "reported_duration_s", "d_count", "d_minutes", "d_km"])
    planted.insert(0, "planted_id", [f"PE{i + 1:03d}" for i in range(len(planted))])
    planted = planted.merge(register[["truth_id", "op_ref"]], on="truth_id", how="left").fillna({"op_ref": ""})

    monthly, claim = summarise(register, daily)
    true_km = float(synth.operator_daily_km(world)["revenue_train_km"].sum())
    att = truth[~truth["excluded_true"]]
    truth_claim = payment.payment(true_km, int((att["duration_s"] > P.COUNT_OVER_S).sum()),
                                  float(att.loc[att["duration_s"] >= P.REGISTER_MIN_S, "duration_s"].sum() / 60.0))
    return Case(register.drop(columns="truth_id"), daily, monthly, claim, planted, truth, truth_claim,
                dict(zip(register["op_ref"], register["truth_id"])))


def summarise(register: pd.DataFrame, daily: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The operator's own monthly summary and claim, added up from its register and daily table."""
    reg = register.assign(month=register["service_date"].str[:7], att=register["exclusion_ground"] == "")
    km = daily.assign(month=daily["service_date"].str[:7]).groupby("month")["revenue_train_km"].sum()
    count = reg[reg["att"] & (reg["duration_s"] > P.COUNT_OVER_S)].groupby("month").size()
    minutes = (reg[reg["att"]].groupby("month")["duration_s"].sum() / 60.0)
    monthly = pd.DataFrame({"revenue_train_km": km, "delays_over_5min": count, "attributable_delay_min": minutes})
    monthly = monthly.fillna(0.0).reset_index()
    monthly["delays_over_5min"] = monthly["delays_over_5min"].astype(int)
    claim = payment.payment(float(monthly["revenue_train_km"].sum()), int(monthly["delays_over_5min"].sum()),
                            float(monthly["attributable_delay_min"].sum()))
    return monthly, claim
