"""Run everything offline and write data/synthetic, results/ and figures/.

Usage: python scripts/run_all.py [--check]
--check rebuilds everything in memory, the 20 other seeds included, and fails if a committed JSON or CSV result
differs (used by CI). A test compares the committed workbook with a fresh one; figures are not compared.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from raildelay import analysis, figures, payment, pipeline, reconcile, sampling, synth, validator, workbook  # noqa: E402
from raildelay import params as P  # noqa: E402

SYN, RES, FIG = ROOT / "data" / "synthetic", ROOT / "results", ROOT / "figures"
ROBUST_SEEDS = 20


def clean(x):
    """JSON-safe copy: numpy scalars to Python, infinities and NaN to None, floats rounded."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, pd.DataFrame):
        return clean(x.to_dict("records"))
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (float, np.floating)):
        return None if (math.isnan(x) or math.isinf(x)) else round(float(x), 6)
    return x


def same(a, b, rel: float = 1e-9) -> bool:
    """Equal up to floating-point noise, so that the check also passes on another platform."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k], rel) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y, rel) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return math.isclose(a, b, rel_tol=rel, abs_tol=1e-6)
    return a == b


def calibration(run: dict) -> dict:
    annual = pd.read_csv(ROOT / "data" / "real" / "mkbf_annual.csv")
    net = pd.read_csv(ROOT / "data" / "real" / "network_annual.csv")
    monthly = pd.read_csv(ROOT / "data" / "real" / "network_monthly.csv")
    net_mkbf = annual[annual["line"] == "MRT"].set_index("year")["mkbf_train_km"]
    implied = {int(r.year): r.mileage_train_km / net_mkbf[r.year] for r in net.itertuples()}
    km12 = int(monthly["mileage_train_km"].sum())
    latest = int(monthly["mkbf_12mma_train_km"].iat[-1])
    lines = annual[annual["line"] != "MRT"]
    truth = run["case"].truth_claim
    ind = validator.service_indicators(run["validation"]["daily"])
    t = run["case"].truth
    over30 = int((t["duration_s"] > P.SEVERE_S).sum())
    over5_all = int((t["duration_s"] > P.COUNT_OVER_S).sum())
    syn_km = truth["train_km"]
    return {
        "real": {
            "network_km_12m_to_oct_2026": km12, "network_mkbf_12m_to_oct_2026": latest,
            "implied_delays_over_5min_12m_to_oct_2026": km12 / latest,
            "implied_delays_over_5min_by_year": implied,
            "delays_over_5min_per_million_km_12m": (km12 / latest) / (km12 / 1e6),
            "delays_over_5min_per_million_km_2025": implied[2025] / (net.set_index("year").loc[2025, "mileage_train_km"] / 1e6),
            "line_year_mkbf_min": int(lines["mkbf_train_km"].min()), "line_year_mkbf_max": int(lines["mkbf_train_km"].max()),
            "delays_over_30min_12m": int(monthly["delays_over_30min"].sum()),
            "delays_over_30min_per_million_km_12m": monthly["delays_over_30min"].sum() / (km12 / 1e6),
            "delays_over_30min_per_million_km_by_year": {int(r.year): r.delays_over_30min / (r.mileage_train_km / 1e6)
                                                         for r in net.itertuples()},
            "tsd_network_annual_range": [0.9978, 0.9995], "tp_network_annual_range": [0.9935, 0.9965],
            "downtown_line_km_2024_implied": 8_130_000,
            "rri_per_train_km_2020": 173e6 / 39_177_000,
        },
        "synthetic": {
            "train_km": syn_km, "share_of_network_km": syn_km / km12,
            "share_of_downtown_line_km": syn_km / 8_130_000,
            "true_delays_over_5min_counted": truth["delays_over_5min"], "true_delays_over_5min_all": over5_all,
            "true_mkbf": truth["mkbf"],
            "true_mkbf_vs_lowest_line_year": truth["mkbf"] / int(lines["mkbf_train_km"].min()),
            "true_mkbf_inside_line_year_range": bool(lines["mkbf_train_km"].min() <= truth["mkbf"] <= lines["mkbf_train_km"].max()),
            "delays_over_5min_counted_per_million_km": truth["delays_over_5min"] / (syn_km / 1e6),
            "delays_over_5min_per_million_km": over5_all / (syn_km / 1e6),
            "delays_over_30min": over30, "delays_over_30min_per_million_km": over30 / (syn_km / 1e6),
            "train_service_delivery": ind["train_service_delivery"], "train_punctuality": ind["train_punctuality"],
            "incidents_2min_or_more": int((t["duration_s"] >= P.REGISTER_MIN_S).sum()),
            "full_amount_per_train_km": P.PAY["rate_per_place_km"] * P.PAY["places_per_train"],
        },
    }


def sampling_demo(run: dict) -> dict:
    lines, case = run["lines"], run["case"]
    strata = sampling.stratify(lines)
    plan = sampling.plan(strata)
    hidden = case.planted[case.planted["error_type"] == "E2d_excl_source_wrong"]["op_ref"].tolist()
    out = {"plan": plan, "register_rows": int(len(strata)), "sampled_total": int(plan["sample"].sum()),
           "large_population_sizes": {
               "95% confidence, 5% tolerable": sampling.sample_size_large_population(0.05, 0.95),
               "90% confidence, 10% tolerable": sampling.sample_size_large_population(0.10, 0.90)},
           "miss_tables": {}, "hidden_errors": []}
    samples = {}
    for row in plan.itertuples():
        ids = strata[strata == row.stratum].index.tolist()
        samples[row.stratum] = ids if row.stratum == "key" else sampling.draw(ids, int(row.sample), P.SEED + 7)
        if row.stratum != "key":
            out["miss_tables"][row.stratum] = sampling.miss_table(int(row.population), int(row.sample))
    chosen = set().union(*samples.values())
    for name in ("exclusion", "other", "key"):
        ids = set(strata[strata == name].index)
        k = len(ids & set(hidden))
        n = int(plan.loc[plan["stratum"] == name, "sample"].iat[0])
        out["hidden_errors"].append({"stratum": name, "hidden_in_stratum": k, "population": len(ids), "sample": n,
                                     "prob_at_least_one_found": 1 - sampling.prob_zero(len(ids), k, n) if k else None,
                                     "found_in_seeded_sample": len(chosen & ids & set(hidden))})
    out["hidden_total"] = len(hidden)
    out["hidden_found_in_seeded_sample"] = len(chosen & set(hidden))
    ex = plan[plan["stratum"] == "exclusion"].iloc[0]
    out["upper_limit_if_clean"] = {"exclusion": sampling.upper_limit(int(ex["sample"]), 0, ex["confidence"])}
    out["sample_refs"] = {k: v for k, v in samples.items() if k != "key"}
    return out


def analyse(run: dict) -> dict:
    inc = analysis.corrected_incidents(run["lines"])
    trips = run["world"].trips
    rev = trips[trips["trip_type"] == "REV"]
    by_hour = (rev["origin_dep_s"] // 3600).clip(upper=23).value_counts().sort_index()
    par = analysis.pareto(inc)
    tod = analysis.time_of_day(inc, by_hour)
    rep = analysis.repeat_faults(inc)
    peak = tod[tod["hour"].isin([7, 8, 17, 18, 19])]
    off = tod[~tod["hour"].isin([7, 8, 17, 18, 19])]
    return {"pareto": par, "time_of_day": tod, "repeat_faults": rep, "incidents": int(len(inc)),
            "delay_minutes": float(inc["minutes"].sum()),
            "peak_rate_per_1000": float(1000 * peak["incidents"].sum() / peak["scheduled_departures"].sum()),
            "offpeak_rate_per_1000": float(1000 * off["incidents"].sum() / off["scheduled_departures"].sum()),
            "repeat_asset_share_of_incidents": float(rep["incidents"].sum() / len(inc)) if len(inc) else 0.0}


def robustness(n: int = ROBUST_SEEDS) -> dict:
    rows = []
    for i in range(n):
        r = pipeline.run(seed=P.SEED + 1000 + 17 * i)
        s = r["marks"]["summary"]
        rows.append({"seed_offset": 1000 + 17 * i, "planted": s["planted"], "detected": s["detected"],
                     "missed": s["missed"] + s["flagged_for_other_reason"], "false_alarms": s["false_alarms"],
                     "false_alarms_agreeing_with_truth": s["false_alarms_adjustment_agrees_with_truth"],
                     "false_alarm_checks": ";".join(sorted(r["marks"]["alarms"]["check"])),
                     "recomputed_delays_over_5min": r["totals"]["recomputed"]["delays_over_5min"],
                     "true_delays_over_5min": r["case"].truth_claim["delays_over_5min"],
                     "residual_payment_error": r["totals"]["recomputed"]["payment"] - r["case"].truth_claim["payment"]})
    df = pd.DataFrame(rows)
    return {"runs": n, "detection_rate_mean": float((df["detected"] / df["planted"]).mean()),
            "detection_rate_min": float((df["detected"] / df["planted"]).min()),
            "detection_rate_max": float((df["detected"] / df["planted"]).max()),
            "false_alarms_total": int(df["false_alarms"].sum()),
            "false_alarms_agreeing_with_truth_total": int(df["false_alarms_agreeing_with_truth"].sum()),
            "runs_with_a_false_alarm": int((df["false_alarms"] > 0).sum()),
            "runs_with_wrong_over_5min_count": int((df["recomputed_delays_over_5min"] != df["true_delays_over_5min"]).sum()),
            "residual_payment_error_min": float(df["residual_payment_error"].min()),
            "residual_payment_error_max": float(df["residual_payment_error"].max()),
            "rows": df}


def build(with_robustness: bool = True) -> dict:
    run = pipeline.run()
    world, case, lines, km = run["world"], run["case"], run["lines"], run["km"]
    eff = run["effects"]
    eff_line = reconcile.effects(run["totals"]["submitted"], run["adjustments"], by="ref")
    findings = lines[lines["primary_flag"] != ""][["line_id", "op_ref", "det_id", "service_date", "primary_flag",
                                                   "flags", "sub_duration_s", "rec_duration_s", "adj_count",
                                                   "adj_minutes"]].merge(
        eff_line[["ref", "effect_alone", "effect_leave_one_out"]], left_on="line_id", right_on="ref").drop(columns="ref")
    findings["severity"] = [reconcile.classify(c, min(a, b, key=lambda v: -abs(v)))
                            for c, a, b in zip(findings["primary_flag"], findings["effect_alone"],
                                               findings["effect_leave_one_out"])]
    km_eff = eff[eff["check"].str.startswith("K")]
    km_find = [{"check": r.check, "days": int(r.lines), "d_km": r.d_km, "effect_alone": r.effect_alone,
                "effect_leave_one_out": r.effect_leave_one_out,
                "severity": reconcile.classify(r.check, min(r.effect_alone, r.effect_leave_one_out, key=lambda v: -abs(v)))}
               for r in km_eff.itertuples()]
    sev = findings["severity"].value_counts().to_dict()
    for k in km_find:
        sev[k["severity"]] = sev.get(k["severity"], 0) + 1
    marks = run["marks"]
    arrays = np.concatenate([world.sched_dep.ravel(), world.act_dep.ravel(), world.act_arr.ravel()])
    sample_day = int(world.truth.loc[world.truth["key"] == "M1", "day_idx"].iat[0])
    tot = run["totals"]
    out = {
        "validation": {
            "period": {"start": P.PERIOD_START.isoformat(), "days": P.PERIOD_DAYS},
            "log": {"trips": int(len(world.trips)), "station_rows": int(len(world.trips) * 12),
                    "fault_log_rows": int(len(world.fault_log)),
                    "sha256_of_times": hashlib.sha256(arrays.astype("<i8").tobytes()).hexdigest()},
            "register_rows": int(len(case.register)), "incidents_detected_2min_or_more":
                int((run["validation"]["incidents"]["duration_s"] >= P.REGISTER_MIN_S).sum()),
            "reconciliation_lines": int(len(lines)), "lines_with_a_finding": int((lines["primary_flag"] != "").sum()),
            "km_days": int(len(km)), "km_days_with_a_finding": int((km["flag"] != "").sum()),
            "submitted": tot["submitted"], "recomputed": tot["recomputed"], "ground_truth": case.truth_claim,
            "payment_difference": tot["recomputed"]["payment"] - tot["submitted"]["payment"],
            "payment_difference_share": (tot["recomputed"]["payment"] - tot["submitted"]["payment"]) / tot["submitted"]["payment"],
            "residual_vs_ground_truth": tot["recomputed"]["payment"] - case.truth_claim["payment"],
            "effects_by_check": eff, "sum_of_effects_alone": float(eff["effect_alone"].sum()),
            "sum_of_effects_leave_one_out": float(eff["effect_leave_one_out"].sum()),
            "severity_counts": sev, "km_findings": km_find,
            "indicators": validator.service_indicators(run["validation"]["daily"]),
        },
        "detection": {"summary": marks["summary"], "by_type": marks["by_type"], "false_alarms": marks["alarms"],
                      "missed": marks["marks"][~marks["marks"]["detected"]]},
        "calibration": calibration(run),
        "sampling": sampling_demo(run),
        "analysis": analyse(run),
    }
    if with_robustness:
        out["robustness"] = robustness()
    out["_frames"] = {"lines": lines, "km": km, "findings": findings, "run": run, "sample_day": sample_day}
    return out


def tables(fr: dict) -> dict:
    """Every committed CSV result, by path."""
    world, case = fr["run"]["world"], fr["run"]["case"]
    return {
        SYN / "movement_log_sample_day.csv": synth.log_frame(world, fr["sample_day"]),
        SYN / "fault_log.csv": world.fault_log,
        SYN / "planned_works.csv": world.planned_works,
        SYN / "line_geometry.csv": synth.geometry(),
        SYN / "submission" / "incident_register.csv": case.register,
        SYN / "submission" / "daily_train_km.csv": case.daily,
        SYN / "submission" / "monthly_summary.csv": case.monthly.round(4),
        SYN / "answer_key" / "planted_errors.csv": case.planted.round(4),
        SYN / "answer_key" / "ground_truth_incidents.csv": case.truth.drop(columns=["day_idx"]),
        RES / "reconciliation_lines.csv": fr["lines"].round(4),
        RES / "reconciliation_km.csv": fr["km"].round(4),
        RES / "findings.csv": fr["findings"].round(2),
    }


def differing_tables(fr: dict) -> list[str]:
    bad = []
    for path, df in tables(fr).items():
        want = pd.read_csv(path, keep_default_na=False)
        got = pd.read_csv(io.StringIO(df.to_csv(index=False)), keep_default_na=False)
        if not same(got.to_dict("list"), want.to_dict("list")):
            bad.append(path.relative_to(ROOT).as_posix())
    return bad


def write(out: dict) -> None:
    fr = out.pop("_frames")
    run, lines, km = fr["run"], fr["lines"], fr["km"]
    for d in (SYN / "submission", SYN / "answer_key", RES, FIG):
        d.mkdir(parents=True, exist_ok=True)
    kw = {"index": False, "lineterminator": "\n"}
    for path, df in tables(fr).items():
        df.to_csv(path, **kw)
    for name in ("validation", "detection", "calibration", "sampling", "analysis", "robustness"):
        if name in out:
            (RES / f"{name}.json").write_text(json.dumps(clean(out[name]), indent=2) + "\n", encoding="utf-8",
                                         newline="\n")
    wb_path = RES / "rail_claim_reconciliation.xlsx"
    info = workbook.build(lines, km, wb_path)
    ev = workbook.evaluate(wb_path)
    tot = run["totals"]
    cells = {"B2": tot["submitted"]["train_km"], "C2": tot["recomputed"]["train_km"],
             "B3": tot["submitted"]["delays_over_5min"], "C3": tot["recomputed"]["delays_over_5min"],
             "B4": tot["submitted"]["delay_minutes"], "C4": tot["recomputed"]["delay_minutes"],
             "B10": tot["submitted"]["payment"], "C10": tot["recomputed"]["payment"]}
    worst = max(abs(float(ev[("PAYMENT", c)]) - v) for c, v in cells.items())
    info.update({"file": "results/rail_claim_reconciliation.xlsx", "payment_cells_compared": len(cells),
                 "largest_difference": worst, "formula_cells": workbook.formula_cells(wb_path)})
    (RES / "workbook.json").write_text(json.dumps(clean(info), indent=2) + "\n", encoding="utf-8",
                                         newline="\n")
    figures.real_trend(pd.read_csv(ROOT / "data" / "real" / "mkbf_annual.csv"),
                       pd.read_csv(ROOT / "data" / "real" / "network_monthly.csv"), FIG / "real_mkbf_trend.png")
    an = analyse(run)
    figures.pareto(an["pareto"], FIG / "pareto_subsystem.png")
    figures.time_of_day(an["time_of_day"], FIG / "time_of_day.png")
    figures.payment_bridge(run["effects"], tot["submitted"]["payment"], tot["recomputed"]["payment"],
                           reconcile.FINDING_TEXT, FIG / "payment_effects.png")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        out = build()
        bad = differing_tables(out.pop("_frames"))
        for name, value in out.items():
            want = json.loads((RES / f"{name}.json").read_text(encoding="utf-8"))
            got = json.loads(json.dumps(clean(value)))
            if not same(want, got):
                bad.append(name)
        print("results differ: " + ", ".join(bad) if bad else "committed results reproduce")
        return 1 if bad else 0
    write(build())
    print("written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
