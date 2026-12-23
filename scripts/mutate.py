"""Plant bugs one at a time in the validator, reconciliation, sampling, payment and workbook code and check that
the test suite notices each one.

Usage: python scripts/mutate.py --record first|final|ci [--require-all]
Golden tests (committed results against a fresh run) are excluded, so a kill has to come from a behavioural test
with a hand-worked expectation. Each file is restored after its mutant has run, and again on exit. Results go to
results/mutation.json under the given key. Mutants judged equivalent (no input can tell them apart) are listed
in EQUIVALENT with the reason and are not counted as survivors.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "mutation.json"
PYTEST = [sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "-m", "not golden",
          "tests/test_validator.py", "tests/test_reconcile.py", "tests/test_sampling_analysis.py",
          "tests/test_end_to_end.py"]
VAL, REC, PAY, SAM, WB = ("raildelay/validator.py", "raildelay/reconcile.py", "raildelay/payment.py",
                          "raildelay/sampling.py", "raildelay/workbook.py")

MUTANTS = [
    # --- validator: incident detection ---
    (VAL, "flagged = worst >= onset_s", "flagged = worst > onset_s"),
    (VAL, "prev_same = np.r_[False, (group[1:] == group[:-1]) & flagged[:-1]]", "prev_same = np.r_[False, flagged[:-1]]"),
    (VAL, "while e + 1 < len(running) and flagged[e + 1] and group[e + 1] == group[s]:",
     "while e + 1 < len(running) and flagged[e + 1]:"),
    (VAL, "stop = int(np.flatnonzero(late_run[s] >= onset_s)[0])", "stop = int(np.nanargmax(late_run[s]))"),
    (VAL, '"duration_s": int(np.nanmax(late_run[s:e + 1]))', '"duration_s": int(np.nanmax(late_run[s]))'),
    (VAL, '"n_trains": int(e - s + 1)', '"n_trains": int(e - s)'),
    (VAL, 'running = np.flatnonzero((a["status"] == "RUN") & ~np.isnan(late).all(axis=1))',
     "running = np.arange(len(late))"),
    (VAL, 'seq = np.lexsort((a["trip_id"], a["sched_dep"][:, 0], a["direction"], a["service_date"]))',
     'seq = np.lexsort((a["trip_id"], a["direction"], a["service_date"]))'),
    # --- validator: train-km and service indicators ---
    (VAL, 'done = (a["act_dep"][:, :-1] >= 0) & (a["act_arr"][:, 1:] >= 0)', 'done = (a["act_dep"][:, :-1] >= 0)'),
    (VAL, "km_run = np.where(revenue, (seg * done).sum(axis=1) / 1000.0, 0.0)", "km_run = (seg * done).sum(axis=1) / 1000.0"),
    (VAL, "completed = revenue & done.all(axis=1)", "completed = revenue"),
    (VAL, 'on_time = completed & (a["act_arr"][:, -1] - a["sched_arr"][:, -1] <= 120)',
     'on_time = completed & (a["act_arr"][:, -1] - a["sched_arr"][:, -1] < 120)'),
    (VAL, '{"train_service_delivery": float(daily["revenue_train_km"].sum() / daily["scheduled_train_km"].sum()),',
     '{"train_service_delivery": float(daily["scheduled_train_km"].sum() / daily["revenue_train_km"].sum()),'),
    # --- validator: fault-log evidence ---
    (VAL, '(g["logged_s"] >= inc.start_s - P.LINK_BEFORE_S)', '(g["logged_s"] >= inc.start_s)'),
    (VAL, '(g["logged_s"] <= inc.start_s + P.LINK_AFTER_S)', '(g["logged_s"] < inc.start_s + P.LINK_AFTER_S)'),
    (VAL, "w = w[dist <= 1].assign(dist=dist[dist <= 1]", "w = w[dist <= 2].assign(dist=dist[dist <= 2]"),
    (VAL, 'best = w.sort_values(["dist", "gap", "event_id"]).iloc[0]', 'best = w.sort_values(["gap", "dist", "event_id"]).iloc[0]'),
    (VAL, 'equipment = bool((w["subsystem"] != "EXT").any())', "equipment = False"),
    # --- reconciliation: bands, durations, exclusions ---
    (REC, "if duration_s <= P.COUNT_OVER_S:", "if duration_s < P.COUNT_OVER_S:"),
    (REC, "if duration_s < P.REGISTER_MIN_S:", "if duration_s <= P.REGISTER_MIN_S:"),
    (REC, "elif abs(sub_d - rec_d) > P.DURATION_TOL_S:", "elif abs(sub_d - rec_d) >= P.DURATION_TOL_S:"),
    (REC, "adopted = rec_d if flags else sub_d", "adopted = sub_d"),
    (REC, 'valid = bool(d["external_in_window"]) and not bool(d["equipment_in_window"])', 'valid = bool(d["external_in_window"])'),
    (REC, 'elif not d["external_in_window"]:', 'elif d["external_in_window"]:'),
    (REC, "rec_c, rec_m = _contribution(adopted, claimed and valid)", "rec_c, rec_m = _contribution(adopted, claimed)"),
    (REC, "sub_c, sub_m = _contribution(sub_d, claimed)", "sub_c, sub_m = _contribution(sub_d, False)"),
    (REC, "return int(duration_s > P.COUNT_OVER_S), (duration_s / 60.0 if duration_s >= P.REGISTER_MIN_S else 0.0)",
     "return int(duration_s >= P.COUNT_OVER_S), (duration_s / 60.0 if duration_s >= P.REGISTER_MIN_S else 0.0)"),
    (REC, "return int(duration_s > P.COUNT_OVER_S), (duration_s / 60.0 if duration_s >= P.REGISTER_MIN_S else 0.0)",
     "return int(duration_s > P.COUNT_OVER_S), (duration_s / 60.0 if duration_s > P.REGISTER_MIN_S else 0.0)"),
    (REC, 'if i in matched_i or d["duration_s"] < P.REGISTER_MIN_S:', "if i in matched_i:"),
    (REC, 'excluded = bool(d["external_in_window"]) and not bool(d["equipment_in_window"])', "excluded = False"),
    (REC, 'if not any(f.startswith("X") for f in flags) and d["linked_sub"] and s["cause"] != d["linked_sub"]:',
     'if d["linked_sub"] and s["cause"] != d["linked_sub"]:'),
    # --- reconciliation: matching and notices ---
    (REC, '(pairs["gap"] <= P.MATCH_WINDOW_S)', '(pairs["gap"] < P.MATCH_WINDOW_S)'),
    (REC, '(pairs["dist"] <= 1)', '(pairs["dist"] <= 3)'),
    (REC, '.sort_values(["gap", "dist", "_r", "_i"])', '.sort_values(["_r", "_i"])'),
    (REC, 'w["start_s"] <= start_s <= w["end_s"]', 'w["start_s"] <= start_s < w["end_s"]'),
    (REC, "and lo <= pos[station] <= hi)", "and lo <= pos[station] < hi)"),
    (REC, 'return bool(w["service_date"] == service_date and w["start_s"]', 'return bool(w["start_s"]'),
    (REC, 'PRIORITY = ["R1", "R2", "X1", "X2", "X3", "D2", "D1", "C1",', 'PRIORITY = ["R1", "R2", "D2", "D1", "X1", "X2", "X3", "C1",'),
    # --- reconciliation: train-km, totals, effects, classification ---
    (REC, 'if row["sub_rows"] > 1:', 'if row["sub_rows"] > 2:'),
    (REC, 'return "K3" if abs(row["sub_km"] - row["rec_km"]) > P.KM_TOL else ""', 'return "K3" if abs(row["sub_km"] - row["rec_km"]) >= P.KM_TOL else ""'),
    (REC, 'both["adj_km"] = np.where(both["flag"] != "", both["rec_km"] - both["sub_km"], 0.0)',
     'both["adj_km"] = np.where(both["flag"] != "", both["sub_km"] - both["rec_km"], 0.0)'),
    (REC, 'rec = {"train_km": float(km["sub_km"].sum() + km["adj_km"].sum()),', 'rec = {"train_km": float(km["sub_km"].sum()),'),
    (REC, '"effect_alone": _pay(submitted, km, c, m) - p_sub,', '"effect_alone": _pay(submitted, km, 0, m) - p_sub,'),
    (REC, "p_all - _pay(submitted, all_km - km, all_c - c, all_m - m)})", "p_all - _pay(submitted, all_km - km, all_c, all_m - m)})"),
    (REC, 'if size >= materiality["high"] or check == "K1":', 'if size > materiality["high"] or check == "K1":'),
    (REC, 'check in ("X1", "X2", "X3", "R1", "K2"):', 'check in ("X1", "X2", "X3", "R1"):'),
    # --- payment ---
    (PAY, "return math.inf if delays_over_5min == 0 else train_km / delays_over_5min",
     "return math.inf if delays_over_5min == 0 else train_km / (delays_over_5min + 1)"),
    (PAY, 'if value >= pay["mkbf_full"]:', 'if value > pay["mkbf_full"]:'),
    (PAY, 'if value < pay["mkbf_floor"]:', 'if value <= pay["mkbf_floor"]:'),
    (PAY, 'return (value - pay["mkbf_floor"]) / (pay["mkbf_full"] - pay["mkbf_floor"])', 'return value / pay["mkbf_full"]'),
    (PAY, 'full = pay["rate_per_place_km"] * pay["places_per_train"] * train_km', 'full = pay["rate_per_place_km"] * train_km'),
    (PAY, 'deduction = pay["deduction_per_delay_min"] * delay_minutes', 'deduction = pay["deduction_per_delay_min"] * delays_over_5min'),
    (PAY, '"payment": max(0.0, reliability - deduction)}', '"payment": reliability - deduction}'),
    # --- sampling ---
    (SAM, "return math.comb(population - deviations, sample) / math.comb(population, sample)",
     "return (1 - deviations / population) ** sample"),
    (SAM, "deviations = max(1, math.ceil(tolerable_rate * population))\n    for n", "deviations = max(1, math.floor(tolerable_rate * population))\n    for n"),
    (SAM, "if prob_zero(population, deviations, n) <= 1.0 - confidence + 1e-12:", "if prob_zero(population, deviations, n) <= confidence:"),
    (SAM, "return math.ceil(math.log(1.0 - confidence) / math.log(1.0 - tolerable_rate))",
     "return math.floor(math.log(1.0 - confidence) / math.log(1.0 - tolerable_rate))"),
    (SAM, "for k in range(found + 1))", "for k in range(found))"),
    (SAM, "lo, hi = (mid, hi) if cdf(mid) > 1.0 - confidence else (lo, mid)", "lo, hi = (mid, hi) if cdf(mid) > confidence else (lo, mid)"),
    (SAM, '.max(axis=1) >= P.KEY_ITEM_S) | (reg["primary_flag"] != ""))', '.max(axis=1) > P.KEY_ITEM_S) | (reg["primary_flag"] != ""))'),
    (SAM, '.max(axis=1) >= P.KEY_ITEM_S) | (reg["primary_flag"] != ""))', '.min(axis=1) >= P.KEY_ITEM_S) | (reg["primary_flag"] != ""))'),
    (SAM, '.max(axis=1) >= P.KEY_ITEM_S) | (reg["primary_flag"] != ""))', '.max(axis=1) >= P.KEY_ITEM_S) | (reg["primary_flag"] == "zz"))'),
    (SAM, "k = min(population, max(1, math.ceil(r * population - 1e-9)))", "k = min(population, max(0, math.floor(r * population)))"),
    (SAM, '"sample": sample_size(size, rule["tolerable_rate"], rule["confidence"])})', '"sample": sample_size(size, rule["confidence"], rule["tolerable_rate"])})'),
    # --- workbook formulas (the comparison with Python has to notice) ---
    (WB, "({cell}>{PCELL['count_over_s']})", "({cell}>={PCELL['count_over_s']})"),
    (WB, """f'=IF(AND(M{i}=1,NOT(J{i}),O{i}>{PCELL["count_over_s"]}),1,0)'""", """f'=IF(AND(M{i}=1,O{i}>{PCELL["count_over_s"]}),1,0)'"""),
    (WB, 'IF(B{i}>1,"K2",', 'IF(B{i}>2,"K2",'),
    (WB, 'mo[f"C{i}"] = f"=B{i}+SUMIFS(', 'mo[f"C{i}"] = f"=B{i}-SUMIFS('),
    (WB, "MAX(0,MIN(1,(", "MAX(0,MIN(2,("),
]

# index -> reason. The tier is 0 at exactly the floor either way: the straight line starts at zero there.
# Index 47 survived the first run and was then judged equivalent on inspection.
EQUIVALENT = {
    47: "tier(full) is 1 on both branches: (full - floor) / (full - floor) = 1, so '>=' and '>' agree everywhere",
    48: "tier(floor) is 0 on both branches: (floor - floor) / (full - floor) = 0, so '<' and '<=' agree everywhere",
}


def run_mutant(index: int) -> bool:
    """True if the test suite fails (the mutant is killed)."""
    rel, old, new = MUTANTS[index]
    path = ROOT / rel
    source = path.read_text(encoding="utf-8")
    if source.count(old) != 1:
        raise SystemExit(f"mutant {index}: expected exactly one occurrence in {rel}: {old!r} (found {source.count(old)})")
    try:
        path.write_text(source.replace(old, new), encoding="utf-8", newline="\n")
        proc = subprocess.run(PYTEST, cwd=ROOT, capture_output=True, text=True)
        return proc.returncode != 0
    finally:
        path.write_text(source, encoding="utf-8", newline="\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", required=True, choices=["first", "final", "ci"])
    ap.add_argument("--require-all", action="store_true")
    ap.add_argument("--only", type=int, nargs="*")
    args = ap.parse_args()
    base = subprocess.run(PYTEST, cwd=ROOT, capture_output=True, text=True)
    if base.returncode != 0:
        print(base.stdout[-2000:])
        raise SystemExit("the unmutated suite must pass first")
    indices = args.only if args.only else list(range(len(MUTANTS)))
    survivors = []
    for i in indices:
        if i in EQUIVALENT:
            continue
        killed = run_mutant(i)
        print(f"{i:3d} {'killed  ' if killed else 'SURVIVED'} {MUTANTS[i][0]}: {MUTANTS[i][1][:70]}", flush=True)
        if not killed:
            survivors.append({"index": i, "file": MUTANTS[i][0], "original": MUTANTS[i][1], "mutant": MUTANTS[i][2]})
    if args.only:
        return 1 if survivors else 0
    total = len(MUTANTS) - len(EQUIVALENT)
    record = {"total": total, "killed": total - len(survivors), "survivors": survivors,
              "equivalent": [{"index": i, "file": MUTANTS[i][0], "original": MUTANTS[i][1], "mutant": MUTANTS[i][2],
                              "reason": why} for i, why in EQUIVALENT.items()]}
    if args.record != "ci":
        data = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
        data[args.record] = record
        OUT.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"{record['killed']} of {total} killed; {len(EQUIVALENT)} equivalent")
    return 1 if (args.require_all and survivors) else 0


if __name__ == "__main__":
    sys.exit(main())
