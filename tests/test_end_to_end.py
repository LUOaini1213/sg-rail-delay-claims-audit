"""The whole SYNTHETIC case: generator invariants, independence of the validator, detection and the workbook."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from raildelay import params as P
from raildelay import payment, reconcile, sampling, submission, synth, validator, workbook

ROOT = Path(__file__).resolve().parent.parent


def test_validator_and_reconciliation_never_import_the_answer_key():
    for name in ("validator.py", "reconcile.py", "payment.py", "sampling.py", "analysis.py", "workbook.py"):
        tree = ast.parse((ROOT / "raildelay" / name).read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                imported |= {a.name for a in node.names} | {node.module or ""}
            if isinstance(node, ast.Import):
                imported |= {a.name for a in node.names}
        assert not imported & {"synth", "submission", "scoring", "pipeline"}, name


def test_timetable_and_log_shape(full):
    w = full["world"]
    assert sum(P.SEG_M) == 20_000 and len(P.STATIONS) == 12
    assert len(w.trips) == 189_810 and w.trips["trip_id"].is_unique
    assert w.trips["day_idx"].nunique() == 365
    run = (w.trips["status"] == "RUN").to_numpy()
    assert (w.act_dep[run, :-1] >= w.sched_dep[run, :-1]).all()                # no early departures
    assert (w.act_arr[run, 1:] <= w.act_dep[run, 1:])[:, :-1].all()            # arrive before leaving
    assert (w.act_dep[~run] == -1).all() and (w.act_arr[~run] == -1).all()
    assert (w.sched_dep[:, -1] == -1).all() and (w.sched_arr[:, 0] == -1).all()
    sample = pd.read_csv(ROOT / "data" / "synthetic" / "movement_log_sample_day.csv")
    assert list(sample.columns) == validator.LOG_COLUMNS
    day = sample["service_date"].iat[0]
    fresh = synth.log_frame(w, int(w.trips.loc[w.trips["service_date"] == day, "day_idx"].iat[0]))
    pd.testing.assert_frame_equal(sample, fresh.reset_index(drop=True), check_dtype=False)


def test_ground_truth_matches_the_design(full):
    truth = full["case"].truth
    by_key = truth.set_index("key")["duration_s"]
    assert by_key["M1"] > P.SEVERE_S and (truth["duration_s"] > P.SEVERE_S).sum() == 1
    assert 300 < by_key["M3"] < 360                    # the rounding error on M3 must cross the five-minute line
    over5 = truth[truth["duration_s"] > P.COUNT_OVER_S]
    assert sorted(over5["key"]) == ["M1", "M3", "M4", "M5", "M6"]
    assert full["case"].truth_claim["delays_over_5min"] == 4       # M6 is validly excluded
    assert (truth["duration_s"] >= P.REGISTER_MIN_S).all()
    assert (full["world"].trips["status"] == "CANCELLED").sum() == 12


def test_submission_adds_up_from_its_own_tables(full):
    case = full["case"]
    monthly, claim = submission.summarise(case.register, case.daily)
    assert claim == case.claim
    assert claim["train_km"] == pytest.approx(case.daily["revenue_train_km"].sum())
    counted = case.register[(case.register["counted_over_5min"] == "Y")]
    assert claim["delays_over_5min"] == len(counted) == 1
    att = case.register[case.register["exclusion_ground"] == ""]
    assert claim["delay_minutes"] == pytest.approx(att["duration_s"].sum() / 60)
    assert len(monthly) == 12
    assert case.daily["service_date"].nunique() == 364 and len(case.daily) == 365      # one missing, one doubled


def test_swapped_causes_do_not_change_the_subsystem_order(full):
    """docs/audit_design.md says so for this run."""
    lines = full["lines"]
    reg = lines[(lines["op_ref"] != "") & (lines["exclusion_ground"] == "")]
    assert (reg["primary_flag"] == "C1").sum() == 6
    fixed = reg["sub_cause"].where(reg["primary_flag"] != "C1", reg["linked_sub"])
    before, after = reg["sub_cause"].value_counts(), fixed.value_counts()
    assert set(before.index) == set(submission.EQUIPMENT) and list(before.index) == list(after.index)
    assert before.is_unique and after.is_unique and before.to_dict() != after.to_dict()


def test_planted_errors_are_all_present_and_disjoint(full):
    planted = full["case"].planted
    counts = planted["error_type"].value_counts().to_dict()
    assert counts["E1_cause_swapped"] == 6 and counts["E2a_excl_equipment_record"] == 4
    assert counts["E2b_excl_no_record"] == 3 and counts["E2c_excl_works_no_notice"] == 2
    assert counts["E2d_excl_source_wrong"] == 3 and counts["E4a_km_duplicate_day"] == 1
    assert counts["E4b_km_non_revenue"] == 1 and counts["E5_missing_day"] == 1
    assert 8 <= counts["E3_rounded_down"] <= 12
    with_truth = planted[planted["truth_id"] != ""]
    assert with_truth["truth_id"].is_unique
    e3 = planted[planted["error_type"] == "E3_rounded_down"]
    assert (e3["reported_duration_s"] % 60 == 0).all() and (e3["reported_duration_s"] < e3["true_duration_s"]).all()


def test_recomputation_from_the_log_alone(full):
    tot, case = full["totals"], full["case"]
    assert tot["submitted"] == case.claim                       # the reconciliation reads the claim correctly
    assert tot["recomputed"]["delays_over_5min"] == case.truth_claim["delays_over_5min"] == 4
    assert tot["recomputed"]["train_km"] == pytest.approx(case.truth_claim["train_km"])
    assert tot["recomputed"]["mkbf"] == pytest.approx(case.truth_claim["train_km"] / 4)
    assert tot["submitted"]["tier"] == 1.0 and 0.8 < tot["recomputed"]["tier"] < 0.95
    # what the data cannot show stays in: the residual is the planted source-data errors plus small rounding
    residual = tot["recomputed"]["payment"] - case.truth_claim["payment"]
    assert 0 < residual < 50_000


def test_detection_against_the_answer_key(full):
    by = full["marks"]["by_type"].set_index("error_type")
    for kind in ("E1_cause_swapped", "E2a_excl_equipment_record", "E2b_excl_no_record", "E2c_excl_works_no_notice",
                 "E4a_km_duplicate_day", "E4b_km_non_revenue", "E5_missing_day", "E5_missing_day_incident"):
        assert by.loc[kind, "detected"] == by.loc[kind, "planted"], kind
    assert by.loc["E2d_excl_source_wrong", "detected"] == 0        # invisible in the data, by construction
    missed = full["marks"]["marks"]
    missed = missed[~missed["detected"] & (missed["error_type"] == "E3_rounded_down")]
    assert (missed["true_effect_minutes"] * 60 <= P.DURATION_TOL_S).all() and (missed["true_effect_count"] == 0).all()
    s = full["marks"]["summary"]
    assert s["planted"] == s["detected"] + s["missed"] + s["flagged_for_other_reason"]
    assert s["detection_rate"] == pytest.approx(s["detected"] / s["planted"])
    assert s["lines_flagged"] == (full["lines"]["primary_flag"] != "").sum() + (full["km"]["flag"] != "").sum()


def test_effects_add_up_only_together(full):
    eff = full["effects"].set_index("check")
    total = full["totals"]["recomputed"]["payment"] - full["totals"]["submitted"]["payment"]
    assert full["effects"].attrs["total_effect"] == pytest.approx(total)
    for check in ("D2", "X1", "R1"):                    # each hides one delay; no single one moves the tier
        assert abs(eff.loc[check, "effect_alone"]) < 50_000 < 1_000_000 < abs(eff.loc[check, "effect_leave_one_out"])
    assert eff.loc["C1", "effect_alone"] == 0 and eff.loc["C1", "effect_leave_one_out"] == 0


def test_planting_nothing_leaves_nothing_to_find():
    from raildelay import pipeline
    clean = pipeline.run(days=60, plant={k: 0 for k in P.PLANT} | {"E4a_km_duplicate_day": 0, "E4b_km_non_revenue": 0,
                                                                  "E5_missing_day": 0})
    assert len(clean["case"].planted) == 0
    assert (clean["km"]["flag"] == "").all()
    flagged = clean["lines"][clean["lines"]["primary_flag"] != ""]
    assert len(flagged) <= 1                           # at most a stray background alarm or boundary case
    assert clean["totals"]["recomputed"]["train_km"] == pytest.approx(clean["totals"]["submitted"]["train_km"])


def test_sampling_plan_on_the_register(full):
    strata = sampling.stratify(full["lines"])
    assert len(strata) == len(full["case"].register)
    plan = sampling.plan(strata).set_index("stratum")
    assert plan["population"].sum() == len(strata)
    hidden = set(full["case"].planted.query("error_type == 'E2d_excl_source_wrong'")["op_ref"])
    assert hidden <= set(strata[strata == "exclusion"].index)    # none is a key item: the data gave no hint


@pytest.fixture(scope="module")
def evaluated(full, tmp_path_factory):
    path = tmp_path_factory.mktemp("wb") / "book.xlsx"
    info = workbook.build(full["lines"], full["km"], path)
    return info, workbook.evaluate(path), path


def test_workbook_formulas_agree_with_python(full, evaluated):
    info, ev, _ = evaluated
    lines, km, tot = full["lines"], full["km"], full["totals"]
    assert info == {"incident_rows": len(lines), "km_rows": 365, "months": 12}
    for i, ln in enumerate(lines.itertuples(), start=2):
        assert ev[("INCIDENTS", f"O{i}")] == ln.adopted_duration_s, ln.line_id
        assert ev[("INCIDENTS", f"P{i}")] == ln.sub_count and ev[("INCIDENTS", f"R{i}")] == ln.rec_count
        assert float(ev[("INCIDENTS", f"Q{i}")]) == pytest.approx(ln.sub_minutes)
        assert float(ev[("INCIDENTS", f"S{i}")]) == pytest.approx(ln.rec_minutes)
        assert float(ev[("INCIDENTS", f"U{i}")]) == pytest.approx(ln.adj_minutes)
        assert ev[("INCIDENTS", f"T{i}")] == ln.adj_count
    for i, k in enumerate(km.itertuples(), start=2):
        got = ev[("DAILYKM", f"G{i}")]
        assert (got or "") == k.flag, k.service_date
        assert float(ev[("DAILYKM", f"H{i}")]) == pytest.approx(k.adj_km)
    names = ["train_km", "delays_over_5min", "delay_minutes", "mkbf", "tier", "full_amount", "reliability_payment",
             "deduction", "payment"]
    for r, name in enumerate(names, start=2):
        for col, side in (("B", "submitted"), ("C", "recomputed")):
            assert float(ev[("PAYMENT", f"{col}{r}")]) == pytest.approx(tot[side][name]), (name, side)
        assert float(ev[("PAYMENT", f"D{r}")]) == pytest.approx(tot["recomputed"][name] - tot["submitted"][name])
    monthly = full["case"].monthly
    for i, m in enumerate(monthly.itertuples(), start=2):
        assert float(ev[("MONTHLY", f"B{i}")]) == pytest.approx(m.revenue_train_km)
        assert float(ev[("MONTHLY", f"D{i}")]) == m.delays_over_5min
        assert float(ev[("MONTHLY", f"F{i}")]) == pytest.approx(m.attributable_delay_min)


def test_workbook_cells_are_live_formulas_and_parameters_match(evaluated):
    from openpyxl import load_workbook
    wb = load_workbook(evaluated[2])
    assert wb.sheetnames == ["Read me", "Parameters", "Incidents", "DailyKm", "Monthly", "Payment"]
    assert all(str(wb["Incidents"].cell(row=5, column=c).value).startswith("=") for c in range(14, 23))
    assert all(str(wb["Payment"].cell(row=r, column=c).value).startswith("=") for r in range(2, 11) for c in (2, 3, 4))
    values = {wb["Parameters"].cell(row=r, column=1).value: wb["Parameters"].cell(row=r, column=2).value
              for r in range(2, len(workbook.PARAMS) + 2)}
    assert values["count_over_s"] == 300 and values["register_min_s"] == 120 and values["severe_s"] == 1800
    assert values["mkbf_floor"] == 500_000 and values["mkbf_full"] == 1_000_000
    assert values["rate_per_place_km"] == 0.003 and values["deduction_per_delay_min"] == 2000
    text = " ".join(str(c.value) for row in wb["Read me"].iter_rows() for c in row)
    assert "SYNTHETIC" in text and "ILLUSTRATIVE" in text and "not an LTA scheme" in text


def test_mkbf_tier_in_the_workbook_handles_zero_delays(full, tmp_path):
    lines = full["lines"].copy()
    lines["sub_duration_s"] = np.minimum(lines["sub_duration_s"], 250)     # nothing over five minutes submitted
    path = tmp_path / "zero.xlsx"
    workbook.build(lines, full["km"], path)
    ev = workbook.evaluate(path)
    assert float(ev[("PAYMENT", "B3")]) == 0 and float(ev[("PAYMENT", "B6")]) == 1.0
    km = float(ev[("PAYMENT", "B2")])
    assert float(ev[("PAYMENT", "B8")]) == pytest.approx(payment.payment(km, 0, 0)["reliability_payment"])


def test_findings_classification_uses_the_larger_effect(full):
    eff = reconcile.effects(full["totals"]["submitted"], full["adjustments"], by="ref").set_index("ref")
    line = full["lines"].set_index("primary_flag").loc["D2", "line_id"]
    worst = max(abs(eff.loc[line, "effect_alone"]), abs(eff.loc[line, "effect_leave_one_out"]))
    assert reconcile.classify("D2", worst) == "High" and reconcile.classify("D2", eff.loc[line, "effect_alone"]) == "Low"
