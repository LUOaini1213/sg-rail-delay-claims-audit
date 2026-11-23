"""Sampling arithmetic and delay-cause analysis, with hand-worked expectations."""
from __future__ import annotations

import math

import pandas as pd
import pytest

from raildelay import analysis, sampling


def test_probability_of_a_clean_sample():
    assert sampling.prob_zero(10, 2, 3) == pytest.approx(56 / 120)       # C(8,3) / C(10,3)
    assert sampling.prob_zero(10, 0, 5) == 1.0
    assert sampling.prob_zero(10, 2, 0) == 1.0
    assert sampling.prob_zero(10, 2, 9) == 0.0                           # more sampled than clean items exist
    assert sampling.prob_zero(10, 2, 8) == pytest.approx(1 / 45)
    for bad in ((10, 11, 1), (10, -1, 1), (10, 1, 11), (10, 1, -1)):
        with pytest.raises(ValueError):
            sampling.prob_zero(*bad)


def test_sample_size_is_the_smallest_that_meets_the_confidence():
    n = sampling.sample_size(50, 0.05, 0.95)          # tolerable deviations: ceil(2.5) = 3
    assert n == 31
    assert sampling.prob_zero(50, 3, n) <= 0.05 < sampling.prob_zero(50, 3, n - 1)
    m = sampling.sample_size(74, 0.10, 0.90)          # ceil(7.4) = 8
    assert sampling.prob_zero(74, 8, m) <= 0.10 < sampling.prob_zero(74, 8, m - 1)
    assert sampling.sample_size(0, 0.05, 0.95) == 0
    assert sampling.sample_size(10, 0.01, 0.95) == 10  # one deviation among ten: 95% needs all ten
    assert sampling.sample_size(20, 0.05, 0.95) == 19  # exactly one tolerable deviation: 19/20 = 95%
    assert sampling.sample_size(40, 0.05, 0.50) == 12  # two deviations: (28 x 27)/(40 x 39) = 0.485


def test_large_population_formula_gives_the_textbook_sizes():
    assert sampling.sample_size_large_population(0.05, 0.95) == 59
    assert sampling.sample_size_large_population(0.10, 0.90) == 22
    assert sampling.sample_size_large_population(0.05, 0.90) == 45


def test_upper_limit():
    assert sampling.upper_limit(59, 0, 0.95) == pytest.approx(1 - 0.05 ** (1 / 59), abs=1e-6)
    assert sampling.upper_limit(20, 1, 0.95) == pytest.approx(0.2161, abs=5e-4)
    assert sampling.upper_limit(20, 20, 0.95) == 1.0
    assert sampling.upper_limit(31, 0, 0.90) == pytest.approx(1 - 0.10 ** (1 / 31), abs=1e-6)


def _lines():
    return pd.DataFrame({
        "op_ref": ["A", "B", "C", "D", "E", "F", ""],
        "sub_duration_s": [239, 240, 150, 150, 150, 150, 0],
        "rec_duration_s": [239, 150, 240, 150, 150, 150, 400],
        "primary_flag": ["", "", "", "C1", "", "", "R1"],
        "exclusion_ground": ["", "", "G1", "G1", "G1", "", ""]})


def test_strata_and_plan():
    strata = sampling.stratify(_lines())
    assert strata.to_dict() == {"A": "other", "B": "key", "C": "key", "D": "key", "E": "exclusion", "F": "other"}
    plan = sampling.plan(strata).set_index("stratum")
    assert list(plan.index) == ["key", "exclusion", "other"]
    assert (plan.loc["key", "population"], plan.loc["key", "sample"]) == (3, 3)
    assert (plan.loc["exclusion", "population"], plan.loc["exclusion", "sample"]) == (1, 1)
    assert (plan.loc["other", "population"], plan.loc["other", "sample"]) == (2, 2)
    assert plan.loc["exclusion", "confidence"] == 0.95 and plan.loc["other", "tolerable_rate"] == 0.10
    assert plan.loc["other", "tolerable_deviations"] == 1
    big = pd.Series(["exclusion"] * 50 + ["other"] * 74 + ["key"] * 5)
    plan = sampling.plan(big).set_index("stratum")
    assert plan.loc["exclusion", "sample"] == 31 and plan.loc["exclusion", "tolerable_deviations"] == 3
    assert plan.loc["other", "tolerable_deviations"] == 8 and plan.loc["key", "sample"] == 5
    rules = {"exclusions": {"confidence": 0.5, "tolerable_rate": 0.5}, "other": {"confidence": 0.5, "tolerable_rate": 0.5}}
    assert sampling.plan(big, rules).set_index("stratum").loc["exclusion", "sample"] == 1


def test_miss_table_and_draw():
    table = sampling.miss_table(50, 31)
    assert [r["deviations"] for r in table] == [1, 3, 5, 10]         # ceil(2.5) = 3, as in the sample-size rule
    assert table[0]["prob_miss"] == pytest.approx(19 / 50)
    assert table[1]["prob_miss"] == pytest.approx(math.comb(47, 31) / math.comb(50, 31))
    assert table[1]["prob_miss"] <= 0.05                              # the plan's own promise at the tolerable rate
    assert sampling.miss_table(10, 3, rates=(0.01,))[0]["deviations"] == 1       # never fewer than one
    ids = [f"R{i:02d}" for i in range(30)]
    picked = sampling.draw(ids, 7, seed=5)
    assert len(picked) == 7 == len(set(picked)) and set(picked) <= set(ids) and picked == sorted(picked)
    assert picked == sampling.draw(list(reversed(ids)), 7, seed=5)               # order of the input does not matter
    assert picked != sampling.draw(ids, 7, seed=6)


def _recon(rows):
    cols = ["det_id", "adopted_duration_s", "linked_sub", "sub_cause", "exclusion_ground", "exclusion_valid", "flags",
            "linked_asset", "service_date", "rec_start_s"]
    return pd.DataFrame(rows, columns=cols)


def test_corrected_cause_rules():
    inc = analysis.corrected_incidents(_recon([
        ("D1", 300, "SIG", "RST", "", False, "C1", "PM-1", "2026-01-01", 30000),      # record wins over register
        ("D2", 180, "", "RST", "", False, "", "", "2026-01-02", 30000),               # no record: register cause
        ("D3", 180, "", "EXT", "G1", False, "X2", "", "2026-01-03", 30000),           # unsupported claim: unknown
        ("D4", 180, "", "WRK", "G2", True, "", "", "2026-01-04", 30000),              # valid works exclusion
        ("D5", 119, "SIG", "SIG", "", False, "", "", "2026-01-05", 30000),            # under two minutes: dropped
        ("", 0, "", "SIG", "", False, "R2", "", "2026-01-06", -1),                    # not in the log: dropped
        ("D7", 240, "", "", "", False, "R1", "", "2026-01-07", 30000),                # nothing known
    ]))
    assert list(inc["cause"]) == ["SIG", "RST", "UNKNOWN", "WRK", "UNKNOWN"]
    assert list(inc["minutes"]) == [5.0, 3.0, 3.0, 3.0, 4.0]


def test_pareto_orders_by_minutes_and_accumulates():
    inc = pd.DataFrame({"cause": ["SIG", "SIG", "RST", "EXT", "EXT", "EXT"],
                        "minutes": [10.0, 6.0, 3.0, 2.0, 2.0, 2.0],
                        "adopted_duration_s": [600, 360, 180, 120, 120, 120]})
    p = analysis.pareto(inc)
    assert list(p["cause"]) == ["SIG", "EXT", "RST"]
    assert list(p["incidents"]) == [2, 3, 1] and list(p["over_5min"]) == [2, 0, 0]
    assert list(p["delay_minutes"]) == [16.0, 6.0, 3.0]
    assert list(p["share_of_minutes"]) == pytest.approx([0.64, 0.24, 0.12])
    assert list(p["cumulative_share"]) == pytest.approx([0.64, 0.88, 1.0])
    assert list(p["share_of_incidents"]) == pytest.approx([2 / 6, 3 / 6, 1 / 6])


def test_time_of_day_rate_per_thousand_departures():
    inc = pd.DataFrame({"rec_start_s": [7 * 3600 + 5, 7 * 3600 + 3599, 8 * 3600, 24 * 3600 + 300]})
    sched = pd.Series({5: 100, 7: 400, 8: 500, 23: 50})
    t = analysis.time_of_day(inc, sched).set_index("hour")
    assert list(t.index) == [5, 7, 8, 23]
    assert list(t["incidents"]) == [0, 2, 1, 1]                 # after midnight belongs to the last service hour
    assert list(t["per_1000_departures"]) == pytest.approx([0.0, 5.0, 2.0, 20.0])


def test_repeat_faults_counts_and_thirty_day_window():
    dates = ["2026-01-01", "2026-01-20", "2026-01-30", "2026-01-31", "2026-06-01"]
    inc = pd.DataFrame({"linked_asset": ["PM-1"] * 5 + ["T2"] * 2 + ["", "T3", "T3", "T3"],
                        "service_date": dates + ["2026-02-01", "2026-02-02"] + ["2026-03-01"] * 4,
                        "minutes": [2.0] * 5 + [3.0] * 2 + [9.0, 1.0, 1.0, 1.0],
                        "cause": ["SIG"] * 5 + ["RST"] * 2 + ["EXT", "RST", "RST", "SIG"]})
    r = analysis.repeat_faults(inc)
    assert list(r["asset"]) == ["PM-1", "T3"]                  # T2 has only two incidents; blank assets are ignored
    assert list(r["incidents"]) == [5, 3] and list(r["delay_minutes"]) == [10.0, 3.0]
    # 1 Jan to 30 Jan inclusive is 30 days (three incidents); 31 Jan falls outside that window, and the best
    # window starts on 20 Jan (20, 30 and 31 Jan)
    assert list(r["max_in_window"]) == [3, 3]
    assert list(r["subsystem"]) == ["SIG", "RST"]
    assert list(analysis.repeat_faults(inc, min_incidents=2)["asset"]) == ["PM-1", "T3", "T2"]
    assert analysis.repeat_faults(inc, window_days=31)["max_in_window"].iat[0] == 4
