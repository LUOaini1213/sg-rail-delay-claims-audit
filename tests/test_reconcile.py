"""Reconciliation and payment-effect tests with hand-worked expectations."""
from __future__ import annotations

import pandas as pd
import pytest

from raildelay import params as P
from raildelay import payment, reconcile

DAY = "2026-01-10"
WORKS = pd.DataFrame([{"notice_ref": "PW-01", "service_date": DAY, "start_s": 20000, "end_s": 30000,
                       "from_station": "S04", "to_station": "S06"}])


def reg(op_ref, start, duration, cause="SIG", ground="", notice="", station="S05", direction="UP", date=DAY):
    return {"op_ref": op_ref, "service_date": date, "start_time": f"{start // 3600:02d}:{start % 3600 // 60:02d}:{start % 60:02d}",
            "station": station, "direction": direction, "train_id": "T001", "duration_s": duration, "cause": cause,
            "exclusion_ground": ground, "notice_ref": notice, "counted_over_5min": "N"}


def det(det_id, start, duration, linked="SIG", equipment=None, external=False, station="S05", direction="UP",
        date=DAY):
    equipment = (linked not in ("", "EXT")) if equipment is None else equipment
    return {"det_id": det_id, "service_date": date, "direction": direction, "station": station, "start_s": start,
            "duration_s": duration, "n_trains": 1, "trip_id": "t", "train_id": "T001",
            "linked_event": "FL1" if linked else "", "linked_sub": linked, "linked_code": "", "linked_asset": "A1",
            "equipment_in_window": equipment, "external_in_window": external or linked == "EXT"}


def run(register_rows, detected_rows):
    register = pd.DataFrame(register_rows, columns=list(reg("x", 0, 0)))
    incidents = pd.DataFrame(detected_rows, columns=list(det("x", 0, 0)))
    lines = reconcile.reconcile_incidents(register, incidents, WORKS, P.STATIONS)
    return lines.set_index(lines["op_ref"].where(lines["op_ref"] != "", lines["det_id"]))


def test_to_seconds_and_bands():
    assert reconcile.to_seconds("07:05:09") == 25509
    assert reconcile.to_seconds("24:10:00") == 87000
    assert [reconcile.band(x) for x in (119, 120, 300, 301, 1800, 1801)] == [0, 1, 1, 2, 2, 3]


def test_duration_checks():
    lines = run([reg("A", 30000, 200), reg("B", 40000, 200), reg("C", 50000, 300), reg("D", 60000, 185)],
                [det("D1", 30000, 230), det("D2", 40000, 215), det("D3", 50000, 306), det("D4", 60000, 201)])
    a, b, c, d = (lines.loc[k] for k in "ABCD")
    assert (a["flags"], a["adopted_duration_s"]) == ("D1", 230)
    assert a["sub_minutes"] == pytest.approx(200 / 60) and a["rec_minutes"] == pytest.approx(230 / 60)
    assert a["adj_minutes"] == pytest.approx(0.5) and a["adj_count"] == 0
    assert (b["flags"], b["adopted_duration_s"]) == ("", 200)      # 15 s apart, same band: operator's figure stands
    assert b["adj_minutes"] == 0 and b["primary_flag"] == ""
    assert (c["flags"], c["adopted_duration_s"]) == ("D2", 306)     # six seconds apart but across the 5-minute line
    assert (c["sub_count"], c["rec_count"], c["adj_count"]) == (0, 1, 1)
    assert d["flags"] == "D1"                                       # 16 s apart
    assert d["sub_duration_s"] == 185 and d["rec_duration_s"] == 201 and d["det_id"] == "D4"


def test_log_shorter_than_register_also_moves_the_figure():
    lines = run([reg("A", 30000, 330), reg("B", 40000, 125)], [det("D1", 30000, 290), det("D2", 40000, 110)])
    a, b = lines.loc["A"], lines.loc["B"]
    assert (a["flags"], a["sub_count"], a["rec_count"], a["adj_count"]) == ("D2", 1, 0, -1)
    assert a["adj_minutes"] == pytest.approx((290 - 330) / 60)
    assert b["flags"] == "D2" and b["rec_minutes"] == 0 and b["adj_minutes"] == pytest.approx(-125 / 60)


def test_exclusion_for_external_cause_needs_an_external_record_and_no_equipment_record():
    lines = run(
        [reg("OK", 30000, 400, "EXT", "G1"), reg("EQ", 40000, 400, "EXT", "G1"), reg("NONE", 50000, 200, "EXT", "G1"),
         reg("BOTH", 60000, 200, "EXT", "G1")],
        [det("D1", 30000, 400, linked="EXT"), det("D2", 40000, 400, linked="PWR"), det("D3", 50000, 200, linked=""),
         det("D4", 60000, 200, linked="EXT", equipment=True)])
    ok, eq, none, both = (lines.loc[k] for k in ("OK", "EQ", "NONE", "BOTH"))
    assert ok["flags"] == "" and bool(ok["exclusion_valid"]) and ok["rec_count"] == 0 and ok["rec_minutes"] == 0
    assert eq["flags"] == "X1" and not eq["exclusion_valid"]
    assert (eq["sub_count"], eq["rec_count"], eq["adj_count"]) == (0, 1, 1)
    assert eq["sub_minutes"] == 0 and eq["adj_minutes"] == pytest.approx(400 / 60)
    assert none["flags"] == "X2" and none["rec_minutes"] == pytest.approx(200 / 60) and none["rec_count"] == 0
    assert both["flags"] == "X1" and not both["exclusion_valid"]
    assert eq["linked_sub"] == "PWR" and eq["linked_event"] == "FL1" and eq["linked_asset"] == "A1"


def test_planned_works_exclusion_needs_a_notice_for_that_day_time_and_place():
    lines = run(
        [reg("OK", 25000, 200, "WRK", "G2", "PW-01"), reg("DATE", 25000, 200, "WRK", "G2", "PW-01", date="2026-01-11"),
         reg("TIME", 30300, 200, "WRK", "G2", "PW-01"), reg("PLACE", 26000, 200, "WRK", "G2", "PW-01", station="S07"),
         reg("NOREF", 27000, 200, "WRK", "G2", "PW-77", direction="DN"), reg("EDGE", 30000, 200, "WRK", "G2", "PW-01", direction="DN")],
        [det("D1", 25000, 200, linked=""), det("D2", 25000, 200, linked="", date="2026-01-11"),
         det("D3", 30300, 200, linked=""), det("D4", 26000, 200, linked="", station="S07"),
         det("D5", 27000, 200, linked="", direction="DN"), det("D6", 30000, 200, linked="", direction="DN")])
    assert lines.loc["OK", "flags"] == "" and bool(lines.loc["OK", "exclusion_valid"])
    assert lines.loc["OK", "rec_minutes"] == 0
    for k in ("DATE", "TIME", "PLACE", "NOREF"):
        assert lines.loc[k, "flags"] == "X3" and not lines.loc[k, "exclusion_valid"]
        assert lines.loc[k, "adj_minutes"] == pytest.approx(200 / 60)
    assert lines.loc["EDGE", "flags"] == ""           # the end of the window is inside it
    assert lines.loc["NOREF", "notice_ref"] == "PW-77" and lines.loc["NOREF", "exclusion_ground"] == "G2"


def test_notice_covers_both_ends_of_the_station_range():
    for station, want in (("S03", False), ("S04", True), ("S06", True), ("S07", False)):
        assert reconcile.notice_covers(WORKS, "PW-01", DAY, 20000, station, P.STATIONS) is want
    assert reconcile.notice_covers(WORKS, "PW-01", DAY, 19999, "S05", P.STATIONS) is False
    backwards = WORKS.assign(from_station="S06", to_station="S04")
    assert reconcile.notice_covers(backwards, "PW-01", DAY, 20000, "S05", P.STATIONS) is True


def test_cause_check_only_when_a_record_is_linked_and_no_exclusion_problem():
    lines = run([reg("A", 30000, 200, "RST"), reg("B", 40000, 200, "RST"), reg("C", 50000, 200, "EXT", "G1")],
                [det("D1", 30000, 200, linked="SIG"), det("D2", 40000, 200, linked=""),
                 det("D3", 50000, 200, linked="SIG")])
    assert lines.loc["A", "flags"] == "C1" and lines.loc["A", "adj_minutes"] == 0
    assert lines.loc["A", "sub_cause"] == "RST"
    assert lines.loc["B", "flags"] == ""
    assert lines.loc["C", "flags"] == "X1"            # the exclusion finding already says the cause is wrong


def test_unmatched_rows_on_either_side():
    lines = run([reg("GHOST", 30000, 400)],
                [det("D1", 50000, 400, linked="TRK"), det("D2", 60000, 119, linked="SIG"),
                 det("D3", 70000, 150, linked="EXT"), det("D4", 80000, 120, linked="")])
    ghost, d1, d3, d4 = lines.loc["GHOST"], lines.loc["D1"], lines.loc["D3"], lines.loc["D4"]
    assert ghost["flags"] == "R2" and (ghost["sub_count"], ghost["rec_count"]) == (1, 0)
    assert ghost["adj_minutes"] == pytest.approx(-400 / 60) and ghost["adopted_duration_s"] == 0
    assert d1["flags"] == "R1" and (d1["rec_count"], d1["adj_count"]) == (1, 1)
    assert d1["rec_minutes"] == pytest.approx(400 / 60) and d1["linked_sub"] == "TRK"
    assert "D2" not in lines.index                    # under two minutes: not a register matter
    assert d3["flags"] == "R1" and d3["rec_minutes"] == 0 and bool(d3["exclusion_valid"])   # external record: provisional
    assert d4["flags"] == "R1" and d4["rec_minutes"] == pytest.approx(2.0)
    assert list(lines["line_id"]) == ["L0001", "L0002", "L0003", "L0004"]
    assert list(lines["service_date"].unique()) == [DAY]


def test_matching_is_one_to_one_nearest_first_within_five_minutes_and_one_station():
    register = pd.DataFrame([reg("A", 30000, 200), reg("B", 30200, 200), reg("FAR", 40301, 200),
                             reg("EDGE", 50300, 200), reg("PLACE", 60000, 200, station="S08"),
                             reg("NEXT", 70000, 200, station="S06"), reg("DIR", 80000, 200, direction="DN")])
    incidents = pd.DataFrame([det("D1", 30190, 200), det("D2", 30010, 200), det("D3", 40000, 200),
                              det("D4", 50000, 200), det("D5", 60000, 200), det("D6", 70000, 200),
                              det("D7", 80000, 200)])
    pairs = {(register["op_ref"].iat[r], incidents["det_id"].iat[i]) for r, i in
             reconcile.match(register, incidents, P.STATIONS)}
    assert pairs == {("A", "D2"), ("B", "D1"), ("EDGE", "D4"), ("NEXT", "D6")}


def test_km_reconciliation_flags_and_adjustments():
    sub = pd.DataFrame({"service_date": ["d1", "d2", "d2", "d3", "d4", "d6"],
                        "revenue_trips": [1] * 6, "revenue_train_km": [100.0, 200.0, 200.0, 300.5, 401.0, 50.0]})
    rec = pd.DataFrame({"service_date": ["d1", "d2", "d3", "d4", "d5"],
                        "revenue_train_km": [100.0, 200.0, 300.0, 400.0, 500.0]})
    km = reconcile.reconcile_km(sub, rec).set_index("service_date")
    assert list(km["flag"]) == ["", "K2", "", "K3", "K1", "K4"]      # d3 differs by exactly the 0.5 km tolerance
    assert list(km["adj_km"]) == [0.0, -200.0, 0.0, -1.0, 500.0, -50.0]
    assert list(km["sub_rows"]) == [1, 2, 1, 1, 0, 1]
    assert km.loc["d2", "sub_km"] == 400.0 and km.loc["d5", "rec_km"] == 500.0


def test_totals_adjustments_and_effects_reconcile():
    lines = run([reg("A", 30000, 300), reg("B", 40000, 400, "EXT", "G1"), reg("C", 50000, 2000)],
                [det("D1", 30000, 320), det("D2", 40000, 400, linked="RST"), det("D3", 50000, 2000)]).reset_index(drop=True)
    km = reconcile.reconcile_km(
        pd.DataFrame({"service_date": ["d1", "d1"], "revenue_trips": [1, 1], "revenue_train_km": [1_500_000.0] * 2}),
        pd.DataFrame({"service_date": ["d1", "d2"], "revenue_train_km": [1_500_000.0, 600_000.0]}))
    tot = reconcile.totals(lines, km)
    # submitted: 3.0m km, one counted delay (C), minutes 300/60 + 2000/60
    assert tot["submitted"]["train_km"] == 3_000_000 and tot["submitted"]["delays_over_5min"] == 1
    assert tot["submitted"]["delay_minutes"] == pytest.approx(5 + 2000 / 60)
    # recomputed: 2.1m km, three counted delays, minutes 320/60 + 400/60 + 2000/60
    assert tot["recomputed"]["train_km"] == 2_100_000 and tot["recomputed"]["delays_over_5min"] == 3
    assert tot["recomputed"]["delay_minutes"] == pytest.approx((320 + 400 + 2000) / 60)
    assert tot["recomputed"]["mkbf"] == pytest.approx(700_000) and tot["recomputed"]["tier"] == pytest.approx(0.4)

    adj = reconcile.adjustments(lines, km)
    assert sorted(adj["check"]) == ["D2", "K1", "K2", "X1"]
    assert adj["d_km"].sum() == pytest.approx(-900_000) and adj["d_count"].sum() == 2
    eff = reconcile.effects(tot["submitted"], adj).set_index("check")
    p_sub, p_rec = tot["submitted"]["payment"], tot["recomputed"]["payment"]
    assert eff.attrs["total_effect"] == pytest.approx(p_rec - p_sub)
    # D2 alone: 3.0m km over 2 delays is still 1.5m, so only 20 more seconds are deducted
    assert eff.loc["D2", "effect_alone"] == pytest.approx(-2000 * 20 / 60)
    # K2 alone: 1.5m km, one delay, full tier: the base shrinks by 1.5m km x S$3
    assert eff.loc["K2", "effect_alone"] == pytest.approx(-4_500_000)
    # leaving K1 out of an otherwise corrected claim: 1.5m km over 3 delays = 0.5m, tier 0, payment 0
    assert eff.loc["K1", "effect_leave_one_out"] == pytest.approx(p_rec - 0.0)
    # leaving X1 out: 2.1m km over 2 delays = 1.05m, full tier, and 400 s fewer deducted
    without_x1 = payment.payment(2_100_000, 2, (320 + 2000) / 60)["payment"]
    assert eff.loc["X1", "effect_leave_one_out"] == pytest.approx(p_rec - without_x1)
    assert (eff.loc["X1", "lines"], eff.loc["X1", "d_count"]) == (1, 1)
    assert eff.loc["X1", "d_minutes"] == pytest.approx(400 / 60) and eff.loc["K2", "d_km"] == -1_500_000

    by_line = reconcile.effects(tot["submitted"], adj, by="ref")
    assert set(by_line["ref"]) == {lines["line_id"].iat[0], lines["line_id"].iat[1], "d1", "d2"}


def test_primary_flag_priority_and_classification():
    assert reconcile.primary(["C1", "D1"]) == "D1"
    assert reconcile.primary(["D2", "X1"]) == "X1"
    assert reconcile.primary(["D1", "X3", "R1"]) == "R1"
    assert reconcile.primary([]) == ""
    assert reconcile.classify("D1", -99_999) == "Medium" and reconcile.classify("D1", -100_000) == "High"
    assert reconcile.classify("D1", 9_999) == "Low" and reconcile.classify("D1", 10_000) == "Medium"
    assert reconcile.classify("C1", 0) == "Low"
    assert reconcile.classify("K1", 0) == "High"
    for check in ("X1", "X2", "X3", "R1", "K2"):
        assert reconcile.classify(check, 0) == "Medium"
    assert reconcile.classify("K3", 500) == "Low" and reconcile.classify("R2", 0) == "Low"
    assert set(reconcile.FINDING_TEXT) == set(reconcile.PRIORITY)


def test_payment_hand_values():
    p = payment.payment(2_000_000, 2, 100)
    assert p["mkbf"] == 1_000_000 and p["tier"] == 1.0
    assert p["full_amount"] == pytest.approx(6_000_000) and p["reliability_payment"] == pytest.approx(6_000_000)
    assert p["deduction"] == pytest.approx(200_000) and p["payment"] == pytest.approx(5_800_000)
    q = payment.payment(2_250_000, 3, 0)                     # 750,000 train-km: half way up the line
    assert q["tier"] == pytest.approx(0.5) and q["payment"] == pytest.approx(0.5 * 6_750_000)
    assert payment.tier(499_999) == 0.0 and payment.tier(500_000) == 0.0 and payment.tier(1_000_000) == 1.0
    assert payment.tier(625_000) == pytest.approx(0.25) and payment.tier(float("inf")) == 1.0
    none = payment.payment(1_000_000, 0, 10)
    assert none["mkbf"] == float("inf") and none["tier"] == 1.0 and none["payment"] == pytest.approx(3_000_000 - 20_000)
    assert payment.payment(1_000_000, 4, 5000)["payment"] == 0.0     # never negative
    custom = {"rate_per_place_km": 0.01, "places_per_train": 100, "mkbf_floor": 100, "mkbf_full": 200,
              "deduction_per_delay_min": 1}
    assert payment.payment(300, 2, 7, custom)["payment"] == pytest.approx(0.5 * 300 - 7)
    with pytest.raises(ValueError):
        payment.mkbf(-1, 1)
    with pytest.raises(ValueError):
        payment.mkbf(1, -1)


# --- added after the first mutation run (survivor 42) --------------------------------------------------------------

def test_effect_of_one_more_counted_delay_on_its_own():
    submitted = payment.payment(1_500_000, 1, 0)           # MKBF 1.5m: full tier, S$4.5m
    adj = pd.DataFrame([{"ref": "L1", "check": "D2", "d_km": 0.0, "d_count": 1, "d_minutes": 0.0},
                        {"ref": "L2", "check": "C1", "d_km": 0.0, "d_count": 0, "d_minutes": 0.0}])
    eff = reconcile.effects(submitted, adj).set_index("check")
    # two delays: MKBF 750,000, tier 0.5, so half of S$4.5m goes
    assert eff.loc["D2", "effect_alone"] == pytest.approx(-2_250_000)
    assert eff.loc["D2", "effect_leave_one_out"] == pytest.approx(-2_250_000)
    assert eff.loc["C1", "effect_alone"] == 0 and eff.attrs["total_effect"] == pytest.approx(-2_250_000)
