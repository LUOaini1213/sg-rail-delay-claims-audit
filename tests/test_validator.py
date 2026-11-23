"""Validator tests with hand-worked expectations on tiny logs."""
from __future__ import annotations

import pandas as pd
import pytest

from raildelay import params as P
from raildelay import synth, validator

from .conftest import DAY0, Tiny, fault

GEO = synth.geometry()
# Hand-worked timetable facts: UP trip 010 leaves S01 at 19800 + 9 x 420 = 23580. Run times at 11.5 m/s are
# 139, 165 and 148 s for the first three segments and the dwell is 30 s, so it is due out of S04 at
# 23580 + 139 + 30 + 165 + 30 + 148 + 30 = 24122.
UP10_S04_DEP = 24122


def detect(t: Tiny) -> pd.DataFrame:
    return validator.detect_incidents(validator.to_arrays(t.frame()))


def test_one_run_of_late_trains_is_one_incident_with_the_largest_lateness(tiny):
    tiny.late("20251101-UP-010", 3, 400)
    tiny.late("20251101-UP-011", 3, 250)
    tiny.late("20251101-UP-012", 5, 100)
    tiny.late("20251101-UP-013", 3, 50)            # under the 60 s onset: not part of the run
    inc = detect(tiny)
    assert len(inc) == 1
    row = inc.iloc[0]
    assert (row["duration_s"], row["n_trains"], row["station"], row["direction"]) == (400, 3, "S04", "UP")
    assert row["start_s"] == UP10_S04_DEP
    assert row["trip_id"] == "20251101-UP-010"
    assert row["service_date"] == DAY0


def test_onset_threshold_is_inclusive(tiny):
    tiny.late("20251101-UP-020", 2, 59)
    assert len(detect(tiny)) == 0
    tiny.late("20251101-UP-020", 2, 60)
    inc = detect(tiny)
    assert len(inc) == 1 and inc["duration_s"].iat[0] == 60


def test_first_late_station_sets_place_and_start_even_if_a_later_station_is_worse(tiny):
    tiny.late("20251101-UP-010", 3, 90)
    tiny.late("20251101-UP-010", 6, 200)
    row = detect(tiny).iloc[0]
    assert (row["station"], row["start_s"], row["duration_s"]) == ("S04", UP10_S04_DEP, 200)


def test_an_on_time_train_splits_two_incidents(tiny):
    tiny.late("20251101-UP-010", 3, 300)
    tiny.late("20251101-UP-012", 3, 200)
    inc = detect(tiny)
    assert sorted(inc["duration_s"]) == [200, 300]
    assert list(inc["n_trains"]) == [1, 1]


def test_directions_are_separate():
    t = Tiny()
    t.late("20251101-UP-010", 3, 300)
    t.late("20251101-DN-010", 3, 200)
    inc = detect(t)
    assert len(inc) == 2
    dn = inc[inc["direction"] == "DN"].iloc[0]
    assert dn["station"] == "S09"                    # fourth station of a DN trip, counted from S12


def test_days_are_separate():
    t = Tiny(days=2)
    last, first = "20251101-UP-N02", "20251102-UP-N01"      # last UP train of day one, first of day two
    t.late(last, 2, 150)
    t.late(first, 2, 180)
    inc = detect(t)
    assert len(inc) == 2 and set(inc["service_date"]) == {"2025-11-01", "2025-11-02"}


def test_a_withdrawn_trip_inside_a_run_does_not_split_it(tiny):
    tiny.late("20251101-UP-010", 3, 700)
    tiny.cancel("20251101-UP-011")
    tiny.late("20251101-UP-012", 3, 380)
    inc = detect(tiny)
    assert len(inc) == 1 and inc["n_trains"].iat[0] == 2 and inc["duration_s"].iat[0] == 700


def test_incidents_are_numbered_in_time_order(tiny):
    tiny.late("20251101-DN-030", 1, 100)
    tiny.late("20251101-UP-005", 1, 100)
    inc = detect(tiny)
    assert list(inc["det_id"]) == ["D0001", "D0002"]
    assert list(inc["direction"]) == ["UP", "DN"] and inc["start_s"].is_monotonic_increasing


def test_log_rows_may_arrive_in_any_order(tiny):
    tiny.late("20251101-UP-010", 3, 400)
    shuffled = tiny.frame().sample(frac=1.0, random_state=3)
    inc = validator.detect_incidents(validator.to_arrays(shuffled))
    assert len(inc) == 1 and inc["start_s"].iat[0] == UP10_S04_DEP


def test_incomplete_or_duplicated_log_is_rejected(tiny):
    log = tiny.frame()
    with pytest.raises(ValueError, match="incomplete"):
        validator.to_arrays(log.iloc[1:])
    with pytest.raises(ValueError, match="incomplete"):
        validator.to_arrays(pd.concat([log, log.iloc[[5]]]))
    with pytest.raises(ValueError, match="columns"):
        validator.to_arrays(log.drop(columns="act_dep_s"))


def test_train_km_counts_only_revenue_segments_actually_run():
    t = Tiny()
    base = validator.daily_service(validator.to_arrays(t.frame()), GEO).iloc[0]
    # Saturday: 13 + 180 + 18 = 211 revenue departures from each end, 20.0 km each
    assert base["revenue_trips"] == 422 and base["revenue_trips_scheduled"] == 422
    assert base["revenue_train_km"] == pytest.approx(8440.0)
    assert base["scheduled_train_km"] == pytest.approx(8440.0)

    t.cancel("20251101-UP-050")
    i = t.index["20251101-DN-060"]
    t.w.act_arr[i, 2:] = -1                          # DN trip turned back after its first segment (S12 to S11)
    t.w.act_dep[i, 1:] = -1
    day = validator.daily_service(validator.to_arrays(t.frame()), GEO).iloc[0]
    assert day["revenue_trips"] == 420
    assert day["revenue_train_km"] == pytest.approx(8440.0 - 20.0 - (20.0 - 1.7))
    assert day["scheduled_train_km"] == pytest.approx(8440.0)

    j = t.index["20251101-UP-N01"]                   # a non-revenue move never counts, run or not
    t.w.act_dep[j, :] = -1
    again = validator.daily_service(validator.to_arrays(t.frame()), GEO).iloc[0]
    assert again["revenue_train_km"] == pytest.approx(day["revenue_train_km"])


def test_punctuality_counts_arrivals_up_to_two_minutes_late():
    t = Tiny()
    a, b = t.index["20251101-UP-010"], t.index["20251101-UP-011"]
    t.w.act_arr[a, -1] = t.w.sched_arr[a, -1] + 120
    t.w.act_arr[b, -1] = t.w.sched_arr[b, -1] + 121
    t.cancel("20251101-UP-012")
    daily = validator.daily_service(validator.to_arrays(t.frame()), GEO)
    assert daily["trips_on_time"].iat[0] == 420       # 422 scheduled, one withdrawn, one late
    ind = validator.service_indicators(daily)
    assert ind["train_punctuality"] == pytest.approx(420 / 421)
    assert ind["train_service_delivery"] == pytest.approx((8440.0 - 20.0) / 8440.0)
    assert ind["revenue_train_km"] == pytest.approx(8420.0) and ind["scheduled_train_km"] == pytest.approx(8440.0)


def _incident(start=30000, station="S05", direction="UP"):
    return pd.DataFrame([{"det_id": "D0001", "service_date": DAY0, "direction": direction, "station": station,
                          "start_s": start, "duration_s": 200, "n_trains": 1, "trip_id": "x", "train_id": "T001"}])


def link(faults):
    log = pd.DataFrame(faults, columns=list(fault("x", 0, "S01")))
    return validator.link_faults(_incident(), log, P.STATIONS).iloc[0]


def test_fault_link_window_is_two_minutes_before_to_five_after_inclusive():
    assert link([fault("a", 30000 - 120, "S05")])["linked_event"] == "a"
    assert link([fault("a", 30000 - 121, "S05")])["linked_event"] == ""
    assert link([fault("a", 30000 + 300, "S05")])["linked_event"] == "a"
    assert link([fault("a", 30000 + 301, "S05")])["linked_event"] == ""


def test_fault_link_needs_same_day_direction_and_a_neighbouring_station_at_most():
    assert link([fault("a", 30010, "S06")])["linked_event"] == "a"
    assert link([fault("a", 30010, "S04")])["linked_event"] == "a"
    assert link([fault("a", 30010, "S07")])["linked_event"] == ""
    assert link([fault("a", 30010, "S05", direction="DN")])["linked_event"] == ""
    assert link([fault("a", 30010, "S05", date="2025-11-02")])["linked_event"] == ""
    assert link([])["linked_event"] == ""


def test_fault_link_prefers_the_same_station_then_the_nearest_in_time():
    row = link([fault("near_time_next_station", 30001, "S06", subsystem="RST"),
                fault("same_station", 30200, "S05", subsystem="SIG", asset="PM-9")])
    assert (row["linked_event"], row["linked_sub"], row["linked_asset"], row["linked_code"]) == (
        "same_station", "SIG", "PM-9", "SIG-X")
    row = link([fault("later", 30100, "S05"), fault("sooner", 29950, "S05")])
    assert row["linked_event"] == "sooner"


def test_evidence_flags_report_every_record_in_the_window_not_only_the_linked_one():
    row = link([fault("ext", 30005, "S05", subsystem="EXT"), fault("eq", 30250, "S06", subsystem="PSD")])
    assert row["linked_sub"] == "EXT" and row["equipment_in_window"] and row["external_in_window"]
    row = link([fault("ext", 30005, "S05", subsystem="EXT")])
    assert row["external_in_window"] and not row["equipment_in_window"]
    row = link([fault("eq", 30005, "S05", subsystem="RST")])
    assert row["equipment_in_window"] and not row["external_in_window"]
    row = link([fault("eq", 30005, "S09", subsystem="RST")])
    assert not row["equipment_in_window"] and not row["external_in_window"]


def test_validate_returns_linked_incidents_and_daily_service(tiny):
    tiny.late("20251101-UP-010", 3, 400)
    log = pd.DataFrame([fault("a", UP10_S04_DEP + 5, "S04")])
    out = validator.validate(tiny.frame(), log, GEO)
    assert out["incidents"]["linked_event"].iat[0] == "a"
    assert out["daily"]["revenue_train_km"].iat[0] == pytest.approx(8440.0)


# --- added after the first mutation run (survivors 1, 2, 4, 7 and 8) ---------------------------------------------

def test_neighbours_in_the_sort_order_from_another_direction_or_day_are_not_one_run():
    t = Tiny(days=2)
    t.late("20251101-DN-N02", 2, 150)      # last DN train of day one ...
    t.late("20251101-UP-N01", 2, 180)      # ... is followed in the sorted log by the first UP train of that day
    t.late("20251101-UP-N02", 2, 160)      # last train of day one ...
    t.late("20251102-DN-N01", 2, 200)      # ... is followed by the first train of day two
    inc = detect(t)
    assert sorted(inc["duration_s"]) == [150, 160, 180, 200]
    assert (inc["n_trains"] == 1).all()


def test_duration_is_the_largest_lateness_in_the_run_not_that_of_the_first_train(tiny):
    tiny.late("20251101-UP-010", 3, 100)
    tiny.late("20251101-UP-011", 3, 300)
    row = detect(tiny).iloc[0]
    assert (row["duration_s"], row["n_trains"], row["trip_id"]) == (300, 2, "20251101-UP-010")


def test_trains_are_ordered_by_departure_time_not_by_identifier(tiny):
    tiny.late("20251101-UP-N01", 4, 200)   # empty stock move at 05:10, ahead of the first revenue train
    tiny.late("20251101-UP-001", 4, 150)
    inc = detect(tiny)
    assert len(inc) == 1 and inc["n_trains"].iat[0] == 2 and inc["trip_id"].iat[0] == "20251101-UP-N01"


def test_a_segment_counts_only_when_the_arrival_is_logged_too():
    t = Tiny()
    i = t.index["20251101-UP-030"]
    t.w.act_arr[i, 3:] = -1                # left the third station and was never logged arriving anywhere
    t.w.act_dep[i, 3:] = -1
    day = validator.daily_service(validator.to_arrays(t.frame()), GEO).iloc[0]
    assert day["revenue_train_km"] == pytest.approx(8440.0 - 20.0 + 1.6 + 1.9)
    assert day["revenue_trips"] == 421
