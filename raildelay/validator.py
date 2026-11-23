"""Independent recomputation from the raw logs: delay incidents, durations, train-km and the reliability measure.

This module sees only what a regulator would be given: the train-movement log, the fault log and the line
geometry. It never reads the operator's submission or the generator's ground truth.

Measurement rule (ASSUMPTION; public sources do not give one, see fact F31): a train is late at a station when it
departs 60 seconds or more behind schedule. Consecutive late trains in one direction on one day form one
incident. Its duration is the largest departure lateness in that run, its location and start are the first
station and scheduled departure at which the first train of the run became late.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import params as P

N_STOPS = 12
LOG_COLUMNS = ["service_date", "trip_id", "train_id", "trip_type", "direction", "status", "stop_seq", "station",
               "sched_arr_s", "sched_dep_s", "act_arr_s", "act_dep_s"]


def to_arrays(log: pd.DataFrame) -> dict:
    """Pivot the flat log to one row per trip. Raises if any trip lacks a station row or has a duplicate."""
    missing = [c for c in LOG_COLUMNS if c not in log.columns]
    if missing:
        raise ValueError(f"movement log lacks columns: {missing}")
    code, uniq = pd.factorize(log["trip_id"])
    stop = log["stop_seq"].to_numpy()
    order = np.lexsort((stop, code))
    n = len(uniq)
    if len(log) != n * N_STOPS or not (stop[order].reshape(n, N_STOPS) == np.arange(1, N_STOPS + 1)).all():
        raise ValueError("movement log is incomplete: every trip needs exactly one row per station")

    def col(name: str) -> np.ndarray:
        return log[name].to_numpy()[order].reshape(n, N_STOPS)

    a = {"trip_id": col("trip_id")[:, 0], "service_date": col("service_date")[:, 0],
         "direction": col("direction")[:, 0], "train_id": col("train_id")[:, 0], "trip_type": col("trip_type")[:, 0],
         "status": col("status")[:, 0], "station": col("station"),
         "sched_arr": col("sched_arr_s").astype(np.int64), "sched_dep": col("sched_dep_s").astype(np.int64),
         "act_arr": col("act_arr_s").astype(np.int64), "act_dep": col("act_dep_s").astype(np.int64)}
    seq = np.lexsort((a["trip_id"], a["sched_dep"][:, 0], a["direction"], a["service_date"]))
    return {k: v[seq] for k, v in a.items()}


def departure_lateness(a: dict) -> np.ndarray:
    """Seconds late at each of the 11 departure stations; NaN where no departure was logged."""
    dep, sched = a["act_dep"][:, :-1], a["sched_dep"][:, :-1]
    return np.where((dep >= 0) & (sched >= 0), dep - sched, np.nan)


def detect_incidents(a: dict, onset_s: int = P.ONSET_S) -> pd.DataFrame:
    late = departure_lateness(a)
    running = np.flatnonzero((a["status"] == "RUN") & ~np.isnan(late).all(axis=1))
    late_run = late[running]
    worst = np.nanmax(late_run, axis=1)
    group = pd.factorize(pd.Series(a["service_date"][running]) + "|" + pd.Series(a["direction"][running]))[0]
    flagged = worst >= onset_s
    prev_same = np.r_[False, (group[1:] == group[:-1]) & flagged[:-1]]
    starts = np.flatnonzero(flagged & ~prev_same)
    rows = []
    for s in starts:
        e = s
        while e + 1 < len(running) and flagged[e + 1] and group[e + 1] == group[s]:
            e += 1
        first = running[s]
        stop = int(np.flatnonzero(late_run[s] >= onset_s)[0])
        rows.append({"service_date": a["service_date"][first], "direction": a["direction"][first],
                     "station": a["station"][first, stop], "start_s": int(a["sched_dep"][first, stop]),
                     "duration_s": int(np.nanmax(late_run[s:e + 1])), "n_trains": int(e - s + 1),
                     "trip_id": a["trip_id"][first], "train_id": a["train_id"][first]})
    out = pd.DataFrame(rows, columns=["service_date", "direction", "station", "start_s", "duration_s", "n_trains",
                                      "trip_id", "train_id"])
    out = out.sort_values(["service_date", "start_s", "direction"], kind="stable").reset_index(drop=True)
    out.insert(0, "det_id", [f"D{i + 1:04d}" for i in range(len(out))])
    return out


def daily_service(a: dict, geometry: pd.DataFrame) -> pd.DataFrame:
    """Per day: revenue trips run, revenue train-km actually run, scheduled train-km and trips on time.

    Train-km are added up segment by segment from logged departures and arrivals, so a withdrawn trip adds nothing
    and a non-revenue trip is left out.
    """
    metres = {}
    for g in geometry.itertuples():
        metres[(g.from_station, g.to_station)] = metres[(g.to_station, g.from_station)] = g.metres
    seg = np.vectorize(lambda x, y: metres[(x, y)])(a["station"][:, :-1], a["station"][:, 1:])
    done = (a["act_dep"][:, :-1] >= 0) & (a["act_arr"][:, 1:] >= 0)
    revenue = a["trip_type"] == "REV"
    km_run = np.where(revenue, (seg * done).sum(axis=1) / 1000.0, 0.0)
    km_sched = np.where(revenue, seg.sum(axis=1) / 1000.0, 0.0)
    completed = revenue & done.all(axis=1)
    on_time = completed & (a["act_arr"][:, -1] - a["sched_arr"][:, -1] <= 120)
    df = pd.DataFrame({"service_date": a["service_date"], "revenue_trips_scheduled": revenue.astype(int),
                       "revenue_trips": completed.astype(int), "revenue_train_km": km_run,
                       "scheduled_train_km": km_sched, "trips_on_time": on_time.astype(int)})
    return df.groupby("service_date", as_index=False).sum()


def link_faults(incidents: pd.DataFrame, fault_log: pd.DataFrame, stations: list[str]) -> pd.DataFrame:
    """Attach the fault-log evidence around each incident: same day and direction, same or neighbouring station,
    logged from two minutes before to five minutes after the first late departure."""
    pos = {s: i for i, s in enumerate(stations)}
    by_key = {k: g for k, g in fault_log.groupby(["service_date", "direction"])}
    cols = {"linked_event": [], "linked_sub": [], "linked_code": [], "linked_asset": [], "equipment_in_window": [],
            "external_in_window": []}
    for inc in incidents.itertuples():
        g = by_key.get((inc.service_date, inc.direction))
        best = None
        equipment = external = False
        if g is not None:
            w = g[(g["logged_s"] >= inc.start_s - P.LINK_BEFORE_S) & (g["logged_s"] <= inc.start_s + P.LINK_AFTER_S)]
            dist = (w["station"].map(pos) - pos[inc.station]).abs()
            w = w[dist <= 1].assign(dist=dist[dist <= 1], gap=lambda d: (d["logged_s"] - inc.start_s).abs())
            if len(w):
                equipment = bool((w["subsystem"] != "EXT").any())
                external = bool((w["subsystem"] == "EXT").any())
                best = w.sort_values(["dist", "gap", "event_id"]).iloc[0]
        cols["linked_event"].append("" if best is None else best["event_id"])
        cols["linked_sub"].append("" if best is None else best["subsystem"])
        cols["linked_code"].append("" if best is None else best["fault_code"])
        cols["linked_asset"].append("" if best is None else best["asset_id"])
        cols["equipment_in_window"].append(equipment)
        cols["external_in_window"].append(external)
    return incidents.assign(**cols)


def validate(log: pd.DataFrame, fault_log: pd.DataFrame, geometry: pd.DataFrame) -> dict:
    a = to_arrays(log)
    stations = list(geometry["from_station"]) + [geometry["to_station"].iat[-1]]
    incidents = link_faults(detect_incidents(a), fault_log, stations)
    daily = daily_service(a, geometry)
    return {"incidents": incidents, "daily": daily}


def service_indicators(daily: pd.DataFrame) -> dict:
    """Train Service Delivery and Train Punctuality as defined in the published report (facts F06, F07)."""
    return {"train_service_delivery": float(daily["revenue_train_km"].sum() / daily["scheduled_train_km"].sum()),
            "train_punctuality": float(daily["trips_on_time"].sum() / daily["revenue_trips"].sum()),
            "revenue_train_km": float(daily["revenue_train_km"].sum()),
            "scheduled_train_km": float(daily["scheduled_train_km"].sum())}
