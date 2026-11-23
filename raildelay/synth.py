"""SYNTHETIC train-movement log, fault log and ground-truth incident list for one stylised line.

Nothing here is real operating data. The generator keeps its own books (which incident touched which train), so
the ground truth does not depend on the validator's inference from the log.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import params as P

N_STOPS = len(P.STATIONS)


def month_start(offset: int) -> dt.date:
    y, m = P.PERIOD_START.year, P.PERIOD_START.month + offset
    return dt.date(y + (m - 1) // 12, (m - 1) % 12 + 1, 1)


def clock(seconds: int) -> str:
    seconds = int(seconds)
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def stop_offsets(direction: str) -> tuple[np.ndarray, np.ndarray]:
    """Scheduled arrival and departure offsets (s) from the origin departure, in travel order."""
    seg = P.SEG_M if direction == "UP" else P.SEG_M[::-1]
    arr, dep = np.full(N_STOPS, -1, dtype=np.int64), np.zeros(N_STOPS, dtype=np.int64)
    for j, metres in enumerate(seg):
        arr[j + 1] = dep[j] + int(round(metres / P.RUN_SPEED_MPS))
        dep[j + 1] = arr[j + 1] + P.DWELL_S
    return arr, dep


def station_at(direction: str, stop: int) -> str:
    return P.STATIONS[stop] if direction == "UP" else P.STATIONS[N_STOPS - 1 - stop]


def stop_of(direction: str, station: str) -> int:
    i = P.STATIONS.index(station)
    return i if direction == "UP" else N_STOPS - 1 - i


def departures(day: dt.date) -> list[int]:
    bands = P.WEEKDAY_BANDS if day.weekday() < 5 else P.WEEKEND_BANDS
    return [t for a, b, h in bands for t in range(a, b, h)]


@dataclass
class World:
    trips: pd.DataFrame          # one row per trip, sorted by day, direction, origin departure
    sched_arr: np.ndarray        # (trips, 12) seconds after midnight of the service day; -1 = none
    sched_dep: np.ndarray
    act_arr: np.ndarray
    act_dep: np.ndarray
    fault_log: pd.DataFrame
    planned_works: pd.DataFrame
    truth: pd.DataFrame          # ground-truth incidents (answer key; never shown to the validator)


def build_timetable(days: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rows = []
    for d in range(days):
        day = P.PERIOD_START + dt.timedelta(days=d)
        for direction in ("UP", "DN"):
            deps = [(t, "REV") for t in departures(day)]
            deps += [(t, "NR") for t, dr in P.NON_REVENUE_DEPARTURES if dr == direction]
            n_rev = n_nr = 0
            for t, kind in sorted(deps):
                if kind == "REV":
                    n_rev += 1
                    tid = f"{day:%Y%m%d}-{direction}-{n_rev:03d}"
                    train = f"T{(n_rev + (0 if direction == 'UP' else P.FLEET // 2)) % P.FLEET + 1:03d}"
                else:
                    n_nr += 1
                    tid = f"{day:%Y%m%d}-{direction}-N{n_nr:02d}"
                    train = f"T{(d + n_nr) % P.FLEET + 1:03d}"
                rows.append((tid, day.isoformat(), d, direction, kind, train, t))
    trips = pd.DataFrame(rows, columns=["trip_id", "service_date", "day_idx", "direction", "trip_type", "train_id",
                                        "origin_dep_s"])
    trips["status"] = "RUN"
    sched_arr = np.empty((len(trips), N_STOPS), dtype=np.int64)
    sched_dep = np.empty_like(sched_arr)
    for direction in ("UP", "DN"):
        arr, dep = stop_offsets(direction)
        m = (trips["direction"] == direction).to_numpy()
        o = trips.loc[m, "origin_dep_s"].to_numpy()[:, None]
        sched_arr[m] = np.where(arr >= 0, o + arr, -1)
        sched_dep[m] = o + dep
    sched_dep[:, -1] = -1
    return trips, sched_arr, sched_dep


def _draw_incidents(rng: np.random.Generator, trips: pd.DataFrame, sched_dep: np.ndarray, days: int) -> list[dict]:
    """Decide where and when incidents happen. Returns specs in chronological order of creation."""
    specs: list[dict] = []
    rev = np.flatnonzero((trips["trip_type"] == "REV").to_numpy())
    train = trips["train_id"].to_numpy()
    direction = trips["direction"].to_numpy()

    def first_trip(day_idx: int, dr: str, stop: int, t: int) -> int:
        m = np.flatnonzero((trips["day_idx"].to_numpy() == day_idx) & (direction == dr)
                           & (trips["trip_type"].to_numpy() == "REV") & (sched_dep[:, stop] >= t))
        return int(m[0])

    for key, moff, dom, dr, station, t, hold, cause, code in P.MAJOR:
        day_idx = (month_start(moff) + dt.timedelta(days=dom - 1) - P.PERIOD_START).days
        if day_idx >= days:
            continue
        stop = stop_of(dr, station)
        specs.append({"key": key, "trip": first_trip(day_idx, dr, stop, t), "stop": stop, "hold": hold,
                      "cause": cause, "code": code})
    for notice, dr, station, t, hold in P.WORKS_INCIDENTS:
        moff, dom = next((w[1], w[2]) for w in P.PLANNED_WORKS if w[0] == notice)
        day_idx = (month_start(moff) + dt.timedelta(days=dom - 1) - P.PERIOD_START).days
        if day_idx >= days:
            continue
        stop = stop_of(dr, station)
        specs.append({"key": notice, "trip": first_trip(day_idx, dr, stop, t), "stop": stop, "hold": hold,
                      "cause": "WRK", "code": "OPS-TSR", "notice": notice})
    causes = list(P.CAUSE_MIX)
    n_minor = int(round(P.N_MINOR * days / P.PERIOD_DAYS))
    bad_train_trips = rev[train[rev] == P.BAD_TRAIN[0]]
    for _ in range(n_minor):
        cause = causes[rng.choice(len(causes), p=list(P.CAUSE_MIX.values()))]
        trip = int(rng.choice(rev))
        stop = int(rng.integers(0, N_STOPS - 1))
        code = P.FAULT_CODES[cause][rng.integers(len(P.FAULT_CODES[cause]))]
        if cause == "RST" and rng.random() < P.BAD_TRAIN[1]:
            trip, code = int(rng.choice(bad_train_trips)), "RST-DR"
        if cause == "SIG" and rng.random() < P.BAD_POINT_MACHINE[2]:
            stop, code = stop_of(direction[trip], P.BAD_POINT_MACHINE[0]), "SIG-PM"
            stop = min(stop, N_STOPS - 2)
        hold = int(min(P.MINOR_HOLD_BASE_S + rng.exponential(P.MINOR_HOLD_MEAN_S), P.MINOR_HOLD_CAP_S))
        specs.append({"key": "", "trip": trip, "stop": stop, "hold": hold, "cause": cause, "code": code})
    return specs


def _asset(cause: str, code: str, station: str, direction: str, train: str, rng: np.random.Generator) -> str:
    if code == "SIG-PM":
        if station == P.BAD_POINT_MACHINE[0]:
            return P.BAD_POINT_MACHINE[1]
        return f"PM-{station}-{rng.integers(1, 3)}"
    if code == "SIG-TC":
        return f"TC-{station}-{direction}"
    if cause in ("RST",) or code == "SIG-OB":
        return train
    if cause == "PWR":
        return f"SS-{(int(station[1:]) + 2) // 3}"
    if cause == "TRK":
        return f"TRK-{station}-{direction}"
    if cause == "PSD":
        return f"PSD-{station}-{direction}"
    return ""


def generate(days: int = P.PERIOD_DAYS, seed: int = P.SEED) -> World:
    rng = np.random.default_rng(seed)
    trips, sched_arr, sched_dep = build_timetable(days)
    n = len(trips)
    n_dep = N_STOPS - 1
    jitter = np.minimum(np.abs(rng.normal(0.0, P.JITTER_SD_S, (n, n_dep))), P.JITTER_CAP_S).round()
    late_inc = np.zeros((n, n_dep))
    member = np.full((n, n_dep), -1, dtype=np.int64)
    status = np.array(["RUN"] * n, dtype=object)
    specs = _draw_incidents(rng, trips, sched_dep, days)
    day_idx = trips["day_idx"].to_numpy()
    direction = trips["direction"].to_numpy()

    # withdraw trips first so that knock-on delays skip them
    for k, s in enumerate(specs):
        same, opposite = P.MAJOR_CANCEL.get(s["key"], (0, 0))
        i0 = s["trip"]
        for c in range(1, same + 1):
            if i0 + c < n and (day_idx[i0 + c], direction[i0 + c]) == (day_idx[i0], direction[i0]):
                status[i0 + c] = "CANCELLED"
        if opposite:
            other = "DN" if direction[i0] == "UP" else "UP"
            cand = np.flatnonzero((day_idx == day_idx[i0]) & (direction == other)
                                  & (sched_dep[:, 0] >= sched_dep[i0, s["stop"]]))
            status[cand[:opposite]] = "CANCELLED"

    for k, s in enumerate(specs):
        cur, j, lat = s["trip"], s["stop"], float(s["hold"])
        key = (day_idx[cur], direction[cur])
        while status[cur] == "CANCELLED" and cur + 1 < n and (day_idx[cur + 1], direction[cur + 1]) == key:
            cur += 1                                    # a withdrawn trip cannot be the first train held
        s["trip"] = cur
        while lat > 0:
            contrib = np.maximum(0.0, lat - P.RECOVERY_PER_STATION_S * np.arange(n_dep - j))
            better = contrib > late_inc[cur, j:]
            late_inc[cur, j:] = np.where(better, contrib, late_inc[cur, j:])
            member[cur, j:][better] = k
            nxt = cur + 1
            while nxt < n and (day_idx[nxt], direction[nxt]) == key and status[nxt] == "CANCELLED":
                nxt += 1
            if nxt >= n or (day_idx[nxt], direction[nxt]) != key:
                break
            lat -= (sched_dep[nxt, j] - sched_dep[cur, j]) - P.MIN_HEADWAY_S
            cur = nxt

    late = late_inc + jitter
    for j in range(1, n_dep):                         # a train cannot make up more than the dwell allows
        late[:, j] = np.maximum(late[:, j], late[:, j - 1] - P.MAX_DWELL_COMPRESSION_S)
    late = late.astype(np.int64)
    run = status == "RUN"
    act_dep = np.full_like(sched_dep, -1)
    act_arr = np.full_like(sched_arr, -1)
    act_dep[run, :n_dep] = sched_dep[run, :n_dep] + late[run]
    act_arr[run, 1:] = sched_arr[run, 1:] + np.maximum(0, late[run] - 4)
    trips = trips.assign(status=status)

    # ground truth and logs
    train = trips["train_id"].to_numpy()
    date = trips["service_date"].to_numpy()
    truth, faults = [], []
    for k, s in enumerate(specs):
        cells = member == k
        if not cells.any():
            continue                                    # fully overtaken by a larger incident: no separate trace
        i0, j = s["trip"], s["stop"]
        station = station_at(direction[i0], j)
        start = int(sched_dep[i0, j])
        asset = _asset(s["cause"], s["code"], station, direction[i0], train[i0], rng)
        truth.append({"truth_id": f"G{k + 1:04d}", "key": s["key"], "service_date": date[i0],
                      "day_idx": int(day_idx[i0]), "direction": direction[i0], "station": station, "start_s": start,
                      "duration_s": int(late[cells].max()), "cause": s["cause"], "fault_code": s["code"],
                      "asset_id": asset, "train_id": train[i0], "trip_id": trips["trip_id"].iat[i0],
                      "notice_ref": s.get("notice", "")})
    truth = pd.DataFrame(truth)
    truth.attrs["specs"] = len(specs)
    works = pd.DataFrame(
        [{"notice_ref": w[0], "service_date": (month_start(w[1]) + dt.timedelta(days=w[2] - 1)).isoformat(),
          "start_s": w[3], "end_s": w[4], "from_station": w[5], "to_station": w[6]} for w in P.PLANNED_WORKS])
    works = works[works["service_date"] <= (P.PERIOD_START + dt.timedelta(days=days - 1)).isoformat()]
    world = World(trips, sched_arr, sched_dep, act_arr, act_dep, pd.DataFrame(), works.reset_index(drop=True), truth)
    world.fault_log = build_fault_log(world, rng)
    return world


def build_fault_log(world: World, rng: np.random.Generator, record_override: dict[str, str] | None = None
                    ) -> pd.DataFrame:
    """Fault and operations log: one entry per incident (unless overridden) plus background alarms.

    record_override maps truth_id to 'NONE' (no entry was ever logged) or 'EXT' (the entry carries an external code
    although the true cause was equipment). The submission builder uses it to plant source-data errors.
    """
    record_override = record_override or {}
    rows = []
    for t in world.truth.itertuples():
        how = record_override.get(t.truth_id, "AS_TRUTH")
        if how == "NONE":
            continue
        sub, code, asset = t.cause, t.fault_code, t.asset_id
        if how == "EXT":
            sub, code, asset = "EXT", "EXT-PAX", ""
        when = t.start_s + int(rng.integers(0, 41))
        rows.append((t.service_date, when, t.station, t.direction, t.train_id, sub, code, asset,
                     when + t.duration_s + int(rng.integers(0, 61))))
    trips = world.trips
    rev = np.flatnonzero(((trips["trip_type"] == "REV") & (trips["status"] == "RUN")).to_numpy())
    equipment = [c for c in P.CAUSE_MIX if c != "EXT"]
    n_bg = int(round(P.N_BACKGROUND_ALARMS * trips["day_idx"].nunique() / P.PERIOD_DAYS))
    for _ in range(n_bg):
        i = int(rng.choice(rev))
        j = int(rng.integers(0, N_STOPS - 1))
        sub = equipment[rng.integers(len(equipment))]
        code = P.FAULT_CODES[sub][rng.integers(len(P.FAULT_CODES[sub]))]
        dr, tr = trips["direction"].iat[i], trips["train_id"].iat[i]
        station = station_at(dr, j)
        when = int(world.sched_dep[i, j]) + int(rng.integers(-20, 21))
        rows.append((trips["service_date"].iat[i], when, station, dr, tr, sub, code,
                     _asset(sub, code, station, dr, tr, rng), when + int(rng.integers(5, 61))))
    log = pd.DataFrame(rows, columns=["service_date", "logged_s", "station", "direction", "train_id", "subsystem",
                                      "fault_code", "asset_id", "cleared_s"])
    log = log.sort_values(["service_date", "logged_s", "station"], kind="stable").reset_index(drop=True)
    log.insert(0, "event_id", [f"FL{i + 1:05d}" for i in range(len(log))])
    return log


def log_frame(world: World, day_idx: int | None = None) -> pd.DataFrame:
    """The movement log as the flat table a train control system export would give: one row per trip and station."""
    trips = world.trips
    m = np.ones(len(trips), dtype=bool) if day_idx is None else (trips["day_idx"] == day_idx).to_numpy()
    idx = np.flatnonzero(m)
    rep = np.repeat(idx, N_STOPS)
    stop = np.tile(np.arange(N_STOPS), len(idx))
    direction = trips["direction"].to_numpy()[rep]
    station_idx = np.where(direction == "UP", stop, N_STOPS - 1 - stop)
    return pd.DataFrame({
        "service_date": trips["service_date"].to_numpy()[rep],
        "trip_id": trips["trip_id"].to_numpy()[rep],
        "train_id": trips["train_id"].to_numpy()[rep],
        "trip_type": trips["trip_type"].to_numpy()[rep],
        "direction": direction,
        "status": trips["status"].to_numpy()[rep],
        "stop_seq": stop + 1,
        "station": np.array(P.STATIONS)[station_idx],
        "sched_arr_s": world.sched_arr[idx].ravel(),
        "sched_dep_s": world.sched_dep[idx].ravel(),
        "act_arr_s": world.act_arr[idx].ravel(),
        "act_dep_s": world.act_dep[idx].ravel(),
    })


def geometry() -> pd.DataFrame:
    return pd.DataFrame({"from_station": P.STATIONS[:-1], "to_station": P.STATIONS[1:], "metres": P.SEG_M})


def operator_daily_km(world: World) -> pd.DataFrame:
    """The generator's own count of revenue trips run and train-km per day (trips times line length)."""
    t = world.trips
    ok = t[(t["trip_type"] == "REV") & (t["status"] == "RUN")]
    out = ok.groupby("service_date").size().rename("revenue_trips").reset_index()
    out["revenue_train_km"] = out["revenue_trips"] * sum(P.SEG_M) / 1000.0
    return out
