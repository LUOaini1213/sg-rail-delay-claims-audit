from __future__ import annotations

import pandas as pd
import pytest

from raildelay import pipeline, synth

FAULT_COLS = ["event_id", "service_date", "logged_s", "station", "direction", "train_id", "subsystem", "fault_code",
              "asset_id", "cleared_s"]
DAY0 = "2025-11-01"          # a Saturday: revenue trips leave each terminus every 420 s from 19800


class Tiny:
    """A one- or two-day timetable in which every train runs exactly to schedule until a test says otherwise."""

    def __init__(self, days: int = 1):
        trips, sched_arr, sched_dep = synth.build_timetable(days)
        self.w = synth.World(trips, sched_arr, sched_dep, sched_arr.copy(), sched_dep.copy(),
                             pd.DataFrame(columns=FAULT_COLS), pd.DataFrame(), pd.DataFrame())
        self.index = {t: i for i, t in enumerate(trips["trip_id"])}

    def late(self, trip_id: str, stop: int, seconds: int) -> None:
        i = self.index[trip_id]
        self.w.act_dep[i, stop] = self.w.sched_dep[i, stop] + seconds

    def cancel(self, trip_id: str) -> None:
        i = self.index[trip_id]
        self.w.trips.loc[i, "status"] = "CANCELLED"
        self.w.act_dep[i, :] = -1
        self.w.act_arr[i, :] = -1

    def frame(self) -> pd.DataFrame:
        return synth.log_frame(self.w)


@pytest.fixture
def tiny():
    return Tiny()


@pytest.fixture(scope="session")
def full():
    return pipeline.run()


def fault(event_id, logged_s, station, direction="UP", subsystem="SIG", date=DAY0, asset="A1"):
    return {"event_id": event_id, "service_date": date, "logged_s": logged_s, "station": station,
            "direction": direction, "train_id": "T001", "subsystem": subsystem, "fault_code": subsystem + "-X",
            "asset_id": asset, "cleared_s": logged_s + 30}
