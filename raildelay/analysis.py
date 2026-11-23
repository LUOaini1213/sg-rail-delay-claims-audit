"""Delay-cause analysis on the reconciled incident list of the SYNTHETIC line."""
from __future__ import annotations

import datetime as dt

import pandas as pd

from . import params as P


def corrected_incidents(lines: pd.DataFrame) -> pd.DataFrame:
    """Incidents of two minutes or more that the log supports, with the cause taken from the linked fault record
    where there is one and from the register otherwise."""
    inc = lines[(lines["det_id"] != "") & (lines["adopted_duration_s"] >= P.REGISTER_MIN_S)].copy()
    inc["cause"] = inc["linked_sub"].where(inc["linked_sub"] != "", inc["sub_cause"])
    unsupported = (inc["linked_sub"] == "") & inc["flags"].str.contains("X2")
    inc["cause"] = inc["cause"].where(~unsupported, "UNKNOWN")      # a claim nothing corroborates proves no cause
    inc["cause"] = inc["cause"].where(~((inc["exclusion_ground"] == "G2") & inc["exclusion_valid"]), "WRK")
    inc["cause"] = inc["cause"].replace("", "UNKNOWN")
    inc["minutes"] = inc["adopted_duration_s"] / 60.0
    return inc


def pareto(inc: pd.DataFrame) -> pd.DataFrame:
    g = inc.groupby("cause").agg(incidents=("minutes", "size"), delay_minutes=("minutes", "sum"),
                                 over_5min=("adopted_duration_s", lambda s: int((s > P.COUNT_OVER_S).sum())))
    g = g.sort_values(["delay_minutes", "incidents"], ascending=False).reset_index()
    g["share_of_minutes"] = g["delay_minutes"] / g["delay_minutes"].sum()
    g["cumulative_share"] = g["share_of_minutes"].cumsum()
    g["share_of_incidents"] = g["incidents"] / g["incidents"].sum()
    return g


def time_of_day(inc: pd.DataFrame, scheduled_departures_by_hour: pd.Series) -> pd.DataFrame:
    hours = (inc["rec_start_s"] // 3600).clip(upper=23)
    out = pd.DataFrame({"incidents": hours.value_counts().sort_index()})
    out = out.join(scheduled_departures_by_hour.rename("scheduled_departures"), how="outer").fillna(0)
    out.index.name = "hour"
    out = out[out["scheduled_departures"] > 0].reset_index()
    out["hour"] = out["hour"].astype(int)
    out["incidents"] = out["incidents"].astype(int)
    out["per_1000_departures"] = 1000.0 * out["incidents"] / out["scheduled_departures"]
    return out


def repeat_faults(inc: pd.DataFrame, min_incidents: int = 3, window_days: int = 30) -> pd.DataFrame:
    """Assets linked to several delay incidents. `max_in_window` is the largest number inside any 30-day window."""
    a = inc[inc["linked_asset"] != ""]
    rows = []
    for asset, g in a.groupby("linked_asset"):
        days = sorted(dt.date.fromisoformat(d).toordinal() for d in g["service_date"])
        best = max(sum(1 for y in days if x <= y < x + window_days) for x in days)
        rows.append({"asset": asset, "incidents": len(g), "delay_minutes": float(g["minutes"].sum()),
                     "max_in_window": best, "subsystem": g["cause"].mode().iat[0]})
    out = pd.DataFrame(rows, columns=["asset", "incidents", "delay_minutes", "max_in_window", "subsystem"])
    out = out[out["incidents"] >= min_incidents].sort_values(["incidents", "delay_minutes"], ascending=False)
    return out.reset_index(drop=True)
