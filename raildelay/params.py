"""Every parameter in one place, each with a provenance label.

REAL          a published figure (see data/facts.csv for the quotation)
ASSUMPTION    the author's modelling choice; no public source
ILLUSTRATIVE  a stylised rule invented for this exercise; not a rule of any real scheme
SYNTHETIC     generated data
"""
from __future__ import annotations

import datetime as dt

SEED = 20261124

# --- Stylised line (ASSUMPTION): 12 stations, 20.0 km, two directions ------------------------------------------
STATIONS = [f"S{i:02d}" for i in range(1, 13)]
SEG_M = [1600, 1900, 1700, 2000, 1800, 1900, 1700, 2000, 1800, 1900, 1700]  # metres between neighbours, S01 to S12
RUN_SPEED_MPS = 11.5          # about 41 km/h between stations
DWELL_S = 30
PERIOD_START = dt.date(2025, 11, 1)   # same 12-month window as the latest published report (F10)
PERIOD_DAYS = 365
# (start, end, headway) in seconds after midnight for departures from each terminus
WEEKDAY_BANDS = [(19800, 25200, 420), (25200, 34200, 150), (34200, 61200, 300),
                 (61200, 72000, 150), (72000, 79200, 300), (79200, 86400, 420)]
WEEKEND_BANDS = [(19800, 25200, 420), (25200, 79200, 300), (79200, 86400, 420)]
NON_REVENUE_DEPARTURES = [(18600, "UP"), (18900, "DN"), (87000, "UP"), (87300, "DN")]  # empty stock moves
FLEET = 30

# --- Delay generation (ASSUMPTION unless noted) ----------------------------------------------------------------
JITTER_SD_S = 8.0             # everyday departure lateness, absolute value of a normal, capped below
JITTER_CAP_S = 30
MIN_HEADWAY_S = 100           # a following train recovers (scheduled headway - this) seconds
RECOVERY_PER_STATION_S = 6
MAX_DWELL_COMPRESSION_S = 24
N_MINOR = 150                 # delays of two to five minutes in the year; no public count exists
MINOR_HOLD_BASE_S = 125
MINOR_HOLD_MEAN_S = 40.0
MINOR_HOLD_CAP_S = 265
# Cause mix of minor delays. Only the ORDER of the first three (passenger action, train fault, signalling) is
# REAL (fact F27); the shares are ASSUMPTION.
CAUSE_MIX = {"EXT": 0.34, "RST": 0.26, "SIG": 0.22, "PSD": 0.08, "TRK": 0.06, "PWR": 0.04}
FAULT_CODES = {
    "SIG": ["SIG-PM", "SIG-TC", "SIG-OB"],      # point machine, track circuit, on-board signalling
    "RST": ["RST-DR", "RST-BRK", "RST-PRP"],    # train door, brake, propulsion
    "PWR": ["PWR-TRIP"],
    "TRK": ["TRK-RAIL"],
    "PSD": ["PSD-DR"],                           # platform screen door
    "EXT": ["EXT-PAX", "EXT-INTR"],              # passenger action, track intrusion (operations log)
    "WRK": ["OPS-TSR"],                          # temporary speed restriction after planned works
}
SUBSYSTEM_NAMES = {"SIG": "Signalling", "RST": "Rolling stock", "PWR": "Power", "TRK": "Track",
                   "PSD": "Platform screen doors", "EXT": "External (passenger action, intrusion)",
                   "WRK": "Planned works", "UNKNOWN": "Unknown (no record)"}
BAD_POINT_MACHINE = ("S07", "PM-S07-1", 0.30)   # share of signalling delays forced onto one point machine
BAD_TRAIN = ("T011", 0.20)                      # share of rolling-stock delays forced onto one trainset
N_BACKGROUND_ALARMS = 3000                      # fault-log entries that cause no registrable delay
# Designed larger incidents: (key, month offset, day of month, direction, station, time, hold seconds, cause, code)
MAJOR = [
    ("M1", 3, 11, "UP", "S07", 29400, 2340, "SIG", "SIG-PM"),    # 39 minutes, morning peak, trips withdrawn
    ("M3", 5, 14, "DN", "S04", 44100, 303, "SIG", "SIG-TC"),     # just over five minutes
    ("M4", 7, 9, "UP", "S09", 66300, 345, "PWR", "PWR-TRIP"),
    ("M5", 9, 22, "DN", "S06", 52200, 560, "TRK", "TRK-RAIL"),
    ("M6", 1, 20, "UP", "S03", 70200, 380, "EXT", "EXT-INTR"),   # track intrusion: validly excluded
]
MAJOR_CANCEL = {"M1": (8, 4)}   # trips withdrawn behind the incident (same direction, opposite direction)
PLANNED_WORKS = [   # (notice, month offset, day, start s, end s, from station, to station)
    ("PW-01", 0, 16, 19800, 30600, "S02", "S04"), ("PW-02", 2, 18, 19800, 30600, "S08", "S10"),
    ("PW-03", 4, 22, 19800, 30600, "S05", "S07"), ("PW-04", 6, 21, 19800, 30600, "S10", "S12"),
    ("PW-05", 8, 20, 19800, 30600, "S01", "S03"), ("PW-06", 10, 18, 19800, 30600, "S06", "S08"),
]
WORKS_INCIDENTS = [("PW-02", "UP", "S09", 22000, 150), ("PW-05", "DN", "S02", 24000, 200)]  # honest claims

# --- Planted errors in the SYNTHETIC submission (counts; which rows is decided by the seed) ----------------------
PLANT = {
    "E1_cause_swapped": 6,            # equipment cause reported as a different equipment subsystem
    "E2a_excl_equipment_record": 3,   # exclusion claimed although the fault log holds an equipment record (+ M4)
    "E2b_excl_no_record": 3,          # exclusion claimed, nothing in any log supports it
    "E2c_excl_works_no_notice": 2,    # planned-works ground cited without a matching notice
    "E2d_excl_source_wrong": 3,       # source log itself carries an external code: not visible in the data
    "E3_rounded_down": 11,            # duration cut to the whole minute below (+ M3)
}
OPERATOR_DURATION_NOISE_S = 8         # honest recording difference, either way
OPERATOR_START_NOISE_S = 60

# --- Measurement and reconciliation rules --------------------------------------------------------------------
ONSET_S = 60                # ASSUMPTION: a train is "late" from 60 s; a run of late trains is one incident
REGISTER_MIN_S = 120        # ILLUSTRATIVE: incidents of two minutes or more go in the operator's register
COUNT_OVER_S = 300          # REAL threshold (F01): a delay of MORE than five minutes counts towards MKBF
SEVERE_S = 1800             # REAL threshold (F05): delays over 30 minutes are published separately
DURATION_TOL_S = 15         # ASSUMPTION: smaller differences inside the same band are not raised
MATCH_WINDOW_S = 300        # ASSUMPTION: register row and log incident must start within five minutes
LINK_BEFORE_S = 120         # ASSUMPTION: fault record may precede the first late departure by two minutes
LINK_AFTER_S = 300          # ... or follow it by five
KM_TOL = 0.5                # km per day

# --- ILLUSTRATIVE payment. Not an LTA scheme. ------------------------------------------------------------------
# Shape borrowed from the publicly described 2020-2023 Rail Reliability Incentive (F33, F34): nothing below
# 500,000 train-km, full amount at 1,000,000. The straight line in between, the delay-minute deduction and the
# train capacity are the author's inventions.
PAY = {
    "rate_per_place_km": 0.003,      # S$; equals the published RRI rate (F34), used here only for scale
    "places_per_train": 1000,        # ASSUMPTION
    "mkbf_floor": 500_000,
    "mkbf_full": 1_000_000,
    "deduction_per_delay_min": 2000,  # S$ per attributable delay-minute; ILLUSTRATIVE
}

# --- Audit sampling (ASSUMPTION: the auditor's choices) -------------------------------------------------------------
KEY_ITEM_S = 240             # every incident of four minutes or more is examined
SAMPLING = {"exclusions": {"confidence": 0.95, "tolerable_rate": 0.05},
            "other": {"confidence": 0.90, "tolerable_rate": 0.10}}
MATERIALITY = {"high": 100_000, "medium": 10_000}   # S$ effect on the illustrative payment
