"""ILLUSTRATIVE performance-linked payment. This is not an LTA scheme and not the rule of any real grant.

Two parts:
  reliability payment = rate per place-km x places per train x train-km x tier(MKBF)
  deduction           = rate per minute x attributable delay-minutes (delays of two minutes or more)
The tier is 0 below the floor, 1 at or above the full threshold and a straight line in between.
"""
from __future__ import annotations

import math

from . import params as P


def mkbf(train_km: float, delays_over_5min: int) -> float:
    """Mean kilometres between failure. With no counted delay the measure has no finite value."""
    if delays_over_5min < 0 or train_km < 0:
        raise ValueError("train-km and delay count cannot be negative")
    return math.inf if delays_over_5min == 0 else train_km / delays_over_5min


def tier(value: float, pay: dict = P.PAY) -> float:
    if value >= pay["mkbf_full"]:
        return 1.0
    if value < pay["mkbf_floor"]:
        return 0.0
    return (value - pay["mkbf_floor"]) / (pay["mkbf_full"] - pay["mkbf_floor"])


def payment(train_km: float, delays_over_5min: int, delay_minutes: float, pay: dict = P.PAY) -> dict:
    m = mkbf(train_km, delays_over_5min)
    full = pay["rate_per_place_km"] * pay["places_per_train"] * train_km
    share = tier(m, pay)
    reliability = full * share
    deduction = pay["deduction_per_delay_min"] * delay_minutes
    return {"train_km": train_km, "delays_over_5min": delays_over_5min, "delay_minutes": delay_minutes,
            "mkbf": m, "full_amount": full, "tier": share, "reliability_payment": reliability,
            "deduction": deduction, "payment": max(0.0, reliability - deduction)}
