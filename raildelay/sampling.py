"""Attribute sampling for the audit of register entries against source evidence.

Attribute sampling asks a yes/no question of each sampled item ("does the entry agree with the source record?").
The sample is sized so that, if deviations in the population were at the tolerable rate, the chance of drawing a
sample with none of them would be at most 1 - confidence. Exact hypergeometric arithmetic is used because the
populations are small.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import params as P


def prob_zero(population: int, deviations: int, sample: int) -> float:
    """Chance that a random sample without replacement contains none of the deviating items."""
    if not 0 <= deviations <= population or not 0 <= sample <= population:
        raise ValueError("need 0 <= deviations <= population and 0 <= sample <= population")
    if sample > population - deviations:
        return 0.0
    return math.comb(population - deviations, sample) / math.comb(population, sample)


def sample_size(population: int, tolerable_rate: float, confidence: float) -> int:
    """Smallest sample that would show at least one deviation with the stated confidence if the number of
    deviations were ceil(tolerable_rate x population). Zero deviations are expected."""
    if population == 0:
        return 0
    deviations = max(1, math.ceil(tolerable_rate * population))
    for n in range(population + 1):
        if prob_zero(population, deviations, n) <= 1.0 - confidence + 1e-12:
            return n
    return population


def sample_size_large_population(tolerable_rate: float, confidence: float) -> int:
    """Binomial approximation for a very large population: n = ln(1 - confidence) / ln(1 - tolerable rate)."""
    return math.ceil(math.log(1.0 - confidence) / math.log(1.0 - tolerable_rate))


def upper_limit(sample: int, found: int, confidence: float) -> float:
    """Exact (Clopper-Pearson) upper confidence limit for the deviation rate after finding `found` in `sample`."""
    if found >= sample:
        return 1.0

    def cdf(p: float) -> float:
        return sum(math.comb(sample, k) * p ** k * (1 - p) ** (sample - k) for k in range(found + 1))

    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf(mid) > 1.0 - confidence else (lo, mid)
    return hi


def stratify(lines: pd.DataFrame) -> pd.Series:
    """Risk-based strata for register rows.

    key        examined in full: four minutes or more on either figure, or already flagged by the reconciliation
    exclusion  exclusion claimed, not a key item (high inherent risk: a claim removes the incident from the measure)
    other      the rest
    """
    reg = lines[lines["op_ref"] != ""]
    key = ((reg[["sub_duration_s", "rec_duration_s"]].max(axis=1) >= P.KEY_ITEM_S) | (reg["primary_flag"] != ""))
    stratum = np.where(key, "key", np.where(reg["exclusion_ground"] != "", "exclusion", "other"))
    return pd.Series(stratum, index=reg["op_ref"].to_numpy(), name="stratum")


def plan(strata: pd.Series, rules: dict = P.SAMPLING) -> pd.DataFrame:
    rows = []
    for name in ("key", "exclusion", "other"):
        size = int((strata == name).sum())
        if name == "key":
            rows.append({"stratum": name, "population": size, "confidence": None, "tolerable_rate": None,
                         "tolerable_deviations": None, "sample": size})
            continue
        rule = rules["exclusions" if name == "exclusion" else "other"]
        rows.append({"stratum": name, "population": size, "confidence": rule["confidence"],
                     "tolerable_rate": rule["tolerable_rate"],
                     "tolerable_deviations": max(1, math.ceil(rule["tolerable_rate"] * size)) if size else 0,
                     "sample": sample_size(size, rule["tolerable_rate"], rule["confidence"])})
    return pd.DataFrame(rows)


def miss_table(population: int, sample: int, rates=(0.02, 0.05, 0.10, 0.20)) -> list[dict]:
    """Chance of a clean sample when the population really holds ceil(rate x population) deviations (at least 1),
    the same rounding as the sample-size rule."""
    out = []
    for r in rates:
        k = min(population, max(1, math.ceil(r * population - 1e-9)))
        out.append({"true_rate": r, "deviations": k, "prob_miss": prob_zero(population, k, sample)})
    return out


def draw(ids: list[str], n: int, seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(sorted(ids), size=n, replace=False).tolist())
