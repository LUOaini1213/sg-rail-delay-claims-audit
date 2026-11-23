"""Generate the SYNTHETIC case, validate it independently, reconcile and mark the result."""
from __future__ import annotations

from . import params as P
from . import reconcile, scoring, submission, synth, validator


def run(days: int = P.PERIOD_DAYS, seed: int = P.SEED, plant: dict | None = None) -> dict:
    world = synth.generate(days, seed)
    case = submission.build_case(world, seed + 1, plant)
    # --- from here on only the logs and the submission are used -------------------------------------------------
    val = validator.validate(synth.log_frame(world), world.fault_log, synth.geometry())
    lines = reconcile.reconcile_incidents(case.register, val["incidents"], world.planned_works, P.STATIONS)
    km = reconcile.reconcile_km(case.daily, val["daily"])
    totals = reconcile.totals(lines, km)
    adj = reconcile.adjustments(lines, km)
    effects = reconcile.effects(totals["submitted"], adj)
    # --- marking against the answer key -----------------------------------------------------------------------------
    marks = scoring.score(case, lines, km, case.op_to_truth)
    return {"world": world, "case": case, "validation": val, "lines": lines, "km": km, "totals": totals,
            "adjustments": adj, "effects": effects, "marks": marks}
