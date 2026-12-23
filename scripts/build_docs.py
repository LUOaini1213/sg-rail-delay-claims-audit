"""Fill docs/templates/*.md from results/*.json and the data tables. Usage: python scripts/build_docs.py [--check]

Placeholders look like {{ expression }}; the expression is evaluated against the results (v = validation,
d = detection, c = calibration, s = sampling, a = analysis, r = robustness, m = mutation, f = fact check,
w = workbook, t = tests) and a few formatting helpers. --check fails if a generated file differs from the
committed one, so the documents cannot drift from the numbers.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from raildelay import params as P  # noqa: E402
from raildelay import payment  # noqa: E402
from raildelay.reconcile import FINDING_TEXT  # noqa: E402

TEMPLATES = ROOT / "docs" / "templates"
TARGETS = {"README.md": ROOT / "README.md", "fact_sheet.md": ROOT / "docs" / "fact_sheet.md",
           "audit_design.md": ROOT / "docs" / "audit_design.md",
           "management_update.md": ROOT / "docs" / "management_update.md"}
ERROR_NAMES = {
    "E1_cause_swapped": "Cause reported as a different equipment subsystem",
    "E2a_excl_equipment_record": "Exclusion claimed although the fault log holds an equipment record",
    "E2b_excl_no_record": "Exclusion claimed with no supporting record",
    "E2c_excl_works_no_notice": "Planned-works exclusion without a matching notice",
    "E2d_excl_source_wrong": "Exclusion supported by a source record that is itself wrong",
    "E3_rounded_down": "Duration rounded down to the whole minute",
    "E4a_km_duplicate_day": "Train-km: one day entered twice",
    "E4b_km_non_revenue": "Train-km: non-revenue moves counted for a month",
    "E5_missing_day": "A day missing from the train-km table",
    "E5_missing_day_incident": "Incident on the missing day absent from the register",
}


class Box(dict):
    """Dictionary with attribute access, applied recursively."""

    def __getattr__(self, key):
        try:
            value = self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc
        return box(value)


def box(value):
    if isinstance(value, dict):
        return Box(value)
    if isinstance(value, list):
        return [box(v) for v in value]
    return value


def money(x, digits: int = 0) -> str:
    sign = "-" if x < 0 else ""
    return f"{sign}S${abs(x):,.{digits}f}"


def mil(x, digits: int = 2) -> str:
    sign = "-" if x < 0 else ""
    return f"{sign}S${abs(x) / 1e6:,.{digits}f} million"


def num(x, digits: int = 0) -> str:
    return f"{x:,.{digits}f}"


def pct(x, digits: int = 0) -> str:
    return f"{100 * x:.{digits}f}%"


def table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def read_csv(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open(encoding="utf-8")))


def context() -> dict:
    res = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in (ROOT / "results").glob("*.json")}
    v, d, c, s, a, r = (res[k] for k in ("validation", "detection", "calibration", "sampling", "analysis", "robustness"))
    sources = {x["source_id"]: x for x in read_csv(ROOT / "data" / "sources.csv")}
    manifest = {x["source_id"]: x for x in read_csv(ROOT / "data" / "sources_manifest.csv")}
    facts = read_csv(ROOT / "data" / "facts.csv")
    tables = {}
    tables["effects"] = table(
        ["Check", "What it means", "Lines", "Train-km", "Delays over 5 min", "Delay-minutes", "Corrected alone",
         "Left as the only error"],
        [[e["check"], FINDING_TEXT[e["check"]], e["lines"], num(e["d_km"]), f"{e['d_count']:+d}" if e["d_count"] else "0",
          num(e["d_minutes"], 1), money(e["effect_alone"]), money(e["effect_leave_one_out"])]
         for e in v["effects_by_check"]])
    tables["detection"] = table(
        ["Planted error", "Planted", "Detected", "Missed"],
        [[ERROR_NAMES[b["error_type"]], b["planted"], b["detected"], b["missed"] + b["flagged_for_other_reason"]]
         for b in d["by_type"]] + [["**Total**", d["summary"]["planted"], d["summary"]["detected"],
                                   d["summary"]["missed"] + d["summary"]["flagged_for_other_reason"]]])
    tables["compare"] = table(
        ["", "Submitted (SYNTHETIC)", "Recomputed from the log", "Ground truth (answer key)"],
        [["Revenue train-km", *(num(v[k]["train_km"]) for k in ("submitted", "recomputed", "ground_truth"))],
         ["Delays of more than 5 minutes that count", *(v[k]["delays_over_5min"] for k in ("submitted", "recomputed", "ground_truth"))],
         ["MKBF, train-km", *(num(v[k]["mkbf"]) for k in ("submitted", "recomputed", "ground_truth"))],
         ["Attributable delay-minutes", *(num(v[k]["delay_minutes"], 1) for k in ("submitted", "recomputed", "ground_truth"))],
         ["Tier of the reliability payment", *(pct(v[k]["tier"], 1) for k in ("submitted", "recomputed", "ground_truth"))],
         ["ILLUSTRATIVE payment", *(money(v[k]["payment"]) for k in ("submitted", "recomputed", "ground_truth"))]])
    cr, cs = c["real"], c["synthetic"]
    tables["calibration"] = table(
        ["Measure", "SYNTHETIC line", "REAL published figure", "How close"],
        [["Train-km in 12 months", num(cs["train_km"]), f"{num(cr['network_km_12m_to_oct_2026'])} for the whole MRT network (F13)",
          f"{pct(cs['share_of_network_km'], 1)} of the network; {pct(cs['share_of_downtown_line_km'])} of the roughly 8.1 million implied for the Downtown Line (F21)"],
         ["MKBF, train-km (true value)", num(cs["true_mkbf"]),
          f"{num(cr['line_year_mkbf_min'])} to {num(cr['line_year_mkbf_max'])} across lines and years 2020 to 2025 (F17); network {num(cr['network_mkbf_12m_to_oct_2026'])} (F10)",
          f"Inside the range, {pct(cs['true_mkbf_vs_lowest_line_year'] - 1, 1)} above the lowest published line-year; {pct(cs['true_mkbf'] / cr['network_mkbf_12m_to_oct_2026'])} of the latest network figure"],
         ["Delays over 5 minutes per million train-km", f"{num(cs['delays_over_5min_counted_per_million_km'], 2)} counted; {num(cs['delays_over_5min_per_million_km'], 2)} with the excluded one",
          f"{num(cr['delays_over_5min_per_million_km_12m'], 2)} (network, 12 months to October 2026) and {num(cr['delays_over_5min_per_million_km_2025'], 2)} (2025), both DERIVED (F22)",
          f"Counted delays run at {num(cs['delays_over_5min_counted_per_million_km'] / cr['delays_over_5min_per_million_km_2025'], 1)} to {num(cs['delays_over_5min_counted_per_million_km'] / cr['delays_over_5min_per_million_km_12m'], 1)} times the network rate: deliberately a weak line, so that the tier matters"],
         ["Delays over 30 minutes per million train-km", num(cs["delays_over_30min_per_million_km"], 2),
          f"{num(cr['delays_over_30min_per_million_km_12m'], 2)} (12 months to October 2026); {num(min(cr['delays_over_30min_per_million_km_by_year'].values()), 2)} to {num(max(cr['delays_over_30min_per_million_km_by_year'].values()), 2)} by year 2020 to 2025 (F18)",
          "Higher than every published network-year: one such delay on a small line"],
         ["Train Service Delivery", pct(cs["train_service_delivery"], 3), "99.78% to 99.95% by year, network (F19)",
          "Too high: the synthetic line has one long disruption and no part-line closures"],
         ["Train Punctuality", pct(cs["train_punctuality"], 2), "99.35% to 99.65% by year, network (F19)",
          "Too high: everyday lateness in the synthetic log is capped at 30 seconds"],
         ["Full payment per train-km", money(cs["full_amount_per_train_km"], 2),
          f"about {money(cr['rri_per_train_km_2020'], 2)} for the 2020 incentive, DERIVED (F49)", "Same order of magnitude"]])
    tables["plan"] = table(
        ["Stratum", "Register rows", "Confidence", "Tolerable rate", "Tolerable deviations", "Sample"],
        [[{"key": "Key items (examined in full)", "exclusion": "Exclusion claims", "other": "Other rows"}[p["stratum"]],
          p["population"], "-" if p["confidence"] is None else pct(p["confidence"]),
          "-" if p["tolerable_rate"] is None else pct(p["tolerable_rate"]),
          "-" if p["tolerable_deviations"] is None else int(p["tolerable_deviations"]), p["sample"]] for p in s["plan"]]
        + [["**Total**", s["register_rows"], "", "", "", s["sampled_total"]]])
    tables["miss"] = table(
        ["Stratum", "True deviation rate", "Deviating rows", "Chance the sample shows none"],
        [[name, pct(mrow["true_rate"]), mrow["deviations"], pct(mrow["prob_miss"], 1)]
         for name, rows in s["miss_tables"].items() for mrow in rows])
    tables["pareto"] = table(
        ["Subsystem", "Incidents", "Over 5 min", "Delay-minutes", "Share of minutes", "Cumulative"],
        [[P.SUBSYSTEM_NAMES.get(p["cause"], p["cause"]), p["incidents"], p["over_5min"], num(p["delay_minutes"], 1),
          pct(p["share_of_minutes"]), pct(p["cumulative_share"])] for p in a["pareto"]])
    tables["repeat"] = table(
        ["Asset", "Subsystem", "Delay incidents", "Delay-minutes", "Most in any 30 days"],
        [[x["asset"], P.SUBSYSTEM_NAMES.get(x["subsystem"], x["subsystem"]), x["incidents"], num(x["delay_minutes"], 1),
          x["max_in_window"]] for x in a["repeat_faults"][:5]])
    tables["provenance"] = table(["Input", "Label", "Where", "Note"],
                                 [[p["input"], f"**{p['label']}**", p["where"].replace("*", "\\*"), p["note"]]
                                  for p in read_csv(ROOT / "data" / "provenance.csv")])
    tables["sources"] = table(
        ["ID", "Title", "Publisher", "Published", "Accessed", "Terms"],
        [[sid, f"[{x['title']}]({x['url']})", x["publisher"], x["published"] or "not dated",
          manifest[sid]["accessed"], x["terms"]] for sid, x in sources.items()])
    topics: dict[str, list] = {}
    for fct in facts:
        topics.setdefault(fct["topic"], []).append(fct)
    parts = []
    for topic, rows in topics.items():
        parts.append(f"## {topic}\n")
        parts.append(table(["ID", "Claim", "Value", "As of", "Source", "Supporting quotation", "Status"],
                           [[x["id"], x["claim"] + (f" *Note: {x['note']}*" if x["note"] else ""), x["value"],
                             x["as_of"] or "not dated",
                             f"[{x['source_id']}]({sources[x['source_id']]['url']})" if x["source_id"] else "none found",
                             ("“" + x["quote"].replace(" || ", "” ... “").replace("|", "\\|") + "”") if x["quote"] else "-",
                             f"{x['status']} ({x['kind']})"] for x in rows]))
        parts.append("")
    tables["facts"] = "\n".join(parts)
    tables["checklist"] = table(
        ["ID", "Stage", "Control point", "Risk if weak", "What to test", "Evidence to ask for", "Linked check"],
        [[x["id"], x["stage"], x["control_point"], x["risk_if_weak"], x["what_to_test"], x["evidence_to_ask_for"],
          x["linked_check"]] for x in read_csv(ROOT / "data" / "audit" / "control_checklist.csv")])
    eff = {e["check"]: e for e in v["effects_by_check"]}
    bt = {b["error_type"]: b for b in d["by_type"]}
    d2 = next(x for x in read_csv(ROOT / "results" / "findings.csv") if x["primary_flag"] == "D2")
    checks: dict[str, int] = {}
    for row in r["rows"]:
        for chk in filter(None, row["false_alarm_checks"].split(";")):
            checks[chk] = checks.get(chk, 0) + 1
    alarm_checks = ", ".join(f"{k} {n}" for k, n in sorted(checks.items(), key=lambda kv: (-kv[1], kv[0])))
    # the discrepancies that each hide a counted delay, one row at a time (a check code can cover other rows too)
    found = [{k: float(x[k]) for k in ("adj_count", "effect_alone", "effect_leave_one_out")}
             for x in read_csv(ROOT / "results" / "findings.csv")]
    hides = [x for x in found if x["adj_count"]]
    hiding = {"alone_max": max(abs(x["effect_alone"]) for x in hides),
              "last_min": min(abs(x["effect_leave_one_out"]) for x in hides),
              "other_minutes": abs(sum(x["effect_alone"] for x in found if not x["adj_count"]))}
    source_wrong_cost = P.PAY["deduction_per_delay_min"] * sum(
        x["true_effect_minutes"] for x in d["missed"] if x["error_type"] == "E2d_excl_source_wrong")
    # one counted delay fewer puts the recomputed claim back on the full tier
    one_fewer = payment.payment(v["recomputed"]["train_km"], v["recomputed"]["delays_over_5min"] - 1,
                                v["recomputed"]["delay_minutes"])
    tier_loss = one_fewer["payment"] - v["recomputed"]["payment"]
    hidden = next(h for h in s["hidden_errors"] if h["stratum"] == "exclusion")
    return {"v": box(v), "d": box(d), "c": box(c), "s": box(s), "a": box(a), "r": box(r),
            "m": box(res.get("mutation", {})), "f": box(res["fact_check"]), "w": box(res["workbook"]),
            "t": box(res.get("tests", {})), "eff": box(eff), "hidden": box(hidden), "hiding": box(hiding),
            "source_wrong_cost": source_wrong_cost, "tier_loss": tier_loss, "T": box(tables), "P": P,
            "bt": box(bt), "d2": box(d2), "alarm_checks": alarm_checks,
            "money": money, "mil": mil, "num": num, "pct": pct, "abs": abs, "len": len, "int": int, "min": min,
            "max": max, "sum": sum, "round": round,
            "accessed": max(x["accessed"] for x in manifest.values())}


def render(text: str, ctx: dict) -> str:
    def sub(match: re.Match) -> str:
        return str(eval(match.group(1).strip(), {"__builtins__": {}}, ctx))  # noqa: S307 - own templates only

    return re.sub(r"\{\{(.+?)\}\}", sub, text)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    ctx = context()
    stale = []
    for name, target in TARGETS.items():
        text = render((TEMPLATES / name).read_text(encoding="utf-8"), ctx)
        if args.check:
            if not target.exists() or target.read_text(encoding="utf-8") != text:
                stale.append(name)
        else:
            target.write_text(text, encoding="utf-8", newline="\n")
    if args.check:
        print("stale: " + ", ".join(stale) if stale else "documents are up to date")
        return 1 if stale else 0
    print("documents written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
