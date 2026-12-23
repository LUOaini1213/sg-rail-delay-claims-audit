"""Repository-level checks: facts, provenance, generated documents, committed results and hygiene."""
from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from openpyxl import load_workbook

from raildelay import params as P
from raildelay import payment, reconcile, workbook

ROOT = Path(__file__).resolve().parent.parent


def rows(rel: str) -> list[dict]:
    return list(csv.DictReader((ROOT / rel).open(encoding="utf-8")))


def tracked() -> list[Path]:
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\n")
    return [ROOT / f for f in out if f]


def test_fact_rows_are_complete_and_statuses_follow_the_rule():
    facts, sources = rows("data/facts.csv"), {s["source_id"] for s in rows("data/sources.csv")}
    assert len({f["id"] for f in facts}) == len(facts) >= 40
    for f in facts:
        assert f["kind"] in ("REAL", "DERIVED", "NOT_FOUND") and f["status"] in ("VERIFIED", "UNVERIFIED")
        assert f["claim"] and f["value"] and f["topic"]
        if f["kind"] == "NOT_FOUND":
            assert f["status"] == "UNVERIFIED" and not f["quote"] and not f["source_id"] and f["note"]
        else:
            assert f["source_id"] in sources and f["quote"], f["id"]
            assert f["status"] == ("VERIFIED" if f["kind"] == "REAL" else "UNVERIFIED"), f["id"]
    check = json.loads((ROOT / "results" / "fact_check.json").read_text(encoding="utf-8"))
    assert check["problems"] == [] and check["facts"] == len(facts)
    assert check["verified"] == sum(f["status"] == "VERIFIED" for f in facts)
    assert {r["id"]: r["status"] for r in check["rows"]} == {f["id"]: f["status"] for f in facts}
    # the rules of current grants must stay marked as not publicly described
    assert next(f for f in facts if f["id"] == "F46")["kind"] == "NOT_FOUND"


def test_sources_have_urls_terms_and_a_manifest_entry():
    sources, manifest = rows("data/sources.csv"), {m["source_id"]: m for m in rows("data/sources_manifest.csv")}
    for s in sources:
        assert s["url"].startswith("https://") and s["terms"] and s["publisher"]
        m = manifest[s["source_id"]]
        assert m["url"] == s["url"] and re.fullmatch(r"[0-9a-f]{64}", m["sha256"]) and int(m["bytes"]) > 1000
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", m["accessed"])


def test_real_tables_agree_with_the_quoted_rows():
    quotes = {f["id"]: f["quote"] for f in rows("data/facts.csv")}

    def numbers(text: str) -> list[int]:
        return [int(x.replace(",", "")) for x in re.findall(r"\d{1,3}(?:,\d{3})+|\b\d+\b", text)]

    monthly = rows("data/real/network_monthly.csv")
    assert [int(m["mkbf_12mma_train_km"]) for m in monthly] == numbers(quotes["F10"])
    assert [int(m["mileage_train_km"]) for m in monthly] == numbers(quotes["F13"])
    assert [int(m["delays_over_30min"]) for m in monthly] == numbers(quotes["F12"].split(" || ")[0])
    annual = rows("data/real/mkbf_annual.csv")
    assert [int(a["mkbf_train_km"]) for a in annual if a["line"] == "MRT"] == numbers(quotes["F16"])
    for part in quotes["F17"].split(" || "):
        line = part.split()[0]
        assert [int(a["mkbf_train_km"]) for a in annual if a["line"] == line] == numbers(part), line
    net = rows("data/real/network_annual.csv")
    km, d30 = quotes["F18"].split(" || ")
    assert [int(n["mileage_train_km"]) for n in net] == numbers(km)
    assert [int(n["delays_over_30min"]) for n in net] == numbers(d30)


def test_provenance_labels_and_illustrative_wording():
    labels = {"REAL", "DERIVED", "ASSUMPTION", "ILLUSTRATIVE", "SYNTHETIC"}
    prov = rows("data/provenance.csv")
    assert {p["label"] for p in prov} == labels
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    head = readme.split("\n\n")[1]
    for phrase in ("Read this first", "built with AI assistance", "not\n> affiliated", "no non-public information",
                   "SYNTHETIC", "ILLUSTRATIVE", "not an LTA scheme", "Wenjie Luo (GitHub LUOaini1213)"):
        assert phrase in head, phrase
    for doc in ("docs/management_update.md", "docs/audit_design.md"):
        text = (ROOT / doc).read_text(encoding="utf-8")
        assert "SYNTHETIC" in text and "not affiliated" in text
    assert "ILLUSTRATIVE" in (ROOT / "raildelay" / "payment.py").read_text(encoding="utf-8").split('"""')[1]
    assert "Copyright (c) 2026 Wenjie Luo (LUOaini1213)" in (ROOT / "LICENSE").read_text(encoding="utf-8")


def test_no_personal_details_paths_or_secrets_in_tracked_files():
    patterns = {"email": re.compile(r"[A-Za-z0-9._%+-]+@(?!v\d)[A-Za-z0-9.-]+\.[a-z]{2,}"),
                "windows path": re.compile(r"[A-Za-z]:[\\/]+(?:Users|ProgramData)"),
                "home path": re.compile(r"/(?:home|Users)/[A-Za-z]"),
                "token": re.compile("(?:gh" "p_|github" "_pat_|sk-[A-Za-z0-9]{20}|AKIA[0-9A-Z]{16})")}
    for path in tracked():
        if path.suffix in (".png", ".xlsx"):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for name, pat in patterns.items():
            hit = pat.search(text)
            assert not hit, f"{name} in {path.name}: {hit.group(0) if hit else ''}"


def test_repository_is_small_and_ignores_local_state():
    files = tracked()
    assert sum(f.stat().st_size for f in files) < 30 * 1024 * 1024
    names = {f.relative_to(ROOT).as_posix() for f in files}
    assert not any(n.startswith((".venv/", ".cache/")) for n in names)
    assert not any(n.endswith(".pdf") for n in names)           # source files are cited, never redistributed


def test_checklist_covers_the_four_stages_and_names_real_checks():
    from raildelay.reconcile import PRIORITY
    checklist = rows("data/audit/control_checklist.csv")
    assert {c["stage"] for c in checklist} == {"Source", "Transformation", "Sign-off", "Change control"}
    assert len({c["id"] for c in checklist}) == len(checklist) >= 12
    named = set(re.findall(r"\b[CDXRK]\d\b", " ".join(c["linked_check"] for c in checklist)))
    assert named and named <= set(PRIORITY)


@pytest.mark.golden
def test_generated_documents_are_up_to_date():
    proc = subprocess.run([sys.executable, "scripts/build_docs.py", "--check"], cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr


@pytest.mark.golden
def test_committed_results_reproduce(full):
    from scripts import run_all
    out = run_all.build(with_robustness=False)
    out.pop("_frames")
    for name, value in out.items():
        want = json.loads((ROOT / "results" / f"{name}.json").read_text(encoding="utf-8"))
        assert run_all.same(json.loads(json.dumps(run_all.clean(value))), want), name


@pytest.mark.golden
def test_mutation_record_is_complete():
    from scripts import mutate
    rec = json.loads((ROOT / "results" / "mutation.json").read_text(encoding="utf-8"))
    total = len(mutate.MUTANTS) - len(mutate.EQUIVALENT)
    assert rec["final"]["total"] == total and rec["final"]["killed"] == total and rec["final"]["survivors"] == []
    # the first run may have counted mutants that were judged equivalent afterwards
    assert rec["first"]["total"] >= total and rec["first"]["killed"] <= rec["first"]["total"]
    assert len(rec["first"]["survivors"]) == rec["first"]["total"] - rec["first"]["killed"]
    for file in {m[0] for m in mutate.MUTANTS}:
        assert (ROOT / file).exists()
    assert {"raildelay/validator.py", "raildelay/reconcile.py", "raildelay/sampling.py", "raildelay/payment.py"} <= {
        m[0] for m in mutate.MUTANTS}


@pytest.mark.golden
def test_readme_numbers_come_from_results():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    v = json.loads((ROOT / "results" / "validation.json").read_text(encoding="utf-8"))
    d = json.loads((ROOT / "results" / "detection.json").read_text(encoding="utf-8"))
    assert f"S${v['submitted']['payment'] / 1e6:,.2f} million" in readme
    assert f"S${v['recomputed']['payment'] / 1e6:,.2f} million" in readme
    assert f"{d['summary']['detected']} of {d['summary']['planted']} planted errors" in readme
    assert "{{" not in readme and "}}" not in readme
    assert P.PERIOD_START.isoformat() in readme


@pytest.mark.golden
def test_amounts_quoted_in_the_documents_come_from_a_fresh_run(full):
    """The payment gap splits exactly into four parts, and the documents quote those parts."""
    eff = reconcile.effects(full["totals"]["submitted"], full["adjustments"], by="ref").merge(
        full["adjustments"][["ref", "check"]], on="ref")
    rows_, km_ = eff[~eff["check"].str.startswith("K")], eff[eff["check"].str.startswith("K")]
    hiding, other = rows_[rows_["d_count"] != 0], rows_[rows_["d_count"] == 0]
    assert len(hiding) == 3
    rec = full["totals"]["recomputed"]
    tier_loss = payment.payment(rec["train_km"], 3, rec["delay_minutes"])["payment"] - rec["payment"]
    parts = (hiding["effect_alone"].sum(), other["effect_alone"].sum(), km_["effect_alone"].sum(), -tier_loss)
    assert sum(parts) == pytest.approx(eff.attrs.get("total_effect", rec["payment"] - full["totals"]["submitted"]["payment"]))
    wrong = full["case"].planted.query("error_type == 'E2d_excl_source_wrong'")
    assert (wrong["true_duration_s"] <= P.COUNT_OVER_S).all()        # the documents say none is on a counted delay
    cost = P.PAY["deduction_per_delay_min"] * wrong["d_minutes"].sum()
    readme, update, audit = (re.sub(r"\s+", " ", (ROOT / f).read_text(encoding="utf-8")) for f in
                             ("README.md", "docs/management_update.md", "docs/audit_design.md"))
    largest = f"S${hiding['effect_alone'].abs().max():,.0f}"
    assert f"moves the payment by at most {largest}, because" in readme
    assert f"changes the payment by at most {largest}, because" in update
    assert f"is worth at most {largest} on its own" in audit
    assert f"Other findings: S${-other['effect_alone'].sum():,.0f} of delay-minute" in update
    assert f"S${-km_['effect_alone'].sum():,.0f} from train-km" in update
    assert f"S${cost:,.0f} of it from the 3 hidden exclusions" in readme and f"worth S${cost:,.0f}, because none" in update
    for text in (readme, update):
        assert f"would cost about S${tier_loss / 1e6:,.2f} million" in text or f"about S${tier_loss / 1e6:,.2f} million. The" in text


@pytest.mark.golden
def test_committed_workbook_matches_a_fresh_build(full, tmp_path):
    workbook.build(full["lines"], full["km"], tmp_path / "fresh.xlsx")
    committed = ROOT / "results" / "rail_claim_reconciliation.xlsx"
    old, new = load_workbook(committed), load_workbook(tmp_path / "fresh.xlsx")
    assert old.sheetnames == new.sheetnames
    for ws in new:
        assert list(old[ws.title].iter_rows(values_only=True)) == list(ws.iter_rows(values_only=True)), ws.title
    info = json.loads((ROOT / "results" / "workbook.json").read_text(encoding="utf-8"))
    # nine formulas per incident row, four per day, six per month, three per payment row
    assert info["formula_cells"] == workbook.formula_cells(committed) == 9 * len(full["lines"]) + 4 * 365 + 6 * 12 + 27
