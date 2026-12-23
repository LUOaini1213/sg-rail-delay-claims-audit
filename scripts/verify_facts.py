"""Check every quotation in data/facts.csv against the cached source text (.cache/raw, filled by fetch_sources.py).

A fact is VERIFIED only if every quoted passage (passages are separated by ' || ') is found in the text of its
source after whitespace and quotation marks are normalised. Facts of kind DERIVED or NOT_FOUND stay UNVERIFIED by
convention: a derived figure is this repository's arithmetic, and a NOT_FOUND row records something the public
sources do not say. Writes results/fact_check.json. Exit code 1 if any row's status disagrees with the check.
"""
from __future__ import annotations

import csv
import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache" / "raw"


def normalise(text: str) -> str:
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = text.replace("–", "-").replace("—", "-").replace("\xa0", " ")
    return re.sub(r"\s+", " ", text).strip()


def source_text(path: Path) -> str:
    if path.suffix == ".pdf":
        from pypdf import PdfReader
        return normalise("\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages))
    raw = path.read_bytes().decode("utf-8", "replace")
    raw = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", raw)
    return normalise(html.unescape(re.sub(r"<[^>]+>", " ", raw)))


def main() -> int:
    sources = {r["source_id"]: r for r in csv.DictReader((ROOT / "data" / "sources.csv").open(encoding="utf-8"))}
    facts = list(csv.DictReader((ROOT / "data" / "facts.csv").open(encoding="utf-8")))
    texts: dict[str, str] = {}
    rows, bad = [], []
    for f in facts:
        found = None
        if f["quote"]:
            sid = f["source_id"]
            if sid not in texts:
                texts[sid] = source_text(CACHE / sources[sid]["cache_file"])
            parts = [normalise(q) for q in f["quote"].split(" || ")]
            found = all(q in texts[sid] for q in parts)
        expected = "VERIFIED" if (f["kind"] == "REAL" and found) else "UNVERIFIED"
        if f["kind"] in ("REAL", "DERIVED") and not found:
            bad.append(f"{f['id']}: quotation not found in {f['source_id']}")
        if expected != f["status"]:
            bad.append(f"{f['id']}: status {f['status']} but check gives {expected}")
        rows.append({"id": f["id"], "kind": f["kind"], "status": f["status"], "quote_found": found})
    out = {
        "facts": len(rows),
        "verified": sum(r["status"] == "VERIFIED" for r in rows),
        "unverified": sum(r["status"] == "UNVERIFIED" for r in rows),
        "unverified_derived": sum(r["kind"] == "DERIVED" for r in rows),
        "unverified_not_found": sum(r["kind"] == "NOT_FOUND" for r in rows),
        "sources_cited": len({f["source_id"] for f in facts if f["source_id"]}),
        "problems": bad,
        "rows": rows,
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "fact_check.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"{out['verified']} VERIFIED, {out['unverified']} UNVERIFIED, {len(bad)} problems")
    for b in bad:
        print("  ", b)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
