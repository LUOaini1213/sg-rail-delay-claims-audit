"""Download every source in data/sources.csv into .cache/raw (git-ignored) and write data/sources_manifest.csv.

Needs the network. Nothing downloaded is committed: the manifest records the size and SHA-256 of each file so that a
later reader can tell whether a page has changed since it was read.
Usage: python scripts/fetch_sources.py [--date YYYY-MM-DD]
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache" / "raw"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Safari/537.36"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=dt.date.today().isoformat())
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader((ROOT / "data" / "sources.csv").open(encoding="utf-8")))
    out = []
    for r in rows:
        req = urllib.request.Request(r["url"], headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = resp.read()
        (CACHE / r["cache_file"]).write_bytes(body)
        out.append({"source_id": r["source_id"], "url": r["url"], "bytes": len(body),
                    "sha256": hashlib.sha256(body).hexdigest(), "accessed": args.date})
        print(r["source_id"], len(body))
        time.sleep(1.0)
    with (ROOT / "data" / "sources_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()
