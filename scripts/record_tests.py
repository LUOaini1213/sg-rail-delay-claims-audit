"""Count the collected tests and record the number in results/tests.json (read by build_docs.py).

The README states this count, and one test checks that the README is current, so the count is taken from
collection rather than from a finished run. Run the suite itself afterwards: python -m pytest -q
--check compares the recorded number with the collection and writes nothing (used by CI).
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    proc = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"],
                          cwd=ROOT, capture_output=True, text=True)
    match = re.search(r"(\d+) tests? collected", proc.stdout)
    if proc.returncode != 0 or not match:
        print(proc.stdout[-1500:])
        return 1
    out = {"collected": int(match.group(1))}
    if "--check" in sys.argv[1:]:
        recorded = json.loads((ROOT / "results" / "tests.json").read_text(encoding="utf-8"))
        print(f"recorded {recorded['collected']}, collected {out['collected']}")
        return 0 if recorded == out else 1
    (ROOT / "results" / "tests.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
