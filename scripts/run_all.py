"""Rebuild every table in results/ from the raw archives, in order.

Each stage is a separate process so that a failure names itself, and so that
the 151MB intermediate panel is written once and read by the three analyses
rather than held in memory across all of them.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGES = [
    ("fetch.py", "download the SEC archives"),
    ("extract_cli.py", "map issuers and extract the 84 tickers"),
    ("clean.py", "repair units, drop implausible rows, compute weights"),
    ("network.py", "co-holding and co-flow matrices, concentration"),
    ("analyse.py", "component sweep and residual pairs"),
    ("null_coholding.py", "permutation null, 200 draws"),
    ("crosscheck.py", "ownership residual against the return network"),
    ("report.py", "write FINDINGS.txt"),
]


def main() -> int:
    for script, what in STAGES:
        print(f"\n=== {script}: {what} ===", flush=True)
        r = subprocess.run([sys.executable, "-I", str(HERE / script)])
        if r.returncode != 0:
            print(f"\n{script} failed with code {r.returncode}", file=sys.stderr)
            return r.returncode
    print("\nAll stages complete. See FINDINGS.txt.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
