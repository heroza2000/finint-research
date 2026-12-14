"""Download the SEC Form 13F structured data sets.

SEC's Fair Access policy requires a declared contact in the User-Agent, and
rejects requests without one. Set SEC_CONTACT to an organisation name and a
monitored address:

    export SEC_CONTACT="Example Research research@example.com"

The archives are keyed by *filing window*, not by reporting period, and each
contains a long tail of late and amended filings going back years. Extraction
keeps only 13F-HR originals whose reporting period is the window's dominant
one, and only the latest filing per (CIK, period).
"""
from __future__ import annotations

import os
import sys
import time
import urllib.request
from pathlib import Path

WINDOWS = [
    "01sep2024-30nov2024", "01dec2024-28feb2025", "01mar2025-31may2025",
    "01jun2025-31aug2025", "01sep2025-30nov2025", "01dec2025-28feb2026",
    "01mar2026-31may2026", "2026q3",
]
BASE = "https://www.sec.gov/files/structureddata/data/form-13f-data-sets"
OUT = Path("data/raw")


def main() -> int:
    contact = os.environ.get("SEC_CONTACT", "").strip()
    if not contact or "@" not in contact:
        print("Set SEC_CONTACT to 'Organisation Name contact@example.com'.\n"
              "SEC's Fair Access policy requires a declared contact and\n"
              "rejects requests without one.", file=sys.stderr)
        return 2

    OUT.mkdir(parents=True, exist_ok=True)
    for w in WINDOWS:
        dest = OUT / f"{w}.zip"
        if dest.exists():
            print(f"{dest.name}: present, skipping")
            continue
        req = urllib.request.Request(f"{BASE}/{w}_form13f.zip",
                                     headers={"User-Agent": contact})
        with urllib.request.urlopen(req, timeout=180) as r:
            dest.write_bytes(r.read())
        print(f"{dest.name}: {dest.stat().st_size / 1e6:.0f} MB")
        time.sleep(0.5)          # SEC asks for no more than 10 requests/second
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
