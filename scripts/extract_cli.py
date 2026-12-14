"""Extract the 84 tickers' holdings from each archive."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finint.extract import main

if __name__ == "__main__":
    raise SystemExit(main() or 0)
