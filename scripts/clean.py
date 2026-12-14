"""Repair reported-value units without trusting an external price series.

Two problems in the raw filings: roughly six per cent of rows report VALUE in
thousands of dollars rather than whole dollars, and share counts are as filed,
so a later split changes them with no money moving.

The first version of this module validated each row against a cached price
series. That was the wrong design. The cache's SanDisk series turns out to be
wrong by a constant factor of exactly eight in every period, and the filter
duly discarded 99.7% of SanDisk rows for disagreeing with it -- 5,028 rows cut
to 13, which then looked like an implausible ownership concentration rather
than like missing data. An external series used as ground truth propagates its
own errors as silent deletions.

The filings are internally consistent enough to police themselves. Within one
(period, ticker) cell thousands of filers independently report value and
shares for the same security on the same date, so the median implied price
across them is a far better reference than any outside source. A row
reporting in thousands sits three orders of magnitude below that median,
which no genuine disagreement does.

Splits need no handling at all: every network weight here is a filer's share
of all reported shares of a security, and a split multiplies every holder
equally and cancels.
"""
from __future__ import annotations
import glob
from pathlib import Path
import numpy as np, pandas as pd
import sys
from pathlib import Path
# -I (used because these scripts read downloaded data) drops the script
# directory from sys.path, so the package root is added back here.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finint.clean import TOL, clean as clean_panel



def main() -> None:
    frames = [pd.read_csv(f) for f in sorted(glob.glob("data/panels/holdings_*.csv"))
              if "all" not in f and "clean" not in f]
    h = pd.concat(frames, ignore_index=True)
    h["period"] = pd.to_datetime(h["period"], format="%d-%b-%Y")
    h, stats = clean_panel(h)
    print(f"rows {stats['rows']:,}: repaired from thousands "
          f"{stats['repaired']:,} ({100*stats['repaired']/stats['rows']:.2f}%), "
          f"dropped as implausible {stats['dropped']:,} "
          f"({100*stats['dropped']/stats['rows']:.2f}%)")

    cov = h.groupby(["period", "ticker"]).agg(filers=("cik", "size"),
                                              shares=("shares", "sum"))
    thin = cov[cov.filers < 100]
    print(f"\n(period, ticker) cells: {len(cov)}; with fewer than 100 filers: {len(thin)}")
    if len(thin):
        print("  " + ", ".join(f"{t} {p.date()} n={int(v)}"
                               for (p, t), v in thin.filers.items())[:300])
    h.to_csv("data/panels/holdings_clean.csv", index=False)
    print(f"\nwrote {len(h):,} rows, {h.cik.nunique():,} filers, "
          f"{h.ticker.nunique()} tickers, {h.period.nunique()} periods")
    per = h.groupby("period").agg(rows=("w", "size"), filers=("cik", "nunique"),
                                  tickers=("ticker", "nunique"))
    print(per.to_string())


if __name__ == "__main__":
    main()
