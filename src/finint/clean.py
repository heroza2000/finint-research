"""Turning raw 13F rows into weights that nothing can distort.

Three properties of the filings make naive aggregation wrong, and each is
handled here rather than downstream.

**Units.** Roughly six per cent of rows report VALUE in thousands of dollars
rather than whole dollars, a survival of the pre-2023 convention. Those
filers are a negligible share of reported value and a large share of reported
*shares*, so an aggregate computed as sum(value)/sum(shares) is badly biased:
on 2026Q2 it put Apple's implied price at 58% of its close while 95.7% of
individual filers had it right.

**Splits.** Share counts are as filed. A two-for-one split doubles every
holder's count with no money moving, which a flow study reads as a universal
doubling of position.

**External price series are not ground truth.** An earlier version validated
each row against a cached price panel. That panel's SanDisk series is wrong
by a constant factor of exactly eight in every period, and the filter duly
discarded 99.7% of SanDisk rows for disagreeing with it -- 5,028 rows cut to
13, which then presented as implausible ownership concentration rather than
as missing data. A reference series used as truth propagates its own errors
as silent deletions.

The filings police themselves. Within one (period, ticker) cell thousands of
filers independently report the same security on the same date, so the median
implied price across them is a better reference than any outside source, and
it costs nothing. A row reporting in thousands sits three orders of magnitude
below that median, which no honest disagreement does.

The weight that leaves here is a filer's share of all reported shares of a
security in that quarter. A split multiplies every holder equally and
cancels; no unit enters it at all.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["TOL", "repair_units", "add_weights", "clean"]

#: A row must sit within this factor of its cell's median implied price.
TOL = 3.0


def _implied_vs_median(h: pd.DataFrame) -> pd.Series:
    implied = h["value"] / h["shares"]
    med = implied.groupby([h["period"], h["ticker"]]).transform("median")
    return implied / med


def repair_units(h: pd.DataFrame, tol: float = TOL) -> tuple[pd.DataFrame, dict]:
    """Multiply thousands-reported values by 1000; drop the implausible rest."""
    h = h.copy()
    r = _implied_vs_median(h)
    in_k = (r > 1 / (1000 * tol)) & (r < tol / 1000)
    h.loc[in_k, "value"] = h.loc[in_k, "value"] * 1000.0
    r2 = _implied_vs_median(h)
    keep = (r2 > 1 / tol) & (r2 < tol)
    stats = {"rows": len(h), "repaired": int(in_k.sum()), "dropped": int((~keep).sum())}
    return h[keep].copy(), stats


def add_weights(h: pd.DataFrame) -> pd.DataFrame:
    """Each filer's share of all reported shares of that security that quarter."""
    h = h.copy()
    tot = h.groupby(["period", "ticker"])["shares"].transform("sum")
    h["w"] = h["shares"] / tot
    return h


def clean(h: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    h = h[(h["shares"] > 0) & (h["value"] > 0)]
    h, stats = repair_units(h)
    return add_weights(h), stats
