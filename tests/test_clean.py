"""The three distortions, each reproduced and each required to be removed."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import holdings
from finint.clean import add_weights, clean, repair_units


def test_weights_sum_to_one_per_security():
    w = add_weights(holdings())
    s = w.groupby(["period", "ticker"])["w"].sum()
    assert np.allclose(s.to_numpy(), 1.0)


def test_a_split_does_not_move_any_weight():
    """A two-for-one split doubles every holder's count and must cancel."""
    h = holdings()
    before = add_weights(h).set_index(["cik", "ticker"])["w"]
    split = h.copy()
    m = split.ticker == "AAA"
    split.loc[m, "shares"] *= 2          # every holder of AAA, equally
    after = add_weights(split).set_index(["cik", "ticker"])["w"]
    assert np.allclose(before.sort_index().to_numpy(),
                       after.sort_index().to_numpy())


def test_value_reported_in_thousands_is_repaired():
    h = holdings()
    victim = h.index[:5]
    h.loc[victim, "value"] /= 1000.0
    out, stats = repair_units(h)
    assert stats["repaired"] == 5
    assert np.allclose(out.loc[victim, "value"],
                       out.loc[victim, "shares"] * 100.0)


def test_an_implausible_row_is_dropped_not_repaired():
    h = holdings()
    h.loc[h.index[0], "value"] *= 7.0            # no unit explains this
    out, stats = repair_units(h)
    assert stats["dropped"] == 1
    assert len(out) == len(h) - 1


def test_a_wrong_external_price_cannot_affect_anything():
    """Regression test for the SanDisk defect.

    An earlier cleaner validated rows against a cached price series. That
    series was wrong by a constant factor of eight for one security, and the
    filter deleted 99.7% of its rows. Nothing here reads an external price,
    so scaling a whole cell's prices must leave the output identical.
    """
    base, _ = clean(holdings(price=100.0))
    skewed, _ = clean(holdings(price=800.0))     # same shares, 8x the price
    assert np.allclose(base["w"].to_numpy(), skewed["w"].to_numpy())


def test_clean_rejects_nonpositive_rows():
    h = holdings()
    h.loc[h.index[0], "shares"] = 0
    h.loc[h.index[1], "value"] = 0
    out, _ = clean(h)
    assert len(out) == len(h) - 2
