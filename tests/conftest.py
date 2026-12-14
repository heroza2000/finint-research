"""Fixtures with known answers."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

SEEDS = (3, 17, 2026)


@pytest.fixture(params=SEEDS)
def rng(request):
    return np.random.default_rng(request.param)


def holdings(n_filers=40, tickers=("AAA", "BBB"), price=100.0, seed=0):
    """A clean filing panel: every row in dollars, one period."""
    r = np.random.default_rng(seed)
    rows = []
    for t in tickers:
        for i in range(n_filers):
            sh = float(r.integers(1_000, 1_000_000))
            rows.append({"period": pd.Timestamp("2026-06-30"), "cik": f"C{i:04d}",
                         "ticker": t, "shares": sh, "value": sh * price})
    return pd.DataFrame(rows)
