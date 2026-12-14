"""Granger machinery, pinned to the companion study's published figure."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from finint.leadlag import (benjamini_hochberg, granger_edges, granger_p,
                            remove_factors)

PANEL = Path(__file__).resolve().parents[1] / "data" / "close_wide.csv"


def test_benjamini_hochberg_rejects_nothing_under_the_null(rng):
    p = rng.uniform(size=5000)
    assert benjamini_hochberg(p, 0.05).sum() <= 10


def test_benjamini_hochberg_finds_planted_signal(rng):
    p = np.concatenate([rng.uniform(size=1000), np.full(50, 1e-8)])
    keep = benjamini_hochberg(p, 0.05)
    assert keep[-50:].all()
    assert keep[:1000].sum() <= 5


def test_granger_detects_a_planted_link(rng):
    n = 3000
    x = rng.normal(size=n)
    y = np.zeros(n)
    for t in range(2, n):
        y[t] = 0.5 * x[t - 1] + rng.normal(scale=0.4)
    assert granger_p(x, y) < 1e-6
    assert granger_p(y, x) > 0.01, "the link must not appear in reverse"


def test_granger_finds_nothing_between_independent_series(rng):
    n = 3000
    assert granger_p(rng.normal(size=n), rng.normal(size=n)) > 0.01


def test_remove_factors_is_identity_at_zero(rng):
    df = pd.DataFrame(rng.normal(size=(200, 5)))
    assert np.array_equal(remove_factors(df, 0).to_numpy(), df.to_numpy())


def test_remove_factors_works_on_the_correlation_scale(rng):
    """Scale is not cosmetic: covariance and correlation disagree.

    Columns here share one factor but have wildly different variances. On the
    correlation scale the shared factor is the first component and comes out
    cleanly; on the covariance scale the first component is dominated by the
    loudest column instead. The published method standardises, and the real
    panel shows the cost of not doing so -- 193 surviving edges against 105.
    """
    n = 800
    f = rng.normal(size=n)
    scales = np.array([0.01, 0.05, 1.0, 5.0, 50.0])
    df = pd.DataFrame({i: s * (f + 0.3 * rng.normal(size=n))
                       for i, s in enumerate(scales)})
    res = remove_factors(df, 1).to_numpy()
    rel = np.abs(res).std(axis=0) / scales
    assert rel.max() / rel.min() < 3.0, "residual should be scale-balanced"


@pytest.mark.skipif(not PANEL.exists(),
                    reason="price panel absent; see README under Data")
def test_reproduces_the_published_105_edges():
    """The pin. SSRN 7822378 reports 105 surviving pairs at one factor."""
    px = pd.read_csv(PANEL, index_col=0, parse_dates=True)
    cnt = px.notna().sum()
    px = px[cnt[cnt == cnt.max()].index].dropna()
    rets = np.log(px).diff().dropna()
    assert rets.shape == (2513, 78)
    assert len(granger_edges(rets, n_factors=1)) == 105
