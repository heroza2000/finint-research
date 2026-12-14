"""Co-holding structure, and what remains once index exposure is removed.

The same few managers hold every large-cap name, so two securities look
strongly connected simply because Vanguard and BlackRock are large in both.
On 2026Q2 the first component of the holder matrix carries 78.5% of its
variance, against 42.8% for the market factor in returns on the same scale
(80.3% and 37.7% once each is standardised). Removing one component takes the
median pairwise similarity from 0.849 to -0.030 and collapses pairs above 0.8
from 2,133 to four.

``variance_shares`` and ``strip_components`` work on the covariance scale,
which is what the weights here call for: each column already sums to one
across filers, so they are commensurable, and standardising per security
would change what a filer's share means. Returns are not commensurable that
way, which is why ``leadlag.remove_factors`` standardises and this does not.
The distinction is not cosmetic -- see that module.

So the question is never what the raw network looks like. It is what is left.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["holder_matrix", "strip_components", "cosine", "variance_shares"]


def holder_matrix(h: pd.DataFrame, period) -> pd.DataFrame:
    """Filers down the rows, securities across the columns, weights inside."""
    g = h[h["period"] == period]
    if g.empty:
        raise ValueError(f"no holdings for period {period!r}")
    return g.pivot_table(index="cik", columns="ticker", values="w",
                         aggfunc="sum", fill_value=0.0)


def variance_shares(x: np.ndarray) -> np.ndarray:
    """Share of variance on each component, holders centred."""
    z = x - x.mean(axis=0, keepdims=True)
    s = np.linalg.svd(z, full_matrices=False, compute_uv=False) ** 2
    return s / s.sum()


def strip_components(x: np.ndarray, k: int) -> np.ndarray:
    """Remove the k leading components across holders."""
    if k == 0:
        return np.asarray(x, dtype=float)
    z = np.asarray(x, dtype=float)
    z = z - z.mean(axis=0, keepdims=True)
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    s = s.copy()
    s[:k] = 0.0
    return (u * s) @ vt


def cosine(x: np.ndarray) -> np.ndarray:
    """Pairwise cosine similarity between columns; NaN for a zero column."""
    x = np.asarray(x, dtype=float)
    n = np.linalg.norm(x, axis=0)
    n = np.where(n == 0, np.nan, n)
    return (x.T @ x) / np.outer(n, n)
