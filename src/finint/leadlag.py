"""Granger networks, reimplemented to match the companion causal study.

This duplicates functionality that lives in the Causal Inference Research
project, because this study must run without it. It is therefore pinned to
that project's published result: on the same 78-name, 2,513-day panel,
removing one component must leave exactly 105 surviving directed pairs.
``tests/test_leadlag.py`` asserts it.

That pin caught the one thing about this procedure that is easy to get wrong
and impossible to notice. Components can be removed from the covariance
matrix or from the correlation matrix, and the choice is not cosmetic:
covariance leaves 193 surviving edges where correlation leaves 105. Return
variances differ enough across names that the first covariance component is
partly a volatility ranking rather than the common factor. The published
method standardises first, and so does this.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as _st

__all__ = ["remove_factors", "granger_p", "benjamini_hochberg", "granger_edges"]


def remove_factors(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """Project out the k leading components, on the correlation scale."""
    if k == 0:
        return df
    a = df.to_numpy(dtype=float)
    mu, sd = a.mean(axis=0), a.std(axis=0, ddof=1)
    sd = np.where(sd == 0, np.nan, sd)
    z = (a - mu) / sd
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    s = s.copy()
    s[:k] = 0.0
    return pd.DataFrame(((u * s) @ vt) * sd, index=df.index, columns=df.columns)


def _lagged(x: np.ndarray, p: int) -> np.ndarray:
    return np.column_stack([x[p - i - 1: len(x) - i - 1] for i in range(p)])


def granger_p(source: np.ndarray, target: np.ndarray, lags: int = 3) -> float:
    """p-value for: the past of source improves a forecast of target."""
    y = target[lags:]
    own = _lagged(target, lags)
    full = np.column_stack([np.ones(len(y)), own, _lagged(source, lags)])
    rest = np.column_stack([np.ones(len(y)), own])
    r1 = y - full @ np.linalg.lstsq(full, y, rcond=None)[0]
    r0 = y - rest @ np.linalg.lstsq(rest, y, rcond=None)[0]
    ss1, ss0 = float(r1 @ r1), float(r0 @ r0)
    df2 = len(y) - full.shape[1]
    if ss1 <= 0 or df2 <= 0:
        return 1.0
    f = ((ss0 - ss1) / lags) / (ss1 / df2)
    return float(_st.f.sf(f, lags, df2))


def benjamini_hochberg(pvalues, q: float = 0.05) -> np.ndarray:
    """Step-up FDR control. Returns a boolean mask of rejections."""
    p = np.asarray(pvalues, dtype=float)
    n = len(p)
    order = np.argsort(p)
    below = p[order] <= q * np.arange(1, n + 1) / n
    keep = np.zeros(n, dtype=bool)
    if below.any():
        keep[order[: int(np.max(np.flatnonzero(below))) + 1]] = True
    return keep


def granger_edges(df: pd.DataFrame, n_factors: int = 1, lags: int = 3,
                  q: float = 0.05) -> set[tuple[str, str]]:
    """Directed (source, target) pairs surviving FDR control."""
    r = remove_factors(df, n_factors).to_numpy(dtype=float)
    names = list(df.columns)
    pv, idx = [], []
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j:
                pv.append(granger_p(r[:, i], r[:, j], lags))
                idx.append((i, j))
    keep = benjamini_hochberg(pv, q)
    return {(names[i], names[j]) for (i, j), s in zip(idx, keep) if s}
