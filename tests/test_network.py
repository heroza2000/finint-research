"""Component removal and similarity, against constructed answers."""
from __future__ import annotations

import numpy as np

from finint.network import cosine, strip_components, variance_shares


def test_identical_columns_are_perfectly_similar(rng):
    x = rng.normal(size=(200, 1))
    m = np.column_stack([x, x, -x])
    c = cosine(m)
    assert c[0, 1] == pytest_approx(1.0)
    assert c[0, 2] == pytest_approx(-1.0)


def pytest_approx(v, tol=1e-9):
    import pytest
    return pytest.approx(v, abs=tol)


def test_stripping_zero_components_changes_nothing(rng):
    x = rng.normal(size=(100, 6))
    assert np.array_equal(strip_components(x, 0), x)


def test_a_pure_common_component_is_removed_entirely(rng):
    """Columns that are one shared factor plus a per-column scale."""
    f = rng.normal(size=(400, 1))
    loadings = rng.uniform(0.5, 2.0, size=(1, 8))
    x = f @ loadings
    out = strip_components(x, 1)
    assert np.abs(out).max() < 1e-8


def test_variance_shares_sum_to_one(rng):
    s = variance_shares(rng.normal(size=(300, 10)))
    assert s.sum() == pytest_approx(1.0, 1e-10)
    assert (np.diff(s) <= 1e-12).all(), "components must be ordered"


def test_blocks_emerge_once_the_common_component_is_gone(rng):
    """Two groups sharing a market factor plus a group factor each.

    Raw, every pair looks alike because of the shared factor. The group
    structure is only visible after it is removed -- which is the whole
    argument of the study in miniature.
    """
    n = 600
    market = rng.normal(size=(n, 1))
    g1, g2 = rng.normal(size=(n, 1)), rng.normal(size=(n, 1))
    cols = [3 * market + g1 + 0.1 * rng.normal(size=(n, 1)) for _ in range(4)]
    cols += [3 * market + g2 + 0.1 * rng.normal(size=(n, 1)) for _ in range(4)]
    x = np.hstack(cols)

    raw = cosine(x)
    between_raw = raw[:4, 4:].mean()
    assert between_raw > 0.8, "the shared factor should make everything look alike"

    res = cosine(strip_components(x, 1))
    within = (res[:4, :4].sum() - 4) / 12
    between = res[:4, 4:].mean()
    assert within > 0.5 > between



def test_strip_components_deliberately_does_not_standardise(rng):
    """The asymmetry with leadlag.remove_factors is intentional.

    Holder columns each sum to one across filers, so they are already
    commensurable and standardising would change what a share means. Returns
    are not, which is why that module standardises and this one must not.

    The two are not interchangeable: on columns whose variances differ, this
    function and a standardising version give materially different residuals.
    A silent change here would reintroduce the error CLAUDE.md rule 4
    describes, with nothing to catch it.
    """
    n = 800
    f = rng.normal(size=(n, 1))
    scales = np.array([0.01, 0.05, 1.0, 5.0, 50.0])
    x = np.hstack([s * (f + 0.4 * rng.normal(size=(n, 1))) for s in scales])

    plain = strip_components(x, 1)

    sd = x.std(axis=0, ddof=1)
    standardised = strip_components((x - x.mean(axis=0)) / sd, 1) * sd

    rel = np.abs(plain - standardised).std(axis=0) / sd
    assert rel.max() > 0.1, "the two scales must not coincide"
    assert np.allclose(plain.mean(axis=0), 0, atol=1e-9)
