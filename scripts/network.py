"""The institutional holding network, built on split- and unit-immune weights.

Reported share counts change when a company splits, and reported values are
sometimes in thousands. Both problems vanish if a filer's position is
expressed as its share of all 13F-reported shares of that security in that
quarter: a split multiplies every holder's count equally and cancels, and no
unit is involved. That fraction is the edge weight throughout.

Two networks are built from it.

*Co-holding.* Cosine similarity between two securities' vectors of holder
weights. High when the same institutions hold both in similar proportion.
This is an ownership-structure network, and unlike a correlation network it
is built from who holds what, not from how prices moved.

*Co-flow.* The same, on quarter-over-quarter changes in weight. High when
the same institutions move into or out of two securities together. This is
the closest thing in public data to a transaction-flow network over these
names.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd

OUT = Path("results"); OUT.mkdir(exist_ok=True)


def weights(h: pd.DataFrame) -> dict:
    """period -> DataFrame (filer x ticker) of within-ticker share fractions."""
    w = {}
    for per, g in h.groupby("period"):
        m = g.pivot_table(index="cik", columns="ticker", values="w",
                          aggfunc="sum", fill_value=0.0)
        tot = m.sum(axis=0).replace(0, np.nan)
        w[per] = m.div(tot, axis=1).fillna(0.0)
    return w


def cosine(m: pd.DataFrame) -> pd.DataFrame:
    x = m.to_numpy(dtype=float)
    n = np.linalg.norm(x, axis=0)
    n[n == 0] = np.nan
    c = (x.T @ x) / np.outer(n, n)
    return pd.DataFrame(c, index=m.columns, columns=m.columns)


def main() -> None:
    h = pd.read_csv("data/panels/holdings_clean.csv", parse_dates=["period"])
    W = weights(h)
    periods = sorted(W)
    print(f"{len(periods)} periods, "
          f"{len(set().union(*[set(w.index) for w in W.values()])):,} distinct filers")

    # concentration, as a descriptive check that the weights behave
    last = W[periods[-1]]
    hhi = (last ** 2).sum(axis=0).sort_values()
    print(f"\nholder concentration (sum of squared weights, {periods[-1].date()}):")
    print(f"  most dispersed: " + ", ".join(f"{t} {v:.4f}" for t, v in hhi.head(3).items()))
    print(f"  most concentrated: " + ", ".join(f"{t} {v:.4f}" for t, v in hhi.tail(3).items()))
    print(f"  implied effective holders: median {1/hhi.median():.0f}")

    co = cosine(last)
    tickers = list(co.index)
    iu = np.triu_indices(len(tickers), 1)
    vals = co.to_numpy()[iu]
    print(f"\nco-holding similarity, {periods[-1].date()}: "
          f"median {np.nanmedian(vals):.3f}, "
          f"10th {np.nanpercentile(vals,10):.3f}, 90th {np.nanpercentile(vals,90):.3f}")
    co.to_csv(OUT / "coholding_last.csv")

    # co-flow: change in weight between consecutive periods
    flows = []
    for a, b in zip(periods, periods[1:]):
        wa, wb = W[a].align(W[b], join="outer", fill_value=0.0)
        flows.append((b, (wb - wa)))
    fl = pd.concat([d for _, d in flows], keys=[p for p, _ in flows])
    cf = cosine(fl.reset_index(drop=True))
    v2 = cf.to_numpy()[iu]
    print(f"co-flow similarity (7 intervals pooled): "
          f"median {np.nanmedian(v2):.3f}, "
          f"10th {np.nanpercentile(v2,10):.3f}, 90th {np.nanpercentile(v2,90):.3f}")
    cf.to_csv(OUT / "coflow.csv")

    pd.DataFrame({"ticker": tickers, "hhi": hhi.reindex(tickers).to_numpy()}
                 ).to_csv(OUT / "concentration.csv", index=False)
    print(f"\nwrote co-holding and co-flow matrices for {len(tickers)} tickers")


if __name__ == "__main__":
    main()
