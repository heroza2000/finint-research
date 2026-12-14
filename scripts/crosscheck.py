"""Does the ownership network explain the price network, or vice versa?

Both dissolve under their own common component. The question left is whether
what survives in one has anything to do with what survives in the other: if
the same institutions hold two securities together beyond index exposure,
does information also appear to pass between their prices?

The Granger machinery is reimplemented here rather than imported, because the
causal project is not on this machine; it is checked against that project's
published figure of 105 surviving pairs at one factor.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats as st
import sys
from pathlib import Path
# -I (used because these scripts read downloaded data) drops the script
# directory from sys.path, so the package root is added back here.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finint.leadlag import (benjamini_hochberg as bh, granger_edges,
                            granger_p, remove_factors)

LAGS = 3







def main() -> None:
    px = pd.read_csv("data/close_wide.csv", index_col=0, parse_dates=True)
    cnt = px.notna().sum()
    px = px[cnt[cnt == cnt.max()].index].dropna()
    rets = np.log(px).diff().dropna()
    print(f"returns panel: {rets.shape[1]} names, {rets.shape[0]} days")
    e1 = granger_edges(rets, 1)
    print(f"  1 factor  -> {len(e1)} directed edges   (causal paper reports 105 -- must match)")
    e5 = granger_edges(rets, 5)
    print(f"  5 factors -> {len(e5)} directed edges")

    co = pd.read_csv("results/coholding_vs_null.csv")
    common = sorted(set(rets.columns) & set(co.a) | set(rets.columns) & set(co.b))
    co = co[co.a.isin(rets.columns) & co.b.isin(rets.columns)].copy()
    und5 = {frozenset(e) for e in e5}
    und1 = {frozenset(e) for e in e1}
    co["ret_edge_5"] = [frozenset((a, b)) in und5 for a, b in zip(co.a, co.b)]
    co["ret_edge_1"] = [frozenset((a, b)) in und1 for a, b in zip(co.a, co.b)]
    print(f"\npairs in both panels: {len(co)}")
    for col, lab in (("ret_edge_1", "1 factor"), ("ret_edge_5", "5 factors")):
        g = co.groupby(col)["cos"].agg(["size", "mean", "median"])
        if True in g.index and False in g.index:
            u = st.mannwhitneyu(co.loc[co[col], "cos"], co.loc[~co[col], "cos"],
                                alternative="two-sided")
            print(f"  residual co-holding, return edge removed at {lab}:")
            print(f"    with edge    n={int(g.loc[True,'size']):4d}  "
                  f"mean {g.loc[True,'mean']:+.4f}  median {g.loc[True,'median']:+.4f}")
            print(f"    without edge n={int(g.loc[False,'size']):4d}  "
                  f"mean {g.loc[False,'mean']:+.4f}  median {g.loc[False,'median']:+.4f}")
            print(f"    Mann-Whitney p = {u.pvalue:.3f}")
    co.to_csv("results/coholding_vs_returns.csv", index=False)


if __name__ == "__main__":
    main()
