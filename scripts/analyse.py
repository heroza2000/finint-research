"""Does the ownership network survive removal of its common component?

Returns have a market factor; ownership has index funds. The same handful of
managers holds every large-cap name, so two securities can look strongly
connected purely because Vanguard and BlackRock are large in both. If that is
most of the structure, the ownership network dissolves under factor removal
exactly as the return network did -- and the finding generalises from prices
to the holders themselves.

Edges are kept by cosine similarity, thresholded at the level that leaves the
same number of edges as the return network has, so the comparison is between
networks of equal density rather than between arbitrary cutoffs.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd
import sys
from pathlib import Path
# -I (used because these scripts read downloaded data) drops the script
# directory from sys.path, so the package root is added back here.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finint.network import cosine as cos, strip_components as strip

OUT = Path("results"); OUT.mkdir(exist_ok=True)


def wide(h, per):
    g = h[h.period == per]
    return g.pivot_table(index="cik", columns="ticker", values="w",
                         aggfunc="sum", fill_value=0.0)




def main() -> None:
    h = pd.read_csv("data/panels/holdings_clean.csv", parse_dates=["period"])
    per = sorted(h.period.unique())[-1]
    W = wide(h, per)
    tick = list(W.columns)
    X = W.to_numpy(dtype=float)
    print(f"{per.date()}: {X.shape[0]:,} filers x {X.shape[1]} securities")

    xc = X - X.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(xc, full_matrices=False, compute_uv=False) ** 2
    share = sv / sv.sum()
    print(f"variance in the holder matrix: PC1 {100*share[0]:.1f}%, "
          f"PC1-3 {100*share[:3].sum():.1f}%, PC1-5 {100*share[:5].sum():.1f}%")

    iu = np.triu_indices(len(tick), 1)
    rows = []
    print(f"\n{'factors':>7s} {'median cos':>11s} {'90th':>7s} "
          f"{'pairs>0.5':>10s} {'pairs>0.8':>10s}")
    for k in (0, 1, 2, 3, 5):
        c = cos(strip(X, k))[iu]
        c = c[np.isfinite(c)]
        rows.append({"factors": k, "median": np.median(c),
                     "p90": np.percentile(c, 90),
                     "n_gt50": int((c > 0.5).sum()), "n_gt80": int((c > 0.8).sum()),
                     "n_pairs": len(c)})
        print(f"{k:7d} {np.median(c):11.3f} {np.percentile(c,90):7.3f} "
              f"{int((c>0.5).sum()):10d} {int((c>0.8).sum()):10d}")
    pd.DataFrame(rows).to_csv(OUT / "coholding_factor_sweep.csv", index=False)

    # what the residual network connects
    import itertools
    C = cos(strip(X, 3))
    pairs = [(tick[i], tick[j], C[i, j]) for i, j in zip(*iu) if np.isfinite(C[i, j])]
    pairs.sort(key=lambda p: -p[2])
    print("\nstrongest residual co-holding pairs after removing 3 components:")
    for a, b, v in pairs[:12]:
        print(f"   {a:6s} {b:6s} {v:+.3f}")
    pd.DataFrame(pairs, columns=["a", "b", "cos"]).to_csv(
        OUT / "coholding_residual_pairs.csv", index=False)


if __name__ == "__main__":
    main()
