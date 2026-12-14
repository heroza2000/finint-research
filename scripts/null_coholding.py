"""Is the residual ownership network above chance?

After the index component is removed, 61 pairs still exceed 0.5 similarity
and a few exceed 0.8. Some are interpretable (the mega-cap technology
cluster); others, AMGN-DHI and GLW-WFC among them, are not. A null is needed
before any of it is called structure.

The null permutes each filer's weight vector across securities. That keeps
every filer's size and the shape of its position distribution exactly, and
destroys only *which* securities it chose to hold together -- which is
precisely the thing the co-holding network claims to measure.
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

DRAWS, K = 200, 3




def main() -> None:
    h = pd.read_csv("data/panels/holdings_clean.csv", parse_dates=["period"])
    per = sorted(h.period.unique())[-1]
    W = h[h.period == per].pivot_table(index="cik", columns="ticker", values="w",
                                       aggfunc="sum", fill_value=0.0)
    tick = list(W.columns); X = W.to_numpy(dtype=float)
    iu = np.triu_indices(len(tick), 1)

    obs = cos(strip(X, K))[iu]
    obs = np.where(np.isfinite(obs), obs, 0.0)

    rng = np.random.default_rng(20261214)
    stats = {"n_gt50": [], "n_gt80": [], "max": []}
    null_pairs = np.zeros((DRAWS, len(obs)))
    for d in range(DRAWS):
        P = np.empty_like(X)
        for i in range(X.shape[0]):
            P[i] = rng.permutation(X[i])
        c = cos(strip(P, K))[iu]
        c = np.where(np.isfinite(c), c, 0.0)
        null_pairs[d] = c
        stats["n_gt50"].append(int((c > 0.5).sum()))
        stats["n_gt80"].append(int((c > 0.8).sum()))
        stats["max"].append(float(c.max()))
    summary = []
    for k, v in stats.items():
        a = np.array(v, dtype=float)
        o = {"n_gt50": int((obs > 0.5).sum()), "n_gt80": int((obs > 0.8).sum()),
             "max": float(obs.max())}[k]
        p = (1 + int((a >= o).sum())) / (DRAWS + 1)
        summary.append({"statistic": k, "observed": o, "null_mean": a.mean(),
                        "null_sd": a.std(ddof=1), "null_max": a.max(),
                        "draws": DRAWS, "components_removed": K, "p": p})
        print(f"  {k:7s} observed {o:8.3f} | null mean {a.mean():8.3f} "
              f"sd {a.std(ddof=1):6.3f} max {a.max():8.3f} | p = {p:.4f}")
    # Persisted so that every figure quoted in the paper has a row behind it.
    pd.DataFrame(summary).to_csv("results/null_summary.csv", index=False)

    # per-pair significance against the null distribution
    q95 = np.percentile(null_pairs, 95, axis=0)
    sig = obs > q95
    names = [(tick[i], tick[j]) for i, j in zip(*iu)]
    rows = [{"a": a, "b": b, "cos": o, "null_p95": q, "significant": bool(s)}
            for (a, b), o, q, s in zip(names, obs, q95, sig)]
    df = pd.DataFrame(rows).sort_values("cos", ascending=False)
    df.to_csv("results/coholding_vs_null.csv", index=False)
    print(f"\npairs above their own 95th-percentile null: {int(sig.sum())} of {len(obs)} "
          f"(expected by construction: {0.05*len(obs):.0f})")
    print("\ntop pairs, with the null each must beat:")
    print(f"  {'pair':14s} {'cos':>7s} {'null p95':>9s}  verdict")
    for _, r in df.head(14).iterrows():
        print(f"  {r.a:6s} {r.b:6s} {r.cos:7.3f} {r.null_p95:9.3f}  "
              f"{'above null' if r.significant else 'NOT above null'}")


if __name__ == "__main__":
    main()
