"""Four figures. Each one carries a claim the README makes.

House style matches the companion repositories: one panel per claim, two
series at most, direct labels rather than a legend wherever the lines are far
enough apart to name at their ends, and a recessive grid. Colours are a
blue/vermillion pair that stays separable under the common forms of colour
vision deficiency and in greyscale, since these print.

--for-paper renders at 300 dpi for inclusion in a manuscript.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from finint.network import cosine, holder_matrix, strip_components, variance_shares

R, FIGS = Path("results"), Path("figures")
PANEL = Path("data/panels/holdings_clean.csv")
PRICES = Path("data/close_wide.csv")

OWN, RET = "#1f5fa8", "#c0471f"          # blue, vermillion
INK, GRID = "#222222", "#d9d9d9"

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "axes.edgecolor": INK, "axes.linewidth": 0.6, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "savefig.facecolor": "white",
})


def save(fig, name: str, dpi: int) -> None:
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / f"{name}.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  figures/{name}.png")


def fig1_variance(dpi: int) -> None:
    """How much of each matrix is one component -- on both scales.

    Two panels rather than one because the scale is not a detail. Removing
    components on the covariance scale and on the correlation scale gives
    different answers (193 Granger edges against 105, elsewhere in this
    work), so a claim of the form "more of this matrix is one component"
    has to survive both. It does, and by a wider margin on the right.
    """
    h = pd.read_csv(PANEL, parse_dates=["period"])
    m = holder_matrix(h, h.period.max()).to_numpy()

    px = pd.read_csv(PRICES, index_col=0, parse_dates=True)
    cnt = px.notna().sum()
    r = np.log(px[cnt[cnt == cnt.max()].index].dropna()).diff().dropna().to_numpy()

    def shares(a, standardise):
        z = a - a.mean(0)
        if standardise:
            z = z / a.std(0, ddof=1)
        s = np.linalg.svd(z, full_matrices=False, compute_uv=False) ** 2
        return 100 * s[:10] / s.sum()

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.75), sharey=True)
    k = np.arange(1, 11)
    for ax, std, name in zip(axes, (False, True),
                             ("covariance scale", "correlation scale")):
        own, ret = shares(m, std), shares(r, std)
        ax.plot(k, own, "o-", color=OWN, lw=2, ms=5, clip_on=False)
        ax.plot(k, ret, "s-", color=RET, lw=2, ms=5, clip_on=False)
        ax.annotate(f"ownership\n{own[0]:.1f}%", (1, own[0]),
                    xytext=(14, -2), textcoords="offset points",
                    color=OWN, fontweight="bold", va="top")
        ax.annotate(f"returns\n{ret[0]:.1f}%", (1, ret[0]),
                    xytext=(14, 8), textcoords="offset points",
                    color=RET, fontweight="bold")
        ax.set_xlabel("component")
        ax.set_xticks(k)
        ax.set_ylim(0, 88)
        ax.set_title(name, loc="left", pad=6)
    axes[0].set_ylabel("share of variance (%)")
    fig.suptitle("Ownership is more completely one component than returns are, "
                 "on either scale", x=0.065, ha="left", y=1.04, fontsize=9)
    save(fig, "fig1_variance_shares", dpi)


def fig2_dissolution(dpi: int) -> None:
    """What survives as components come out."""
    s = pd.read_csv(R / "coholding_factor_sweep.csv").set_index("factors")
    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    ax.plot(s.index, s.n_gt80, "o-", color=OWN, lw=2, ms=5, clip_on=False)
    ax.plot(s.index, s.n_gt50, "s--", color=RET, lw=1.6, ms=4.5, clip_on=False)
    ax.annotate("pairs > 0.80", (s.index[1], s.n_gt80.iloc[1]),
                xytext=(16, 24), textcoords="offset points", color=OWN,
                fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=OWN, lw=0.8))
    ax.annotate("pairs > 0.50", (s.index[1], s.n_gt50.iloc[1]),
                xytext=(16, 10), textcoords="offset points", color=RET,
                fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=RET, lw=0.8))
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xlabel("components removed")
    ax.set_ylabel(f"surviving pairs of {int(s.n_pairs.iloc[0]):,}")
    ax.set_xticks(s.index)
    ax.set_title("One component accounts for 99.8% of the strong links",
                 loc="left", pad=8)
    save(fig, "fig2_dissolution", dpi)


def fig3_distribution(dpi: int) -> None:
    """The whole similarity distribution, before and after."""
    h = pd.read_csv(PANEL, parse_dates=["period"])
    m = holder_matrix(h, h.period.max()).to_numpy()
    iu = np.triu_indices(m.shape[1], 1)
    raw = cosine(m)[iu]
    res = cosine(strip_components(m, 1))[iu]

    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    bins = np.linspace(-0.6, 1.0, 61)
    ax.hist(raw, bins=bins, color=OWN, alpha=0.85, label="as filed")
    ax.hist(res, bins=bins, color=RET, alpha=0.75, label="one component removed")
    ax.axvline(0, color=INK, lw=0.6, ls=":")
    ax.set_xlabel("pairwise cosine similarity")
    ax.set_ylabel("pairs")
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("Index ubiquity, and what is left without it", loc="left", pad=8)
    save(fig, "fig3_similarity_distribution", dpi)


def fig4_null(dpi: int) -> None:
    """Every pair against its own null, so the reader sees the overlap."""
    d = pd.read_csv(R / "coholding_vs_null.csv")
    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    sig = d.significant.to_numpy(dtype=bool)
    ax.scatter(d.null_p95[~sig], d.cos[~sig], s=5, color=GRID,
               edgecolors="none", label="within null")
    ax.scatter(d.null_p95[sig], d.cos[sig], s=6, color=OWN,
               edgecolors="none", label=f"above own null ({int(sig.sum())})")
    lo = min(d.null_p95.min(), d.cos.min())
    hi = max(d.null_p95.max(), d.cos.max())
    ax.plot([lo, hi], [lo, hi], color=RET, lw=1.2, ls="--",
            label="equal to null")
    ax.set_xlabel("95th percentile of this pair's null")
    ax.set_ylabel("observed similarity")
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    ax.set_title("Above chance in count, not separable pair by pair",
                 loc="left", pad=8)
    save(fig, "fig4_against_null", dpi)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--for-paper", action="store_true",
                    help="render at 300 dpi for a manuscript")
    a = ap.parse_args()
    dpi = 300 if a.for_paper else 150

    if not PANEL.exists():
        print(f"{PANEL} absent -- run scripts/clean.py first", file=sys.stderr)
        return 1
    fig2_dissolution(dpi)
    fig3_distribution(dpi)
    fig4_null(dpi)
    if PRICES.exists():
        fig1_variance(dpi)
    else:
        print(f"  (skipped fig1: {PRICES} absent)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
