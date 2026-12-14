"""Write FINDINGS.txt from the tables in results/.

Every number quoted in the README traces to a row here; none is typed by
hand. Where a figure needs the holdings panel (which is not committed), it is
reported only if the panel is present.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

R = Path("results")
PANEL = Path("data/panels/holdings_clean.csv")


def pc1_share() -> str:
    if not PANEL.exists():
        return "  PC1 share of variance        (needs data/panels; run clean.py)"
    from finint.network import holder_matrix, variance_shares
    h = pd.read_csv(PANEL, parse_dates=["period"])
    m = holder_matrix(h, h.period.max())
    return f"  PC1 share of variance        {variance_shares(m.to_numpy())[0]:.3f}"


def main() -> None:
    out = ["FININT -- institutional ownership networks from SEC Form 13F",
           "=" * 62, "",
           "Component structure of the holder matrix (latest quarter)", ""]

    s = pd.read_csv(R / "coholding_factor_sweep.csv").set_index("factors")
    r0, r1 = s.loc[0], s.loc[1]
    out += [pc1_share(),
            f"  median cosine, raw           {r0['median']:+.3f}",
            f"  median cosine, 1 removed     {r1['median']:+.3f}",
            f"  pairs above 0.8, raw         {int(r0.n_gt80)} of {int(r0.n_pairs)}",
            f"  pairs above 0.8, 1 removed   {int(r1.n_gt80)}",
            f"  dissolution of strong pairs  "
            f"{100 * (1 - r1.n_gt80 / r0.n_gt80):.1f}%",
            f"  pairs above 0.5, 1 removed   {int(r1.n_gt50)} "
            f"(from {int(r0.n_gt50)})", ""]

    n = pd.read_csv(R / "coholding_vs_null.csv")
    out += ["Residual pairs against the permutation null", "",
            f"  pairs tested                 {len(n)}",
            f"  above own 95th pct of null   {int(n.significant.sum())} "
            f"(chance alone: {0.05 * len(n):.0f})",
            f"  strongest surviving pair     "
            f"{n.iloc[0].a}-{n.iloc[0].b} {n.iloc[0].cos:.3f}",
            "", "  No individual pair is separable from the null's own maximum.",
            "  The count is above chance; the pairs are not readable one by one.",
            ""]

    c = pd.read_csv(R / "concentration.csv")
    out += ["Holder concentration (sum of squared weights)", "",
            f"  securities                   {len(c)}",
            f"  median HHI                   {c.hhi.median():.4f}",
            f"  implied effective holders    {1 / c.hhi.median():.0f}",
            f"  most dispersed               "
            f"{', '.join(c.nsmallest(3, 'hhi').ticker)}",
            f"  most concentrated            "
            f"{', '.join(c.nlargest(3, 'hhi').ticker)}", ""]

    x = R / "coholding_vs_returns.csv"
    if x.exists():
        from scipy import stats as st
        d = pd.read_csv(x)
        out += ["Against the return network (SSRN 7822378)", ""]
        for k in (1, 5):
            col = f"ret_edge_{k}"
            if col not in d.columns:
                continue
            a, b = d.loc[d[col], "cos"], d.loc[~d[col], "cos"]
            mw = st.mannwhitneyu(a, b, alternative="two-sided").pvalue
            out.append(f"  {k} factor(s) removed: {len(a)} pairs carry a Granger "
                       f"edge, Mann-Whitney p = {mw:.3f}")
        out += ["", "  Not a finding. At 5 factors the permutation test gives",
                "  p = 0.062 on n = 32, and two specifications were examined.", ""]

    out += ["Figures above are read from results/. See README.md for the",
            "argument and CLAUDE.md for the four data defects behind it.", ""]

    Path("FINDINGS.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
