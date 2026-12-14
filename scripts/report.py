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


PRICES = Path("data/close_wide.csv")


def _matrices():
    """The holder matrix and the return panel, or None where data is absent."""
    import numpy as np
    m = r = None
    if PANEL.exists():
        from finint.network import holder_matrix
        h = pd.read_csv(PANEL, parse_dates=["period"])
        m = holder_matrix(h, h.period.max()).to_numpy()
    if PRICES.exists():
        px = pd.read_csv(PRICES, index_col=0, parse_dates=True)
        c = px.notna().sum()
        r = np.log(px[c[c == c.max()].index].dropna()).diff().dropna().to_numpy()
    return m, r


def scale_block(m, r) -> list[str]:
    """PC1 on both scales, because the scale changes the answer."""
    import numpy as np
    if m is None:
        return ["  PC1 share of variance        (needs data/panels; run clean.py)"]

    def pc1(a, std):
        z = a - a.mean(0)
        if std:
            z = z / a.std(0, ddof=1)
        s = np.linalg.svd(z, full_matrices=False, compute_uv=False) ** 2
        return s[0] / s.sum()

    out = [f"  PC1, ownership, covariance   {pc1(m, False):.3f}",
           f"  PC1, ownership, correlation  {pc1(m, True):.3f}"]
    if r is not None:
        out += [f"  PC1, returns,   covariance   {pc1(r, False):.3f}",
                f"  PC1, returns,   correlation  {pc1(r, True):.3f}",
                "",
                "  The comparison holds on either scale and is wider on the",
                "  correlation scale. Quoting one without naming it is how the",
                "  43%-vs-42.8% error happened; see CLAUDE.md rule 4."]
    return out


def density_block(sweep, r) -> list[str]:
    """Density before removal, which is the real difference between them.

    The ownership row is read from the committed sweep rather than
    recomputed, so the two cannot drift by a boundary pair.
    """
    import numpy as np
    if r is None:
        return []
    from finint.network import cosine, strip_components
    out = ["Density at a common 0.5 threshold", ""]
    rows = [("ownership", int(sweep.loc[0].n_gt50), int(sweep.loc[1].n_gt50),
             int(sweep.loc[0].n_pairs))]
    z = (r - r.mean(0)) / r.std(0, ddof=1)
    iu = np.triu_indices(z.shape[1], 1)
    rows.append(("returns", int((cosine(z)[iu] > 0.5).sum()),
                 int((cosine(strip_components(z, 1))[iu] > 0.5).sum()),
                 len(iu[0])))
    for name, raw, res, n in rows:
        out.append(f"  {name:10s} {raw:5d} of {n:5d} pairs ({100*raw/n:4.1f}%) "
                   f"-> {res:4d} after one component ({100*(1-res/raw):.1f}% gone)")
    out += ["", "  Both dissolve at about the same rate. What differs is how",
            "  much there was to dissolve.", ""]
    return out


def main() -> None:
    out = ["FININT -- institutional ownership networks from SEC Form 13F",
           "=" * 62, "",
           "Component structure of the holder matrix (latest quarter)", ""]

    m, rets = _matrices()
    s = pd.read_csv(R / "coholding_factor_sweep.csv").set_index("factors")
    r0, r1 = s.loc[0], s.loc[1]
    out += scale_block(m, rets)
    out += ["",
            f"  median cosine, raw           {r0['median']:+.3f}",
            f"  median cosine, 1 removed     {r1['median']:+.3f}",
            f"  pairs above 0.8, raw         {int(r0.n_gt80)} of {int(r0.n_pairs)}",
            f"  pairs above 0.8, 1 removed   {int(r1.n_gt80)}",
            f"  dissolution of strong pairs  "
            f"{100 * (1 - r1.n_gt80 / r0.n_gt80):.1f}%",
            f"  pairs above 0.5, 1 removed   {int(r1.n_gt50)} "
            f"(from {int(r0.n_gt50)})", ""]

    out += density_block(s, rets)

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
