"""Extract holdings of the 84 names from each quarterly 13F data set.

One row out per (period, filer, ticker): shares held and reported value.

Choices that affect the numbers, stated here rather than buried:

*Originals only.* Submission type 13F-HR. Amendments (13F-HR/A) are skipped:
some restate a whole filing and some add a few lines, and the data set does
not distinguish them reliably enough to combine safely. Where a filer has
several originals for one period, the latest filing date wins.

*Shares, not options.* Rows with a PUTCALL value are derivative positions,
not holdings, and are dropped. Rows whose amount type is not SH (principal
amounts, i.e. debt) are dropped too.

*Issuer name is the identifier.* Every CUSIP filed under a matched issuer
name is the same security, so they are merged -- filers mistype CUSIPs, and
Honeywell alone appears under two. The exception is a name covering two share
classes, where the CUSIP from the map is enforced.
"""
from __future__ import annotations
import csv, io, json, re, sys, zipfile
from collections import defaultdict
from pathlib import Path

from finint import issuers as M

RAW, OUT = Path("data/raw"), Path("data/panels")


def issuer_lookup() -> tuple[dict[str, set[str]], dict[str, str]]:
    from finint import issuers as mi
    tickers = set(mi.single_names())
    want: dict[str, set[str]] = {}
    for e in json.load(open(RAW / "company_tickers.json")).values():
        if e["ticker"] in tickers:
            want.setdefault(mi.norm(e["title"]), set()).add(e["ticker"])
    for k, t in mi.ALIAS.items():
        want.setdefault(k, set()).add(t)
    forced, by_cusip = {}, {}
    for r in csv.DictReader(open("results/cusip_map.csv")):
        if r["note"].startswith("class"):
            forced[r["ticker"]] = r["cusips"]
        for c in r["cusips"].split("|"):
            if c:
                by_cusip.setdefault(c, set()).add(r["ticker"])
    return want, forced, by_cusip


def one(path: Path, want, forced, by_cusip) -> list[dict]:
    zf = zipfile.ZipFile(path)
    # SEC is not consistent about archive layout: most data sets hold the TSVs
    # at the root, at least one nests them in a folder. Resolve by basename.
    member = {Path(n).name: n for n in zf.namelist() if not n.endswith("/")}
    def M_(name: str) -> str:
        try:
            return member[name]
        except KeyError:
            raise KeyError(f"{path.name}: no {name} among {sorted(member)}") from None
    sub = {}
    with zf.open(M_("SUBMISSION.tsv")) as fh:
        for r in csv.DictReader(io.TextIOWrapper(fh, "utf-8", errors="replace"), delimiter="\t"):
            if r["SUBMISSIONTYPE"] == "13F-HR":
                sub[r["ACCESSION_NUMBER"]] = (r["CIK"], r["PERIODOFREPORT"], r["FILING_DATE"])
    # one original per (cik, period): latest filing date
    best = {}
    for acc, (cik, per, fd) in sub.items():
        k = (cik, per)
        if k not in best or fd > best[k][1]:
            best[k] = (acc, fd)
    keep_acc = {a for a, _ in best.values()}

    mgr = {}
    with zf.open(M_("COVERPAGE.tsv")) as fh:
        for r in csv.DictReader(io.TextIOWrapper(fh, "utf-8", errors="replace"), delimiter="\t"):
            if r["ACCESSION_NUMBER"] in keep_acc:
                mgr[r["ACCESSION_NUMBER"]] = r["FILINGMANAGER_NAME"].strip()

    agg = defaultdict(lambda: [0.0, 0.0])      # (period, cik, ticker) -> [shares, value]
    rows = 0
    with zf.open(M_("INFOTABLE.tsv")) as fh:
        it = io.TextIOWrapper(fh, "utf-8", errors="replace")
        hdr = next(it).rstrip("\n").split("\t")
        iA, iN, iC, iV, iS, iT, iP = (hdr.index(c) for c in
            ("ACCESSION_NUMBER","NAMEOFISSUER","CUSIP","VALUE","SSHPRNAMT","SSHPRNAMTTYPE","PUTCALL"))
        for line in it:
            rows += 1
            f = line.rstrip("\n").split("\t")
            if len(f) <= iP or f[iA] not in keep_acc or f[iP].strip():
                continue
            if f[iT].strip().upper() not in ("SH", ""):
                continue
            # Name first, CUSIP as a fallback. A company that renames keeps
            # its CUSIP but not its name, and filers switch over gradually:
            # MKS Instruments became MKS Inc. in 2025, and matching on the
            # current registrant name alone silently lost every holding filed
            # under the old one. Matching either way is robust to that, and
            # the CUSIP set is restricted to identifiers carrying real weight
            # so a mistyped CUSIP cannot pull in another company's holdings.
            ts = want.get(M.norm(f[iN])) or by_cusip.get(f[iC])
            if not ts:
                continue
            for t in ts:
                if t in forced and f[iC] != forced[t]:
                    continue
                cik, per, _ = sub[f[iA]]
                try:
                    a = agg[(per, cik, t)]
                    a[0] += float(f[iS] or 0); a[1] += float(f[iV] or 0)
                except ValueError:
                    pass
    out = [{"period": p, "cik": c, "manager": mgr.get(
                next(a for a, _ in best.values() if sub[a][0] == c and sub[a][1] == p), ""),
            "ticker": t, "shares": v[0], "value": v[1]}
           for (p, c, t), v in agg.items()]
    return rows, out


def main() -> None:
    """Process the zips named on the command line, one output file each.

    A data set is keyed by filing window, not reporting period, so each one
    contains a dominant quarter plus a tail of late filings going back years.
    Only the dominant period is kept; the tail is counted and reported.
    """
    import pandas as pd
    want, forced, by_cusip = issuer_lookup()
    OUT.mkdir(exist_ok=True)
    names = sys.argv[1:] or [z.name for z in sorted(RAW.glob("*.zip"))]
    for nm in names:
        dest = OUT / f"holdings_{Path(nm).stem}.csv"
        if dest.exists():
            print(f"{nm:24s} already done"); continue
        n, rows = one(RAW / nm, want, forced, by_cusip)
        df = pd.DataFrame(rows)
        dom = df.period.value_counts().idxmax()
        tail = int((df.period != dom).sum())
        df = df[df.period == dom]
        df.to_csv(dest, index=False)
        print(f"{nm:24s} {n:>9,} rows -> {dom}: {len(df):>6,} holdings, "
              f"{df.cik.nunique():>5,} filers, {df.ticker.nunique():2d} tickers "
              f"(dropped {tail:,} late-filing rows)")


if __name__ == "__main__":
    main()
