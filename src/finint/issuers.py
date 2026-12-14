"""Map 13F issuer entries to the 84 tickers, with the evidence for each.

13F reports an issuer name and a CUSIP, never a ticker, so the mapping has to
be constructed and then audited. Two failure modes matter and both are
handled explicitly rather than by eyeballing the output.

*Registrant-name mismatch.* SEC's company_tickers.json carries names like
"BANK OF AMERICA CORP /DE/", while a 13F filer writes "BANK OF AMERICA CORP".
State-of-incorporation suffixes are stripped before matching.

*Dual share classes.* Alphabet's Class A and Class C file under one issuer
name with different CUSIPs and comparable value, so the CUSIP carrying the
most money is not necessarily the one the ticker refers to. Where more than
one CUSIP carries real weight, the reported TITLEOFCLASS is used to choose,
and the decision is printed so it can be checked.

Filers also mistype CUSIPs at a low rate, which is why a dominant CUSIP is
expected to carry most but not all of an issuer's value.
"""
from __future__ import annotations
import csv, json, re, sys, zipfile
from collections import defaultdict
from pathlib import Path

from finint.universe import single_names   # copied verbatim from the causal repo

RAW = Path("data/raw")

STATE = re.compile(r"/[A-Z]{2}/?\s*$")
SUFFIX = re.compile(
    r"\b(INC|INCORPORATED|CORP|CORPORATION|CO|COMPANY|COMPANIES|PLC|LTD|LIMITED|"
    r"NV|N V|SA|AG|HOLDINGS|HOLDING|GROUP|CLASS A|CL A|COM|NEW|THE|ADR|"
    r"SPONSORED|TECHNOLOGIES|TECHNOLOGY|LABORATORIES)\b")
PUNCT = re.compile(r"[^A-Z0-9 ]")

#: Tickers whose issuer name covers more than one listed share class. Only
#: these need CUSIP-level selection; everywhere else every CUSIP filed under
#: the matched issuer name is the same security. Honeywell, for instance,
#: appears under two CUSIPs split 77/23 because filers disagree about which
#: identifier is current -- both are Honeywell and both are wanted.
DUAL = {"GOOGL": "A", "APP": "A", "V": "A"}

#: Issuer names as *filers* write them, for cases no normalisation reaches.
#: SEC registers D.R. Horton under the inverted "HORTON D R INC /DE/" while
#: every 13F filer writes it forwards, so the two never meet. Keyed on the
#: filer spelling, which is the side being matched.
ALIAS = {"D R HORTON": "DHI", "DR HORTON": "DHI"}

#: Alphabet's two CUSIPs, resolved from the filings rather than from memory:
#: in 2026Q3, 02079K305 carries "CAP STK CL A" on 6,860 rows against 7 saying
#: class C, and 02079K107 carries "CAP STK CL C" on 6,055 against 5 saying A.
#: GOOGL is therefore 02079K305.


def norm(s: str) -> str:
    s = STATE.sub(" ", s.upper())
    s = PUNCT.sub(" ", s)
    s = SUFFIX.sub(" ", s)
    return " ".join(s.split())


def main() -> None:
    tickers = set(single_names())
    want: dict[str, set[str]] = {}
    for e in json.load(open(RAW / "company_tickers.json")).values():
        if e["ticker"] in tickers:
            want.setdefault(norm(e["title"]), set()).add(e["ticker"])
    for key, t in ALIAS.items():
        if t in tickers:
            want.setdefault(key, set()).add(t)
    found = {t for v in want.values() for t in v}
    print(f"universe {len(tickers)}; registrant names matched for {len(found)}")
    if tickers - found:
        print("  no registrant entry:", sorted(tickers - found))

    val = defaultdict(lambda: defaultdict(float))     # ticker -> cusip -> value
    cls = defaultdict(lambda: defaultdict(set))       # ticker -> cusip -> titles
    with zipfile.ZipFile(RAW / "q2026q3.zip").open("INFOTABLE.tsv") as fh:
        rd = csv.DictReader((l.decode("utf-8", "replace") for l in fh), delimiter="\t")
        n = 0
        for row in rd:
            n += 1
            key = norm(row["NAMEOFISSUER"])
            if key not in want:
                continue
            for t in want[key]:
                try:
                    val[t][row["CUSIP"]] += float(row["VALUE"] or 0)
                except ValueError:
                    pass
                cls[t][row["CUSIP"]].add((row["TITLEOFCLASS"] or "").strip().upper())
    print(f"scanned {n:,} holding rows\n")

    out, review = [], []
    for t in sorted(val):
        cus = sorted(val[t].items(), key=lambda kv: -kv[1])
        tot = sum(v for _, v in cus)
        major = [(c, v) for c, v in cus if v / tot > 0.10]
        if t not in DUAL:
            # Every CUSIP under this issuer name is the same security.
            solid = [c for c, v in cus if v / tot > 0.005]
            out.append({"ticker": t, "cusips": "|".join(solid),
                        "n_cusips": len(cus), "value_share": 1.0,
                        "note": f"{len(solid)} CUSIPs above 0.5% of value"})
            continue
        if len(major) > 1:
            want_cls = DUAL[t]
            pick = None
            for c, v in major:
                titles = " ".join(cls[t][c])
                if re.search(rf"\bCL(ASS)?\s*{want_cls}\b", titles) or titles.strip() in ("COM", ""):
                    pick = (c, v, titles); break
            if pick is None:
                pick = (cus[0][0], cus[0][1], " ".join(cls[t][cus[0][0]]))
            chosen, share, note = pick[0], pick[1] / tot, f"class {want_cls}: {pick[2][:40]}"
        else:
            chosen, share, note = cus[0][0], cus[0][1] / tot, "single class"
        out.append({"ticker": t, "cusips": chosen, "n_cusips": len(cus),
                    "value_share": round(share, 4), "note": note})

    out.sort(key=lambda r: r["ticker"])
    print(f"dual-class tickers resolved by share class:")
    for r in out:
        if r["note"].startswith("class"):
            print(f"  {r['ticker']:7s} {r['cusips']:11s} "
                  f"{100*r['value_share']:5.1f}% of the name's value   {r['note']}")
    many = [r for r in out if r["n_cusips"] > 12]
    print(f"\nnames filed under more than 12 CUSIPs (filer typos, merged): "
          f"{', '.join(r['ticker'] for r in many) or 'none'}")
    Path("results").mkdir(exist_ok=True)
    with open("results/cusip_map.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)

    print(f"\nmapped {len(out)} of {len(tickers)}")
    if tickers - set(val):
        print("  STILL UNMAPPED:", sorted(tickers - set(val)))



if __name__ == "__main__":
    main()
