# Working rules for this repository

## What this project is

An ownership-network study built from SEC Form 13F filings: who actually
holds which securities, and whether that network carries structure once the
index-fund component is removed. The companion studies ask the same question
of prices (SSRN 7822378) and of the measurement instruments themselves
(SSRN 7823378). This one has real counterparties; those do not.

## The rule that matters most

**Never validate filing data against an external reference series.**

The first cleaner here checked every row's implied price against a cached
price panel and discarded rows that disagreed. That panel's SanDisk series is
wrong by a constant factor of exactly eight in every period. The filter
deleted 5,028 of 5,041 SanDisk rows — 99.7% — and the result did not look
like missing data. It looked like an ownership concentration of 0.55, which
is a *finding*, and a wrong one.

A reference series used as ground truth propagates its own errors as silent
deletions, and silent deletions present as structure.

The filings are internally redundant enough to police themselves: within one
(period, ticker) cell, thousands of filers independently report the same
security on the same date. The median implied price across them is a better
reference than any outside source and costs nothing.
`tests/test_clean.py::test_a_wrong_external_price_cannot_affect_anything`
holds the line.

## Non-negotiables

1. **Weights are shares-of-total, never dollars and never raw share counts.**
   A split multiplies every holder's count equally and cancels; no unit
   enters. Both failure modes below are designed out rather than corrected.

2. **Match issuers on name *or* CUSIP, never name alone.** Name-only matching
   missed 25% of holdings — 190,943 against 238,559 for one quarter. MKS
   Instruments renamed to MKS Inc. and disappeared completely, which is the
   only reason the gap was noticed. A rename that moves only some filers
   drops holdings with no visible hole at all.

3. **Six per cent of rows report value in thousands.** They are ~0% of
   reported value and a large share of reported *shares*, so any aggregate of
   the form sum(value)/sum(shares) is badly biased downwards. On 2026Q2 it
   put Apple's implied price at 58% of its close while 95.7% of individual
   filers had it right. Check per filer, never in aggregate.

4. **Decide the scale deliberately, and say which one.** On the published
   return panel, removing components on the covariance scale leaves 193
   surviving Granger edges and the correlation scale leaves 105: return
   variances differ enough across names that the first covariance component
   is partly a volatility ranking rather than the common factor. Returns are
   therefore standardised (`leadlag.remove_factors`), and holdings are not
   (`network.strip_components`), because each holder column already sums to
   one and standardising would change what a share means.

   This error was made twice. The second time it put the returns PC1 share at
   43% when the like-for-like figure is 42.8% and the standardised figure is
   37.7%. Any cross-matrix comparison states its scale, and where the
   conclusion matters it is reported on both --- see `figures/fig1`.
   `tests/test_leadlag.py::test_reproduces_the_published_105_edges` pins the
   returns side.

5. **Every claim has a null, and the null must preserve what is not being
   tested.** Co-holding is tested against a permutation of each filer's
   weights across securities, which keeps every filer's size and position
   shape and destroys only which securities it chose to hold together.

6. **Report the aggregate and the per-pair result separately.** They disagree
   here. The count of residual links is clearly above chance; no individual
   pair is. Quoting the first while naming pairs from the second would be a
   false precision the data does not support.

7. **No neutral stand-ins.** A statistic that cannot be computed returns NaN
   or raises. A fabricated 0.0 entering a similarity matrix is
   indistinguishable from a measurement.

8. **Seeds explicit, local, and independent per analysis.**
   `np.random.default_rng([SEED, tag])`. Threading one generator through a
   pipeline makes every null depend on how many draws preceded it.

## Do not

- Do not read a dense raw network as structure. Index ubiquity puts the
  median pairwise similarity at 0.849 before anything is removed.
- Do not compare two networks at a threshold that one of them barely reaches.
  The return network has 14 pairs above 0.8 against ownership's 2,133, so a
  dissolution rate at that threshold compares a ratio on 2,133 with a ratio
  on 14. Cross-network claims use the 0.5 threshold, where both have
  hundreds.
- Do not quote the SEC data sets as one quarter each. They are keyed by
  filing window and contain a long tail of late filings going back to 2001;
  only the dominant period is kept.
- Do not commit the raw archives (687MB) or the cleaned panel (151MB). Both
  regenerate from SEC.

## Layout

```
src/finint/
  clean.py     unit repair and split-immune weights
  network.py   holder matrix, component removal, cosine similarity
  leadlag.py   Granger + Benjamini-Hochberg, pinned to the published 105
  universe.py  copied verbatim from the causal repo
tests/         48 tests, no network, about three seconds
results/       every derived table the findings rest on
```

## Known open questions

- Eight quarters only, Sep 2024 to Jun 2026. Nothing here speaks to whether
  the residual structure is stable over a longer window.
- 13F covers institutional managers above $100M and nothing else. Retail,
  insider and foreign holdings are invisible, and the network is only the
  part of ownership that files.
- Shared discretion is not deduplicated. Where two managers both report the
  same position, it appears twice. This inflates apparent co-holding between
  securities held by large manager families and has not been corrected.
- No outcome variable. Nothing here says a co-holding link predicts anything.
