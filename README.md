# FININT: institutional ownership networks from SEC Form 13F

Paper: [SSRN 7826598](https://ssrn.com/abstract=7826598) (`paper/Ozagho - FININT v1.0.pdf`)

Does a network built from real counterparties — who actually holds what —
carry structure that a network inferred from prices does not?

No. It carries less.

## What was done

1.64 million holdings from SEC Form 13F structured data sets: 8,476
institutional managers, 84 US large-capitalisation securities, eight quarters
from September 2024 to June 2026. Each filer's position is expressed as its
share of all reported shares of that security, which no split or units error
can distort. Securities are then connected by the similarity of their holder
vectors.

## What was found

**The raw network is dense and meaningless.** Median pairwise similarity
0.849, with 2,133 of 3,486 pairs above 0.8. The same few managers hold
everything. The return network over the same names has median 0.348 and 14
pairs above 0.8.

**It is one component.** PC1 carries **78.5%** of the holder matrix variance
against 42.8% for returns on the same (covariance) scale, and 80.3% against
37.7% on the correlation scale — the gap is wider on the scale that
standardises first. Removing a single component takes the ownership median to
−0.030 and collapses pairs above 0.8 from **2,133 to four**.

**The difference from the price network is how much there was to dissolve,
not the rate.** At a common 0.5 threshold both networks mostly evaporate —
ownership 3,097 → 86 (97.2%), returns 468 → 22 (95.3%). What separates them
is density before removal: 89% of ownership pairs clear 0.5 against 16% of
return pairs. Ownership is not a richer network than prices once index
exposure is out; it is a larger single factor.

**Residual structure is real in aggregate and not localisable.** With three
components removed, 61 pairs remain above 0.5 similarity against a null mean
of 18.4 (p = 0.005), and 299 of 3,486 pairs exceed their own 95th-percentile
null where 174 are expected by chance. But the strongest surviving pair,
AMZN–GOOGL at 0.810, sits below the null's maximum of 0.855; and AMGN–DHI
(0.727) and GLW–WFC (0.713) — which are not plausibly related — sit alongside
META–MSFT (0.725). A test that cannot separate those cannot support reading
any individual pair.

**Ownership does not explain the price network.** Pairs with a surviving
Granger edge show higher residual co-holding (Mann-Whitney p = 0.027), but a
permutation test gives p = 0.062 at n = 32, and two specifications were
examined. Not a finding.

![Variance shares](figures/fig1_variance_shares.png)
![Dissolution](figures/fig2_dissolution.png)
![Similarity distribution](figures/fig3_similarity_distribution.png)
![Against the null](figures/fig4_against_null.png)

## Companion studies

- [SSRN 7822378](https://ssrn.com/abstract=7822378) Factor structure and apparent causal
  precedence in US equity returns
- [SSRN 7823378](https://ssrn.com/abstract=7823378) Measurement and signature
  intelligence for equity price series

## Why this matters for the companion papers

The natural objection to SSRN 7822378 — that it found factor structure
because it looked at prices rather than at flows — now has an answer. The
same conclusion holds, and holds most strongly, in the data that has named
counterparties.

## Data

**Not in this repository:** the SEC archives (687MB) and the cleaned holdings
panel (151MB), both of which regenerate from the source, and the price panel
used by one pinned test, which is third-party data.

```bash
python scripts/fetch.py          # SEC Form 13F data sets, eight quarters
python scripts/run_all.py        # rebuild every table in results/
python scripts/make_figures.py   # the four figures
pytest -q                        # 48 tests, no network, ~3s
```

SEC's Fair Access policy requires a declared contact in the User-Agent;
`scripts/fetch.py` reads it from `SEC_CONTACT`.

The pinned test in `tests/test_leadlag.py` needs `data/close_wide.csv` from
the companion repository
([causal-inference-research](https://github.com/heroza2000/causal-inference-research));
it skips when absent.

See `CLAUDE.md` for the working rules, including four data defects found
during this study that would each have produced a confident wrong answer.
