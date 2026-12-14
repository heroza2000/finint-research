"""FININT: institutional ownership networks from SEC Form 13F.

The premise under test is that a network built from real counterparties --
who actually holds what -- carries structure that a network inferred from
prices does not. It does not. The ownership network is more completely a
single common component than the price network is: index ubiquity accounts
for 78.5% of the holder matrix variance against the market factor's 42.8% of
return variance on the same scale (80.3% against 37.7% on the correlation
scale), and removing one component collapses pairwise similarity above 0.8
from 2,133 pairs to four.

What separates the two networks is density before removal, not the rate of
dissolution: 89% of ownership pairs clear a 0.5 similarity threshold against
16% of return pairs, and at that common threshold both lose about the same
share (97.2% and 95.3%).

The companion studies are the causal lead-lag paper (SSRN 7822378) and the
MASINT gage study (SSRN 7823378), which share this universe.
"""

from __future__ import annotations

__all__ = ["__version__"]
__version__ = "0.1.0"
