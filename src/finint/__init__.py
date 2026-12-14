"""FININT: institutional ownership networks from SEC Form 13F.

The premise under test is that a network built from real counterparties --
who actually holds what -- carries structure that a network inferred from
prices does not. It does not. The ownership network is more completely a
single common component than the price network is: index ubiquity accounts
for 78.5% of the holder matrix against the market factor's 43% of return
variance, and removing one component dissolves 99.8% of the strong edges
against the price network's 95.7%.

The companion studies are the causal lead-lag paper (SSRN 7822378) and the
MASINT gage study (SSRN 7823378), which share this universe.
"""

from __future__ import annotations

__all__ = ["__version__"]
__version__ = "0.1.0"
