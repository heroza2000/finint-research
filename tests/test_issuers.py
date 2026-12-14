"""Issuer matching: the quiet failure mode."""
from __future__ import annotations

from finint.issuers import ALIAS, DUAL, SUFFIX, norm


def test_state_of_incorporation_suffix_is_stripped():
    assert norm("BANK OF AMERICA CORP /DE/") == norm("BANK OF AMERICA CORP")


def test_corporate_suffixes_do_not_block_a_match():
    assert norm("MKS INSTRUMENTS INC") == norm("MKS INSTRUMENTS")
    assert norm("APPLIED MATERIALS INC /DE") == norm("APPLIED MATERIALS")


def test_punctuation_variants_collapse():
    assert norm("D.R. HORTON INC") in (norm("DR HORTON"), *ALIAS)


def test_a_rename_is_not_matchable_by_name():
    """The case that exposed the 25% gap.

    MKS Instruments renamed to MKS Inc. The two names do not normalise to
    each other, which is correct -- and is exactly why extraction must fall
    back to CUSIP rather than trusting the name.
    """
    assert norm("MKS INSTRUMENTS") != norm("MKS")


def test_dual_class_tickers_declare_their_class():
    for t, cls in DUAL.items():
        assert cls in {"A", "B", "C"}, f"{t} must name a share class"
