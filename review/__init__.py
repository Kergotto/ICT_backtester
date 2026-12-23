# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Strategy review: what holds up, what looks weak, what changed lately, and what to test next.

stats.py       difference of average R between groups of trades, with its uncertainty
findings.py    a list of comparisons -> findings with a fixed label each, and the next test
cards.py       plain descriptions of the rules, ways to exit and market conditions
conditions.py  splits trades by one fact known at entry
report.py      the review as text (no language model)
mentor.py      the review explained to the trader: facts, check, instructions for a language model, template

The rules are in docs/strategy_review_prereg.md. The code decides what is found and how sure it is;
a language model may only explain it.
"""
