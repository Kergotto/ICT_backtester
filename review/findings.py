# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Comparisons -> findings. Every threshold here is fixed in docs/strategy_review_prereg.md."""

from dataclasses import dataclass, field
from datetime import date
from statistics import fmean
from typing import Any, Dict, List, Optional, Sequence, Tuple

from review.stats import ALPHA, Difference, Trades, contrast, day, difference, years_needed

PLANNED = {"rule": 17, "exit": 3, "condition": 10}
FAMILY = 2 * sum(PLANNED.values())         # tests in one review: every finding, and its change over time
MIN_TRADES = 60
MIN_SAME_YEARS = 4
RECENT_FROM = "2025-11-07"                 # the last 12 months of the data (it ends 2026-11-06)

SUPPORTED = "supported"
WORTH_TESTING = "worth testing"
TOO_FEW = "too few trades"
NO_EFFECT = "no clear effect"


@dataclass(frozen=True)
class Comparison:
    """Two groups of trades. A positive difference means the first group did better."""
    id: str
    group: str                             # "rule", "exit" or "condition"
    a: Trades
    b: Trades


@dataclass
class Finding:
    id: str
    group: str
    n_a: int
    n_b: int
    n_compared: int                        # trades the comparison really rests on
    all: Difference
    by_year: Dict[str, float]
    label: str
    recent: Difference
    before: Difference
    change: Difference                     # recent minus before
    n_compared_change: int
    change_label: str
    p_corrected: float = field(default=1.0)
    change_p_corrected: float = field(default=1.0)
    only_a: Tuple[int, float] = (0, 0.0)   # rule or exit: trades only the first version takes (count, average R)
    only_b: Tuple[int, float] = (0, 0.0)   # and only the second one, e.g. the trades a rule removes

    @property
    def same_years(self) -> int:
        """Calendar years with the same direction as the whole period."""
        return sum(v * self.all.value > 0 for v in self.by_year.values())


def _sig(t: Dict[str, Any]) -> Tuple[str, str]:
    return t["symbol"], t["entry_time"]


def n_compared(c: Comparison, a: Optional[Trades] = None, b: Optional[Trades] = None) -> int:
    """Condition: the smaller group. Rule or exit: trades that exist, or end differently, in one version only."""
    a, b = c.a if a is None else a, c.b if b is None else b
    if c.group == "condition":
        return min(len(a), len(b))
    ra = {_sig(t): t["r_multiple"] for t in a}
    rb = {_sig(t): t["r_multiple"] for t in b}
    return sum(1 for k in ra.keys() | rb.keys()
               if k not in ra or k not in rb or abs(ra[k] - rb[k]) > 1e-9)


def only_in(a: Trades, b: Trades) -> Tuple[int, float]:
    known = {_sig(t) for t in b}
    r = [t["r_multiple"] for t in a if _sig(t) not in known]
    return len(r), fmean(r) if r else 0.0


def corrected(p: float) -> float:
    """Bonferroni over every test the full review plans, so a label never changes when later parts are added."""
    return min(1.0, p * FAMILY)


def label(d: Difference, n: int, same_years: Optional[int] = None) -> str:
    if n < MIN_TRADES or not d.known:
        return TOO_FEW
    if corrected(d.p) < ALPHA and (same_years is None or same_years >= MIN_SAME_YEARS):
        return SUPPORTED
    return WORTH_TESTING if d.p < ALPHA else NO_EFFECT


def find(c: Comparison, recent_from: str = RECENT_FROM) -> Finding:
    whole = difference(c.a, c.b)
    by_year = {}
    for y in sorted({day(t)[:4] for t in [*c.a, *c.b]}):
        ya, yb = ([t["r_multiple"] for t in g if day(t)[:4] == y] for g in (c.a, c.b))
        by_year[y] = fmean(ya) - fmean(yb) if ya and yb else 0.0
    ra, rb = ([t for t in g if day(t) >= recent_from] for g in (c.a, c.b))
    ba, bb = ([t for t in g if day(t) < recent_from] for g in (c.a, c.b))
    change = contrast([(1.0, ra), (-1.0, rb), (-1.0, ba), (1.0, bb)])
    n, n_change = n_compared(c), min(n_compared(c, ra, rb), n_compared(c, ba, bb))
    f = Finding(c.id, c.group, len(c.a), len(c.b), n, whole, by_year, "", difference(ra, rb), difference(ba, bb),
                change, n_change, label(change, n_change), corrected(whole.p), corrected(change.p))
    f.label = label(whole, n, f.same_years)
    if c.group != "condition":
        f.only_a, f.only_b = only_in(c.a, c.b), only_in(c.b, c.a)
    return f


@dataclass
class NextTest:
    finding: Finding
    about_change: bool                     # the finding is about the last 12 months only
    years: float                           # years of new data needed, at least


def next_test(findings: Sequence[Finding], years_of_data: float) -> Optional[NextTest]:
    """One test on unseen data: the finding with the strongest label, then the most trades behind it.
    Findings about the whole period come before findings about the last 12 months."""
    for about_change in (False, True):
        for wanted in (SUPPORTED, WORTH_TESTING):
            pool = [f for f in findings if (f.change_label if about_change else f.label) == wanted]
            if pool:
                f = max(pool, key=lambda x: (x.n_compared_change if about_change else x.n_compared, x.id))
                d, years = (f.recent, 1.0) if about_change else (f.all, years_of_data)
                return NextTest(f, about_change, years_needed(d, years))
    return None


@dataclass
class Review:
    findings: List[Finding]
    first_day: str
    last_day: str
    next_test: Optional[NextTest]
    done: Dict[str, int]                   # findings per group, out of PLANNED

    @property
    def expected_by_luck(self) -> float:
        """How many of the findings would pass the uncorrected test if nothing were true."""
        return ALPHA * len(self.findings)

    def with_label(self, wanted: str, change: bool = False) -> List[Finding]:
        return [f for f in self.findings if (f.change_label if change else f.label) == wanted]


def review(comparisons: Sequence[Comparison], first_day: str, last_day: str) -> Review:
    done = {g: sum(c.group == g for c in comparisons) for g in PLANNED}
    for g, n in done.items():
        if n > PLANNED[g]:
            raise ValueError(f"{n} comparisons of kind '{g}', the rules plan {PLANNED[g]}")
    findings = [find(c) for c in comparisons]
    years = (date.fromisoformat(last_day) - date.fromisoformat(first_day)).days / 365.25
    return Review(findings, first_day, last_day, next_test(findings, years), done)
