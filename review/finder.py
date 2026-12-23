# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Search for new, readable rules ("skip the trade when A and B") and test whether searching works at all.

1. Adapting test: before each test year, search only in the trades before it, take the best rule, apply
   it to that year. Done twice: learning from all earlier trades, and only from the last 12 months.
2. Whole-data search: the best rules today, compared with the best rule the same search finds after the results
   were shuffled. That corrects for the number of rules tried.
A rule found here is never more than "worth testing". Nothing changes in the strategy because of it.
"""

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from review.entry_facts import FACTS, Fact
from review.stats import ALPHA, Difference, contrast

TEST_YEARS = (2024, 2025, 2026)
YEARLY_RULES = 1                           # new rules learned before each test year
MAX_RULES = 3                              # rules listed from the whole data
MIN_SKIPPED = 60                           # trades a rule must skip while learning
MAX_SKIPPED = 0.5                          # share of the trades all rules together may skip while learning
MIN_Z = 2.0                                # weakest difference (in standard errors) worth picking
PAIR_MARGIN = 0.5                          # a second condition must earn this much more than one alone
SAME_SIGN = 2 / 3                          # share of the learning periods in which the skipped trades were worse
RECENT_DAYS = 365
TESTS = 3                                  # two adapting tests + one whole-data search
SHUFFLES = 10_000
SEARCH_SHUFFLES = 1_000
BATCH = 100

BY_ID: Dict[str, Fact] = {f.id: f for f in FACTS}


# ----------------------------------------------------------------------------- trades as arrays

@dataclass
class Table:
    """Trades sorted by day. `facts` has one column per entry of FACTS (NaN = not known)."""
    days: np.ndarray                       # "YYYY-MM-DD"
    nq: np.ndarray                         # bool
    r: np.ndarray
    facts: np.ndarray
    year: np.ndarray = field(init=False)
    start: np.ndarray = field(init=False)  # first row of each day

    def __post_init__(self) -> None:
        self.year = np.array([int(d[:4]) for d in self.days], dtype=int)
        self.start = np.flatnonzero(np.r_[True, self.days[1:] != self.days[:-1]]) if len(self.days) else np.zeros(0, int)

    def __len__(self) -> int:
        return len(self.r)

    def where(self, mask: np.ndarray) -> "Table":
        return Table(self.days[mask], self.nq[mask], self.r[mask], self.facts[mask])


def table(rows: Sequence[Dict[str, Any]]) -> Table:
    rows = sorted(rows, key=lambda t: (t["entry_time"][:10], t["symbol"], t["entry_time"]))
    return Table(np.array([t["entry_time"][:10] for t in rows]), np.array([t["symbol"] == "NQ" for t in rows], bool),
                 np.array([t["r_multiple"] for t in rows], float),
                 np.array([[f.value(t) for f in FACTS] for t in rows], float).reshape(len(rows), len(FACTS)))


# ----------------------------------------------------------------------------- rules

@dataclass(frozen=True)
class Block:
    """One condition: a fact is high (or yes), or low (or no). Numbers are cut separately for ES and NQ."""
    fact: str
    high: bool
    cut_es: float = 0.5
    cut_nq: float = 0.5

    def holds(self, t: Table) -> np.ndarray:
        v = t.facts[:, _COLUMN[self.fact]]
        cut = np.where(t.nq, self.cut_nq, self.cut_es)
        with np.errstate(invalid="ignore"):
            return v > cut if self.high else v < cut       # unknown fact -> False -> the trade is kept

    @property
    def words(self) -> str:
        f = BY_ID[self.fact]
        return f.high if self.high else f.low


_COLUMN = {f.id: k for k, f in enumerate(FACTS)}


@dataclass(frozen=True)
class Rule:
    blocks: Tuple[Block, ...]
    learned_z: float = 0.0                 # how much worse the skipped trades were while learning

    def skips(self, t: Table) -> np.ndarray:
        out = np.ones(len(t), bool)
        for b in self.blocks:
            out &= b.holds(t)
        return out

    @property
    def words(self) -> str:
        return "Skip the trade when " + " and ".join(b.words for b in self.blocks) + "."


def blocks(t: Table) -> List[Block]:
    """Every single condition, numbers cut at the lower and upper third of these trades."""
    out = []
    for k, f in enumerate(FACTS):
        if not f.number:
            out += [Block(f.id, False), Block(f.id, True)]
            continue
        cuts = []
        for side in (~t.nq, t.nq):
            v = t.facts[side, k]
            v = v[np.isfinite(v)]
            cuts.append(np.quantile(v, [1 / 3, 2 / 3]) if len(v) else (np.nan, np.nan))
        out += [Block(f.id, False, float(cuts[0][0]), float(cuts[1][0])), Block(f.id, True, float(cuts[0][1]), float(cuts[1][1]))]
    return out


class Candidates:
    """All one- and two-condition rules on one set of trades, with the numbers that do not depend on the results."""

    def __init__(self, t: Table, max_skipped: int, known_blocks: Optional[List[Block]] = None):
        self.t = t
        self.blocks = known_blocks or blocks(t)
        single = np.column_stack([b.holds(t) for b in self.blocks])
        i, j = np.triu_indices(len(self.blocks), 1)
        other_fact = np.array([self.blocks[a].fact != self.blocks[b].fact for a, b in zip(i, j)])
        i, j = i[other_fact], j[other_fact]
        both = (single.T.astype(np.float32) @ single.astype(np.float32))[i, j]
        alone = single.sum(0)
        fits = (both >= MIN_SKIPPED) & (both <= max_skipped) & (both < np.minimum(alone[i], alone[j]))
        i, j = i[fits], j[fits]
        one = np.flatnonzero((alone >= MIN_SKIPPED) & (alone <= max_skipped))
        self.parts = [(int(a),) for a in one] + [(int(a), int(b)) for a, b in zip(i, j)]
        self.masks = np.concatenate([single[:, one], single[:, i] & single[:, j]], axis=1)
        place = np.full(len(self.blocks), -1)
        place[one] = np.arange(len(one))
        self.alone = np.column_stack([place[i], place[j]])  # per pair: where its two conditions stand alone (-1: nowhere)
        self.n_skip = self.masks.sum(0).astype(float)
        self.n_keep = len(t) - self.n_skip
        self.m = self.masks.astype(float)
        day_of = np.repeat(np.arange(len(t.start)), np.diff(np.r_[t.start, len(t)]))
        self.day_of, self.day_size = day_of, np.bincount(day_of, minlength=len(t.start)).astype(float)
        first, second = [], []
        for gap in range(1, int(self.day_size.max(initial=1))):    # pairs of trades on the same day
            x = np.flatnonzero(day_of[gap:] == day_of[:-gap])
            first.append(x)
            second.append(x + gap)
        self.first, self.second = (np.concatenate(x) if x else np.zeros(0, int) for x in (first, second))
        self.both = self.m[self.first] * self.m[self.second]
        self.nn = self.n_skip + 2 * self.both.sum(0)
        self.nt = self.day_size[day_of] @ self.m

    def z(self, r: np.ndarray) -> np.ndarray:
        """Per rule: (average kept - average skipped) / its standard error, whole days as the unit."""
        return self.z_many(r[:, None])[:, 0]

    def z_many(self, r: np.ndarray) -> np.ndarray:
        """The same for many result columns at once: [rule, column].

        A day's influence is u = S*A - N*E - R*b + T*F, with S / N the day's skipped R and skipped trades, R / T the
        day's total R and trades. The sum of u*u is written out in sums over trades and same-day pairs."""
        r = r - r.mean(0)                                  # the difference does not change
        m, n_days = self.m.T, len(self.t.start)
        day_r = np.add.reduceat(r, self.t.start, axis=0)
        size = self.day_size[self.day_of][:, None]
        r1, r2 = r[self.first], r[self.second]
        s = m @ r
        ss = m @ (r * r) + 2 * self.both.T @ (r1 * r2)
        sn = s + self.both.T @ (r1 + r2)
        sr, st, nr = m @ (r * day_r[self.day_of]), m @ (r * size), m @ day_r[self.day_of]
        rr, rt, tt = (day_r ** 2).sum(0), self.day_size @ day_r, float(self.day_size @ self.day_size)
        a, b, nn, nt = (x[:, None] for x in (1 / self.n_skip, 1 / self.n_keep, self.nn, self.nt))
        ms, mk = s * a, -s * b
        A, E, F = a + b, ms * a + mk * b, mk * b
        var = (A * A * ss + E * E * nn + b * b * rr + F * F * tt - 2 * A * E * sn - 2 * A * b * sr + 2 * A * F * st
               + 2 * E * b * nr - 2 * E * F * nt - 2 * b * F * rt)
        se = np.sqrt(np.maximum(var, 0) * n_days / (n_days - 1))
        return (mk - ms) / np.where(se > 1e-12, se, np.inf)


def _periods(t: Table, recent: bool) -> np.ndarray:
    """Learning periods: calendar years, or two halves when only the last 12 months are used."""
    if not recent:
        return t.year
    return (np.arange(len(t)) >= len(t) // 2).astype(int)


def _steady(t: Table, skip: np.ndarray, periods: np.ndarray) -> bool:
    signs = [t.r[p & skip].mean() < t.r[p & ~skip].mean() for p in (periods == x for x in np.unique(periods))
             if (p & skip).any() and (p & ~skip).any()]
    return bool(signs) and np.mean(signs) >= SAME_SIGN - 1e-9


def learn(t: Table, recent: bool = False, at_most: int = MAX_RULES) -> List[Rule]:
    """At most `at_most` rules, one after another, each on the trades the earlier ones left."""
    rules: List[Rule] = []
    budget, left, known = int(MAX_SKIPPED * len(t)), t, blocks(t)
    while len(rules) < at_most and budget >= MIN_SKIPPED:
        c = Candidates(left, budget, known)
        if not c.parts:
            break
        z = c.z(left.r)
        score, n_one = z.copy(), len(c.parts) - len(c.alone)
        best_alone = np.where(c.alone >= 0, z[c.alone], -np.inf).max(1, initial=-np.inf)
        score[n_one:][z[n_one:] < best_alone + PAIR_MARGIN] = -np.inf      # two conditions must be clearly better than one
        periods, chosen = _periods(left, recent), None
        for k in np.argsort(-score, kind="stable"):
            if not score[k] >= MIN_Z:
                break
            if _steady(left, c.masks[:, k], periods):
                chosen = k
                break
        if chosen is None:
            break
        rules.append(Rule(tuple(c.blocks[a] for a in c.parts[chosen]), float(z[chosen])))
        skip = c.masks[:, chosen]
        budget -= int(skip.sum())
        left = left.where(~skip)
    return rules


def skipped_by(rules: Sequence[Rule], t: Table) -> np.ndarray:
    out = np.zeros(len(t), bool)
    for rule in rules:
        out |= rule.skips(t)
    return out


# ----------------------------------------------------------------------------- luck

class Shuffler:
    """Swaps whole days' results between days of the same year with the same trades (e.g. one ES and one NQ),
    so good and bad years stay where they are and ES and NQ stay together."""

    def __init__(self, t: Table):
        ends = np.r_[t.start[1:], len(t)]
        groups: Dict[Tuple, List[np.ndarray]] = {}
        for a, b in zip(t.start, ends):
            groups.setdefault((int(t.year[a]), tuple(t.nq[a:b])), []).append(np.arange(a, b))
        self.groups = [np.array(g) for g in groups.values()]
        self.n = len(t)

    def order(self, rng: np.random.Generator) -> np.ndarray:
        out = np.empty(self.n, int)
        for g in self.groups:
            out[g] = g[rng.permutation(len(g))]
        return out

    def kept_sums(self, r: np.ndarray, keep: np.ndarray, runs: int, rng: np.random.Generator) -> np.ndarray:
        """Sum of R over the kept trades in `runs` shuffles (the same trades are kept each time)."""
        total = np.zeros(runs)
        for g in self.groups:
            pay = r[g] @ keep[g].T.astype(float)           # [from day, to day]
            m = len(g)
            order = np.argsort(rng.random((runs, m)), axis=1)
            total += pay[order, np.arange(m)].sum(1)
        return total


# ----------------------------------------------------------------------------- the two tests

@dataclass
class YearResult:
    year: int
    rules: List[Rule]
    n: int
    n_skipped: int
    all_r: float
    kept_r: float
    later: List[Dict[int, float]]          # per rule: year -> average R of the trades it skips minus the others


@dataclass
class Adapting:
    recent: bool
    years: List[YearResult]
    n: int
    n_kept: int
    all_r: float
    kept_r: float
    gain: Difference                       # average R of the kept trades minus all trades
    p: float                               # one-sided, against shuffled results
    newest: List[Rule] = field(default_factory=list)   # learned the same way from the newest trades, not tested yet

    @property
    def p_corrected(self) -> float:
        return min(1.0, self.p * TESTS)

    @property
    def works(self) -> bool:
        return self.gain.value > 0 and self.p_corrected < ALPHA


def _rows(t: Table, mask: np.ndarray) -> List[Dict[str, Any]]:
    return [{"entry_time": d, "r_multiple": x} for d, x in zip(t.days[mask].tolist(), t.r[mask].tolist())]


def _gap(t: Table, skip: np.ndarray) -> float:
    return float(t.r[skip].mean() - t.r[~skip].mean()) if skip.any() and not skip.all() else float("nan")


def learning_trades(t: Table, before: str, recent: bool) -> Table:
    first = (date.fromisoformat(before) - timedelta(days=RECENT_DAYS)).isoformat() if recent else ""
    return t.where((t.days < before) & (t.days >= first))


def adapting_test(t: Table, recent: bool, shuffles: int = SHUFFLES, seed: int = 42) -> Adapting:
    years, skips = [], []
    for y in TEST_YEARS:
        rules = learn(learning_trades(t, f"{y}-01-01", recent), recent, YEARLY_RULES)
        now = t.where(t.year == y)
        skip = skipped_by(rules, now)
        later = [{v: _gap(u, rule.skips(u)) for v in TEST_YEARS if v >= y for u in [t.where(t.year == v)]} for rule in rules]
        years.append(YearResult(y, rules, len(now), int(skip.sum()), float(now.r.mean()) if len(now) else float("nan"),
                                float(now.r[~skip].mean()) if (~skip).any() else float("nan"), later))
        skips.append(skip)
    after = (date.fromisoformat(str(t.days[-1])) + timedelta(days=1)).isoformat()
    newest = learn(learning_trades(t, after, recent), recent, YEARLY_RULES)
    joined = t.where(np.isin(t.year, TEST_YEARS))
    keep = ~np.concatenate(skips)
    everything = np.ones(len(joined), bool)
    if keep.all() or not keep.any():
        return Adapting(recent, years, len(joined), int(keep.sum()), float(joined.r.mean()), float(joined.r.mean()), Difference(0.0), 1.0,
                        newest)
    observed = float(joined.r[keep].sum())
    sums = Shuffler(joined).kept_sums(joined.r, keep, shuffles, np.random.default_rng(seed))
    p = (1 + int((sums >= observed - 1e-9).sum())) / (shuffles + 1)
    gain = contrast([(1.0, _rows(joined, keep)), (-1.0, _rows(joined, everything))])
    return Adapting(recent, years, len(joined), int(keep.sum()), float(joined.r.mean()), observed / int(keep.sum()), gain, p, newest)


@dataclass
class Found:
    rule: Rule
    n_skipped: int
    n: int
    difference: float                      # average R skipped minus kept, on the trades it was found on
    p: float                               # against the best rule in shuffled results

    @property
    def p_corrected(self) -> float:
        return min(1.0, self.p * TESTS)

    @property
    def worth_testing(self) -> bool:
        return self.p_corrected < ALPHA


def whole_search(t: Table, shuffles: int = SEARCH_SHUFFLES, seed: int = 43) -> Tuple[List[Found], int]:
    """The rules the search picks today, and how many rules it tried."""
    c = Candidates(t, int(MAX_SKIPPED * len(t)))
    rules = learn(t)
    if not rules or not c.parts:
        return [], len(c.parts)
    rng, shuffler = np.random.default_rng(seed), Shuffler(t)
    best = np.concatenate([c.z_many(np.column_stack([t.r[shuffler.order(rng)] for _ in range(k)])).max(0)
                           for k in [BATCH] * (shuffles // BATCH) + [shuffles % BATCH] if k])
    out = []
    for rule in rules:
        skip = rule.skips(t)
        d = contrast([(1.0, _rows(t, ~skip)), (-1.0, _rows(t, skip))])
        z = d.value / d.se if d.known else 0.0
        out.append(Found(rule, int(skip.sum()), len(t), _gap(t, skip), (1 + int((best >= z - 1e-9).sum())) / (shuffles + 1)))
    return out, len(c.parts)


@dataclass
class Search:
    adapting: List[Adapting]
    found: List[Found]
    tried: int

    @property
    def anything(self) -> bool:
        return any(a.works for a in self.adapting) or any(f.worth_testing for f in self.found)


def search(t: Table, shuffles: int = SHUFFLES, search_shuffles: int = SEARCH_SHUFFLES, seed: int = 42) -> Search:
    found, tried = whole_search(t, search_shuffles, seed + 1)
    return Search([adapting_test(t, recent, shuffles, seed) for recent in (False, True)], found, tried)
