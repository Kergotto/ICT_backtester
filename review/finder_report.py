# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""The new-rule search as text and as data. Decides nothing: every threshold is in review/finder.py."""

import math
from typing import Any, Dict, List

from review.finder import MAX_RULES, TEST_YEARS, TESTS, Adapting, Found, Rule, Search
from review.stats import ALPHA

NAMES = {False: "learning from all earlier trades", True: "learning from the last 12 months only"}


def _r(v: float) -> str:
    return "n/a" if not math.isfinite(v) else f"{0.0 if abs(v) < 0.005 else v:+.2f}R"


def cuts(rule: Rule) -> str:
    """The exact cut points, so a rule can be checked by hand."""
    out = []
    for b in rule.blocks:
        if (b.cut_es, b.cut_nq) == (0.5, 0.5):
            out.append(f"{b.fact} = {'yes' if b.high else 'no'}")
        else:
            out.append(f"{b.fact} {'>' if b.high else '<'} {b.cut_es:.3g} (ES), {b.cut_nq:.3g} (NQ)")
    return "; ".join(out)


def _adapting(a: Adapting) -> List[str]:
    out = [f"{NAMES[a.recent].upper()}"]
    for y in a.years:
        if not y.rules:
            out.append(f"  {y.year}: no rule was good enough to pick; all {y.n} trades kept")
        for rule, later in zip(y.rules, y.later):
            out.append(f"  {y.year}: {rule.words}")
            out.append(f"        {cuts(rule)}")
            out.append(f"        skipped {y.n_skipped} of {y.n} trades; average {_r(y.all_r)} -> {_r(y.kept_r)}")
            out.append("        skipped trades against the others: " + ", ".join(f"{v} {_r(d)}" for v, d in later.items()))
    out.append(f"  Together: {a.n_kept} of {a.n} trades kept, average {_r(a.all_r)} -> {_r(a.kept_r)} "
               f"(change {_r(a.gain.value)}, 95% interval {_r(a.gain.lo)} to {_r(a.gain.hi)})")
    out.append(f"  Chance of this or better by luck: {a.p:.3f}, corrected for {TESTS} tests: {a.p_corrected:.3f}")
    out.append("  Reading: " + ("adapting this way helped by more than luck explains."
                                if a.works else "no statistically significant improvement was found."))
    for rule in a.newest if a.works else []:
        out += [f"  Worth testing, learned the same way from the newest trades: {rule.words}", f"        {cuts(rule)}"]
    return out


def _found(f: Found) -> List[str]:
    return [f"  {f.rule.words}", f"        {cuts(f.rule)}",
            f"        skips {f.n_skipped} of {f.n} trades, which made {_r(f.difference)} against the others; "
            f"luck {f.p:.3f}, corrected {f.p_corrected:.3f}: {'worth testing' if f.worth_testing else 'not better than luck'}"]


def finder_text(s: Search) -> str:
    out = ["SEARCH FOR NEW RULES", "",
           f"1. Does adapting work? Learn before each year, test on that year ({TEST_YEARS[0]}-{TEST_YEARS[-1]})", ""]
    for a in s.adapting:
        out += _adapting(a) + [""]
    out += [f"2. The best rules in all the data (up to {MAX_RULES}, {s.tried} rules tried)", ""]
    for f in s.found:
        out += _found(f)
    if not s.found:
        out.append("  no rule was good enough to list")
    out += ["", f"If nothing were true, at most {ALPHA:.0%} of such searches would report anything.",
            "A rule here is never proven: 'worth testing' means one test on trades nobody has used yet.",
            "The size of a rule found by searching is usually too optimistic. Nothing in the strategy changes."]
    return "\n".join(out)


def _rule(rule: Rule) -> Dict[str, Any]:
    return {"words": rule.words, "cuts": cuts(rule),
            "conditions": [{"fact": b.fact, "high": b.high, "cut_es": b.cut_es, "cut_nq": b.cut_nq} for b in rule.blocks]}


def finder_data(s: Search) -> Dict[str, Any]:
    clean = lambda v: float(v) if math.isfinite(v) else None  # noqa: E731
    return {
        "adapting": [{"recent": a.recent, "n": a.n, "n_kept": a.n_kept, "all_r": clean(a.all_r), "kept_r": clean(a.kept_r),
                      "gain": clean(a.gain.value), "lo": clean(a.gain.lo), "hi": clean(a.gain.hi), "p": a.p,
                      "p_corrected": a.p_corrected, "works": a.works, "newest": [_rule(r) for r in a.newest],
                      "years": [{"year": y.year, "n": y.n, "n_skipped": y.n_skipped, "all_r": clean(y.all_r),
                                 "kept_r": clean(y.kept_r), "rules": [_rule(r) for r in y.rules],
                                 "later": [{str(k): clean(v) for k, v in d.items()} for d in y.later]} for y in a.years]}
                     for a in s.adapting],
        "found": [{**_rule(f.rule), "n_skipped": f.n_skipped, "n": f.n, "difference": clean(f.difference), "p": f.p,
                   "p_corrected": f.p_corrected, "worth_testing": f.worth_testing} for f in s.found],
        "tried": s.tried,
    }
