# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""The review as plain text and as data. Wording only: labels and numbers come from findings.py."""

import math
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Sequence

from review.cards import CARDS
from review.findings import (FAMILY, MIN_SAME_YEARS, MIN_TRADES, NO_EFFECT, PLANNED, SUPPORTED, TOO_FEW, WORTH_TESTING,
                             Finding, Review)
from review.stats import Difference

GROUP_TITLES = {"rule": "Rules (on compared with off)", "exit": "Ways to exit (compared with the fixed stop and partials)",
                "condition": "Market conditions (mechanical trades, split by one fact known at entry)"}
ALREADY_TESTED = (
    "All variants against matched random entries, 2022-2026: no statistically significant edge was found.",
    "Point values scaled to the market: did not help.",
    "Re-choosing the reward-to-risk numbers every year: no statistically significant difference was found.",
)


def _r(v: float) -> str:
    return "0.00R" if abs(v) < 0.005 else f"{v:+.2f}R"


def _interval(d: Difference) -> str:
    return f"{_r(d.value)} per trade [{_r(d.lo)}, {_r(d.hi)}]" if d.known else "not measurable"


def better(f: Finding, d: Optional[Difference] = None) -> str:
    card, d = CARDS[f.id], d or f.all
    return card.a if d.value > 0 else card.b


def finding_lines(f: Finding) -> List[str]:
    c = CARDS[f.id]
    out = [f"- {c.title} [{f.label}]", f"    {c.a}: {f.n_a} trades, {c.b}: {f.n_b} trades; difference {_interval(f.all)}"]
    if f.label == TOO_FEW:
        out.append(f"    only {f.n_compared} trades to compare, at least {MIN_TRADES} are needed")
    else:
        out.append(f"    leans to \"{better(f)}\", in {f.same_years} of {len(f.by_year)} years; "
                   f"smallest effect this data could show: {f.all.detectable:.2f}R")
    if f.group == "rule" and f.only_b[0]:
        out.append(f"    trades taken only without the rule: {f.only_b[0]}, average {_r(f.only_b[1])}")
    if f.change_label != TOO_FEW:
        out.append(f"    last 12 months {_r(f.recent.value)}, before {_r(f.before.value)}: change [{f.change_label}]")
    return out


def _years(v: float) -> str:
    n = math.ceil(v)
    return "1 year" if n == 1 else f"{n} years"


def next_test_lines(r: Review) -> List[str]:
    t = r.next_test
    if t is None:
        return ["Nothing stands out enough to test next. Keep the rules as they are and collect new trades."]
    f, c = t.finding, CARDS[t.finding.id]
    d = f.recent if t.about_change else f.all
    return [f"{c.title}: check on trades nobody has looked at (after {r.last_day}) whether \"{better(f, d)}\" is really better.",
            f"If the true effect is as large as it looks now, this needs at least {_years(t.years)} of new data at "
            "this pace. Effects picked from a list usually turn out smaller, so expect it to take longer.",
            "Write the test down before looking. Until then nothing changes in the strategy."]


def review_text(r: Review, exp_check: Sequence[Dict[str, Any]] = ()) -> str:
    n = len(r.findings)
    out = [f"STRATEGY REVIEW  {r.first_day} to {r.last_day}", "",
           f"Checked: {n} findings and their changes over time. If nothing were true, about {r.expected_by_luck:.0f} of the "
           f"{n} would still look interesting by luck."]
    missing = [f"{GROUP_TITLES[g].split(' (')[0].lower()} ({PLANNED[g]})" for g in PLANNED if not r.done[g]]
    if missing:
        out.append("Not included yet: " + ", ".join(missing) + ".")
    for wanted, title in ((SUPPORTED, "Clear in this data"), (WORTH_TESTING, "Worth testing, may be luck")):
        rows = r.with_label(wanted)
        out += ["", f"{title}: {len(rows)}"]
        out += [f"- {CARDS[f.id].title}: \"{better(f)}\" did better" for f in rows]
        changed = [f for f in r.with_label(wanted, change=True)]
        if changed:
            out.append("  changed in the last 12 months:")
            out += [f"  - {CARDS[f.id].title}: {_r(f.before.value)} before, {_r(f.recent.value)} lately" for f in changed]
    out += ["", f"No clear effect: {len(r.with_label(NO_EFFECT))}. Too few trades to say: {len(r.with_label(TOO_FEW))}.",
            "", "NEXT TEST", *next_test_lines(r)]
    for g, title in GROUP_TITLES.items():
        rows = [f for f in r.findings if f.group == g]
        if rows:
            out += ["", title.upper()]
            for f in rows:
                out += finding_lines(f)
    if exp_check:
        out += ["", "THE SAME SPLITS WITH THE EXPERIENCE RULES ON (a check, no label)"]
        out += [f"- {CARDS[e['id']].title}: {e['n_a']} and {e['n_b']} trades, {_interval(e['difference'])}" for e in exp_check]
    out += ["", "ALREADY TESTED", *[f"- {x}" for x in ALREADY_TESTED], "", "HOW TO READ IT",
            f"- {SUPPORTED}: passes a strict test corrected for all {FAMILY} checks, same direction in at least "
            f"{MIN_SAME_YEARS} calendar years. Still only this data.",
            f"- {WORTH_TESTING}: would pass if it were the only check. With this many checks some do so by luck.",
            f"- {NO_EFFECT}: not proof that there is none; smaller effects cannot be seen here.",
            "- [a, b] is the 95% interval. R is the risk of one trade. Commission is not included.",
            "- This review never tells you to switch a rule off. It chooses what to test next."]
    return "\n".join(out)


def _clean(v: Any) -> Any:
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    return None if isinstance(v, float) and not math.isfinite(v) else v


def review_data(r: Review, exp_check: Sequence[Dict[str, Any]] = ()) -> Dict[str, Any]:
    t = r.next_test
    return _clean({
        "first_day": r.first_day, "last_day": r.last_day, "done": r.done, "planned": PLANNED, "family": FAMILY,
        "expected_by_luck": r.expected_by_luck,
        "findings": [{**asdict(f), "title": CARDS[f.id].title, "better": better(f), "same_years": f.same_years,
                      "ci": [f.all.lo, f.all.hi], "p": f.all.p, "detectable": f.all.detectable} for f in r.findings],
        "next_test": t and {"id": t.finding.id, "about_change": t.about_change, "years": t.years},
        "exp_check": [{**e, "difference": asdict(e["difference"])} for e in exp_check],
    })
