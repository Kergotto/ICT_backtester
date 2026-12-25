# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Plain numbers for both sides of a comparison: what a trader wants to see beside the verdict.

Nothing is judged here and no period is chosen: every calendar year is always shown, and "recent" is the
same last 12 months the review already uses. R does not include commission, as in the rest of the review.
"""

from typing import Any, Dict, Iterable, Optional, Sequence

from review.findings import RECENT_FROM, Comparison
from review.stats import Trades, day


def biggest_drop(trades: Trades) -> float:
    """Largest fall of the running total of R from its highest point so far (0 at the start), by exit time."""
    total = top = drop = 0.0
    for t in sorted(trades, key=lambda t: (t.get("exit_time") or t["entry_time"])[:19]):   # New York times
        total += t["r_multiple"]
        top = max(top, total)
        drop = max(drop, top - total)
    return drop


def _average(trades: Trades) -> Dict[str, Any]:
    return {"n": len(trades), "avg": sum(t["r_multiple"] for t in trades) / len(trades) if trades else None}


def side(trades: Trades, years: Iterable[str], recent_from: str = RECENT_FROM) -> Dict[str, Any]:
    return {**_average(trades), "total": sum(t["r_multiple"] for t in trades), "drop": biggest_drop(trades),
            "years": {y: _average([t for t in trades if day(t)[:4] == y]) for y in years},
            "recent": _average([t for t in trades if day(t) >= recent_from]),
            "before": _average([t for t in trades if day(t) < recent_from])}


def side_by_side(comparisons: Sequence[Comparison]) -> Dict[str, Any]:
    out = {}
    for c in comparisons:
        years = sorted({day(t)[:4] for t in [*c.a, *c.b]})
        out[c.id] = {"a": side(c.a, years), "b": side(c.b, years)}
    return out


def mismatch(review: Dict[str, Any], numbers: Dict[str, Any]) -> Optional[str]:
    """The first finding whose saved result does not belong to these trades, or None."""
    for f in review["findings"]:
        x = numbers.get(f["id"])
        if x is None:
            continue
        same = (x["a"]["n"], x["b"]["n"]) == (f["n_a"], f["n_b"])
        if not same or (f["all"]["value"] is not None and abs(x["a"]["avg"] - x["b"]["avg"] - f["all"]["value"]) > 1e-9):
            return f["id"]
    return None
