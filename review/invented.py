# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Invented trades to check the review before it is trusted: with no weakness, or with a planted one.

Same size and period as the real sets (1,789 mechanical trades, 539 with the experience rules), R values
of a similar shape and spread, ES and NQ often sharing a day's result.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from review.conditions import comparisons
from review.findings import Comparison, Review, review

FIRST_DAY, LAST_DAY = "2022-03-14", "2026-11-06"
N_PURE, N_EXP = 1789, 539
OUTCOMES = np.array([-1.03, -0.35, 0.10, 1.00, 2.10, 3.40])
CHANCES = np.array([0.55, 0.06, 0.05, 0.14, 0.14, 0.06])
OUTCOMES = OUTCOMES - OUTCOMES @ CHANCES   # average exactly 0R: no edge anywhere
SAME_DAY_SAME_RESULT = 0.6
# trades each rule removes / that replace them (from a few to many, like the real rules)
RULES: Dict[str, Tuple[int, int]] = {
    "grading": (190, 40), "min_grade_A": (230, 60), "ath_regime": (25, 20), "exhaustion": (70, 15),
    "anti_chasing": (30, 5), "symbol_sl": (90, 80), "one_trade_es_nq": (260, 0), "discr_targets": (80, 30),
    "lot_rounding": (0, 0), "dual_5m": (150, 20), "fvg_spent": (75, 25), "no_retrace_smt": (180, 20),
    "two_sided": (65, 0), "tp1_distance": (62, 5), "significant_smt": (90, 10), "fomc": (20, 0),
    "bank_holiday": (12, 0),
}
EXITS = {"exp_single_tp": 0.6, "exp_vol_scaled": 0.7, "grade_a_only": 0.45}   # share of trades that end differently

Trade = Dict[str, Any]


def _days() -> List[str]:
    days = pd.bdate_range(FIRST_DAY, LAST_DAY).strftime("%Y-%m-%d")
    return [d for d in days if not "2026-09-29" <= d <= "2026-10-30"]


DAYS = _days()


def _draw(rng: np.random.Generator, n: int) -> np.ndarray:
    return rng.choice(OUTCOMES, size=n, p=CHANCES)


def _trade(d: int, symbol: str, r: float, minute: int = 0) -> Trade:
    return {"entry_time": f"{DAYS[d]}T{9 + (40 + minute) // 60:02d}:{(40 + minute) % 60:02d}:00", "symbol": symbol,
            "r_multiple": float(r)}


def pure_rows(rng: np.random.Generator, weak: Optional[Tuple[str, float]] = None) -> List[Trade]:
    """Mechanical trades with random facts. weak = (fact, effect): trades with the fact above its middle get +effect/2,
    the others -effect/2."""
    n_days = len(DAYS)
    slots = np.sort(rng.choice(2 * n_days, N_PURE, replace=False))
    per_day, own = _draw(rng, n_days), _draw(rng, N_PURE)
    shared = rng.random(n_days) < SAME_DAY_SAME_RESULT
    trend, gap = rng.normal(size=n_days), rng.normal(size=n_days)
    volatility = np.exp(np.cumsum(rng.normal(0, 0.03, n_days)))
    high = np.abs(np.cumsum(rng.normal(0, 0.3, n_days)))
    rows = []
    for k, s in enumerate(slots):
        d, nq = divmod(int(s), 2)
        minute = int(rng.integers(0, 51))
        t = _trade(d, "NQ" if nq else "ES", per_day[d] if shared[d] else own[k], minute)
        sign = 1 if rng.random() < 0.55 else -1
        t.update(is_nq=nq, is_long=int(sign > 0), setup_smt_reversal_model=int(rng.random() < 0.4), trend_20=sign * trend[d],
                 typical_range_bp=volatility[d] * (1.4 if nq else 1.0), below_high=high[d], overnight_gap=sign * gap[d],
                 liq_taken=int(rng.integers(0, 3)), minutes_from_open=10.0 + minute, planned_rr=float(rng.uniform(1.4, 4.0)))
        rows.append(t)
    if weak:
        fact, effect = weak
        middle = np.median([t[fact] for t in rows])
        for t in rows:
            t["r_multiple"] += effect / 2 if t[fact] > middle else -effect / 2
    return rows


def rule_and_exit_comparisons(rng: np.random.Generator, weak: Optional[Tuple[str, float]] = None) -> List[Comparison]:
    """weak = (rule, effect): the trades this rule removes are better by `effect` R, so the rule costs money."""
    n_days = len(DAYS)
    base_days = np.sort(rng.choice(n_days, N_EXP, replace=False))
    base = [_trade(int(d), "NQ" if rng.random() < 0.5 else "ES", r) for d, r in zip(base_days, _draw(rng, N_EXP))]
    out = []
    for rule, (removed, replaced) in RULES.items():
        gone = set(rng.choice(N_EXP, replaced, replace=False).tolist())
        extra_r = _draw(rng, removed) + (weak[1] if weak and weak[0] == rule else 0.0)
        extra = [_trade(int(d), "NQ" if rng.random() < 0.5 else "ES", r, 30) for d, r in
                 zip(rng.choice(n_days, removed, replace=False), extra_r)]
        out.append(Comparison(rule, "rule", base, [t for i, t in enumerate(base) if i not in gone] + extra))
    for key, share in EXITS.items():
        other = _draw(rng, N_EXP)
        changed = rng.random(N_EXP) < share
        out.append(Comparison(key, "exit", [{**t, "r_multiple": float(other[i])} if changed[i] else t
                                            for i, t in enumerate(base)], base))
    return out


def invented_review(seed: int, weak_rule: Optional[Tuple[str, float]] = None,
                    weak_fact: Optional[Tuple[str, float]] = None) -> Review:
    rng = np.random.default_rng(seed)
    parts = rule_and_exit_comparisons(rng, weak_rule) + comparisons(pure_rows(rng, weak_fact))
    return review(parts, FIRST_DAY, LAST_DAY)
