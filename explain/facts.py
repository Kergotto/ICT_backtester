# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Named facts for an explanation, built only from saved engine output (plain dicts in, no files)."""

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence

NO_EDGE = "no statistically significant edge was found"
EDGE = "a statistically significant edge over random entries was found"

TARGET_NAMES = {     # {side} becomes high or low
    "SESSION_LONDON": "the {side} of the London session",
    "SESSION_ASIA": "the {side} of the Asia session",
    "NY_OPENING_RANGE_LOW": "the {side} of the New York opening range",
    "NY_OPENING_RANGE_HIGH": "the {side} of the New York opening range",
    "15MIN_POOL": "a 15-minute {side}",
    "1H_POOL": "a 1-hour {side}",
    "4H_POOL": "a 4-hour {side}",
    "EQUAL_HL_15MIN": "equal 15-minute {side}s",
    "EQUAL_HL_1H": "equal 1-hour {side}s",
    "WEEKEND_GAP_START": "the near edge of a weekend gap",
    "WEEKEND_GAP_FILL": "the far edge of a weekend gap",
}

TRIGGER_NAMES = {
    "CHoCH": "the first break against the previous short-term direction (CHoCH)",
    "BOS": "a break in the direction of the short-term move (BOS)",
    "IFVG_BOS": "a break through a fair value gap that had pointed the other way (IFVG)",
}

SETUP_NAMES = {
    "SMT_REVERSAL_MODEL": "a reversal after ES and NQ disagreed at a swept level (SMT divergence)",
    "ATH_SMT_CONTINUATION": "a continuation near the all-time high, supported by an SMT divergence",
    "1M_COUNTER_BOS_ONLY": "a trend continuation after only a small 1-minute pullback, "
                           "with no 5-minute gap or range midpoint reached",
    "5M_FVG_RETRACE": "a trend continuation after a pullback into a 5-minute fair value gap",
    "5M_EQ_RETRACE": "a trend continuation after a pullback to or past the midpoint of the 5-minute range",
    "5M_FVG_AND_EQ": "a trend continuation after a pullback into a 5-minute fair value gap "
                     "that also reached the midpoint of the 5-minute range",
    "5M_OTE_RETRACE": "a trend continuation after a deep pullback (the 0.62-0.79 Fibonacci zone)",
}

OUTCOMES = {
    "W": "a win",
    "L": "a loss",
    "BE": "an exit at a stop that had been moved",
}


@dataclass(frozen=True)
class Fact:
    id: str
    text: str                       # exactly what the reader sees
    meaning: str                    # what the writer is told about it
    sign: int = 0                   # -1 / +1 for results where the direction matters, else 0


@dataclass
class FactSheet:
    kind: str                       # "result" or "trade"
    title: str
    facts: Dict[str, Fact] = field(default_factory=dict)
    required: List[str] = field(default_factory=list)

    def add(self, id: str, text: Any, meaning: str, value: Optional[float] = None, required: bool = False) -> None:
        if id in self.facts:
            raise ValueError(f"duplicate fact id: {id}")
        sign = 0 if value is None else (value > 0) - (value < 0)
        self.facts[id] = Fact(id, str(text), meaning, sign)
        if required:
            self.required.append(id)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "title": self.title,
            "required": list(self.required),
            "facts": [{"id": f.id, "text": f.text, "meaning": f.meaning} for f in self.facts.values()],
        }


def fmt_r(x: float, digits: int = 2) -> str:
    s = f"{x:+.{digits}f}"
    return ("0." + "0" * digits if float(s) == 0 else s) + "R"


def result_facts(row: Dict[str, Any], trades: Sequence[Dict[str, Any]], stats: Dict[str, Any]) -> FactSheet:
    """One variant on one market over the out-of-sample years.

    row: a row of tools/oos_stats.py's build(); stats: its top level (alpha, power, primary_tests);
    trades: the same variant and market, calibration month already excluded.
    """
    if row["n"] != len(trades):
        raise ValueError(f"statistics cover {row['n']} trades but {len(trades)} were given")
    if row.get("p_value") is None:
        raise ValueError("this row has no random-entry comparison yet")
    combined = row["symbol"] == "ES+NQ"
    p_adj = row["p_holm_primary"] if combined else row["p_holm_full"]
    found = p_adj < stats["alpha"]

    s = FactSheet("result", f"{row['name']} on {row['symbol']}")
    s.add("strategy", row["name"], "name of the rule set that was tested")
    s.add("market", "ES and NQ together" if combined else row["symbol"], "market tested")
    days = sorted(t["entry_time"][:10] for t in trades)
    s.add("period", f"{days[0]} to {days[-1]}", "first and last trade day of the test")
    s.add("n_trades", f"{row['n']:,}", "number of trades in the test")
    s.add("r_unit", "1R is the distance from the entry to the first stop", "definition of the unit R")
    s.add("avg_r", fmt_r(row["mean"]), "average result per trade after slippage, before commission",
          row["mean"], required=True)
    s.add("ci", f"{fmt_r(row['lo'])} to {fmt_r(row['hi'])}",
          "95% confidence interval of the average result", required=True)
    s.add("ci_level", "95%", "confidence level of that interval")
    s.add("random_avg_r", fmt_r(row["random_avg_r"]),
          "average result of random entries with the same stops, targets and hours", row["random_avg_r"])
    s.add("p_value", f"{row['p_value']:.2f}",
          "share of random simulations that did at least as well as the strategy")
    s.add("p_adjusted", f"{p_adj:.2f}", "the same p-value corrected for testing several variants")
    s.add("verdict", EDGE if found else NO_EDGE,
          "the conclusion of the test; use it as it is, never rephrase it", required=True)
    s.add("verdict_reason", f"the corrected p-value of {p_adj:.2f} is {'' if found else 'not '}below "
                            f"the {stats['alpha']:.2f} limit", "why the test ends in that conclusion")
    s.add("mde", f"{row['mde']:.2f}R",
          "smallest average edge per trade this many trades would probably have detected; "
          "smaller edges cannot be ruled out")
    s.add("power", f"{stats['power']:.0%}", "probability of detecting an edge of that size")

    by_year: Dict[str, List[float]] = {}
    for t in trades:
        by_year.setdefault(t["entry_time"][:4], []).append(t["r_multiple"])
    totals = {y: sum(v) for y, v in sorted(by_year.items())}
    for y, total in totals.items():
        s.add(f"year_{y}", f"{fmt_r(total, 1)} over {len(by_year[y])} trades in {y}",
              f"total result of {y}", total)
    if len(totals) > 1:
        best, worst = max(totals, key=totals.get), min(totals, key=totals.get)
        s.add("best_year", f"{best} ({fmt_r(totals[best], 1)})", "year with the highest total")
        s.add("worst_year", f"{worst} ({fmt_r(totals[worst], 1)})", "year with the lowest total")
        s.add("years_positive", f"{sum(v > 0 for v in totals.values())} of {len(totals)}",
              "how many calendar years ended above zero")
    cal = row.get("calibration")
    if cal:
        s.add("dev_month_avg_r", fmt_r(cal["mean"]),
              "average result in the month the rules were developed on; not part of the test", cal["mean"])
        s.add("dev_month_trades", cal["n"], "number of trades in that development month")
    return s


def _target_text(raw: str) -> str:
    m = re.match(r"(\w+) (?:\((BSL|SSL) )?@ ([\d.]+)", raw)
    if not m or m.group(1) not in TARGET_NAMES:
        return raw.replace("_", " ").lower()
    name, side, price = m.groups()
    return TARGET_NAMES[name].format(side="high" if side == "BSL" else "low") + f" at {price}"


def _trigger_text(raw: str) -> str:
    m = re.fullmatch(r"1m (?:Bullish|Bearish) (\w+) \(([<>]) ([\d.]+)\) at (\d\d:\d\d)", raw)
    if not m or m.group(1) not in TRIGGER_NAMES:
        return raw
    kind, side, price, at = m.groups()
    return f"a 1-minute candle closed {'above' if side == '>' else 'below'} {price} at {at}, {TRIGGER_NAMES[kind]}"


def _management_text(raw: str) -> str:
    """Stop moves and partial exits, in order.

    The last steps of the engine's line (how the rest closed, the label, the PnL) are left out on
    purpose: it says "changed SL" even when partials made the trade positive and the stop never
    moved. The exit is described by _exit_text() from the actual stop prices instead.
    """
    raw = re.sub(r"Changed SL ([\d.]+) -> ([\d.]+)", r"Changed SL \1 to \2", raw)
    out = []
    for step in raw.split(" -> "):
        m = re.match(r"Changed SL ([\d.]+) to ([\d.]+) .*at (\d\d:\d\d)$", step)
        if m:
            out.append(f"the stop was moved from {m[1]} to {m[2]} at {m[3]}")
            continue
        m = re.match(r"TP(\d) hit @ ([\d.]+) at (\d\d:\d\d) \(cut (\d+)%, ([-+\d.]+R)\)$", step)
        if m:
            out.append(f"{m[4]}% was closed at partial target {m[1]} ({m[2]}, {m[5]}) at {m[3]}")
    return "; then ".join(out)


def _exit_text(t: Dict[str, Any], moved: bool) -> str:
    if t["exit_reason"] == "TAKE_PROFIT":
        return "price reached the final target"
    if t["exit_reason"] in ("STOP_LOSS", "BE_TRAILED_SL"):
        return "price reached the moved stop" if moved else "price reached the original stop"
    return t["exit_reason"].replace("_", " ").lower()


def _breakdown_text(t: Dict[str, Any]) -> str:
    """How the parts of the position add up to the trade's R (same prices and weights as the engine)."""
    way = 1 if t["direction"] == "LONG" else -1
    risk = abs(t["entry_price"] - t["stop_loss"])
    points = way * (t["exit_price"] - t["entry_price"])
    weights = {p["label"]: p for p in t.get("partial_targets") or []}
    hit = [weights[f"TP{n}"] for n in re.findall(r"TP(\d) hit @", t["meta"].get("management_summary") or "")]
    if not hit:
        side = "in favour of" if points > 0 else "against"
        where = "at the entry price" if points == 0 else f"{abs(points):.2f} points {side} the trade"
        return f"the whole position closed at {t['exit_price']:.2f}, {where}, and the starting risk was {risk:.2f} points"
    rest = 1 - sum(p["weight"] for p in hit)
    parts = [(f"the {p['weight']:.0%} closed at partial target {p['label'][2:]}",
              p["weight"] * way * (p["price"] - t["entry_price"]) / risk) for p in hit]
    parts.append((f"the remaining {rest:.0%} closed at {t['exit_price']:.2f}", rest * points / risk))
    if abs(sum(r for _, r in parts) - t["r_multiple"]) > 1e-3:
        raise ValueError(f"the parts of the {t['entry_time']} trade do not add up to its result")
    text = "; ".join(f"{name} contributed {fmt_r(r)}" for name, r in parts)
    shown = sum(round(r, 2) for _, r in parts)
    return text + (" (rounded)" if abs(shown - round(t["r_multiple"], 2)) > 1e-6 else "")


def _stop_side_text(t: Dict[str, Any]) -> str:
    gap = (1 if t["direction"] == "LONG" else -1) * (t["final_stop_loss"] - t["entry_price"])
    if gap == 0:
        return "the moved stop was exactly at the entry price"
    return f"the moved stop was {'already on the profitable' if gap > 0 else 'still on the losing'} side of the entry"


def trade_facts(t: Dict[str, Any], outcome: str, stop_moved: bool) -> FactSheet:
    """One saved trade. `outcome` is W / L / BE from tools/oos_run.py."""
    m = t["meta"]
    t_in, t_out = datetime.fromisoformat(t["entry_time"]), datetime.fromisoformat(t["exit_time"])
    s = FactSheet("trade", f"{t['symbol']} {t['direction']} on {t_in:%Y-%m-%d} ({t['variant_name']})")
    s.add("strategy", t["variant_name"], "name of the rule set that took the trade")
    s.add("market", t["symbol"], "market traded")
    s.add("direction", t["direction"].lower(), "long or short")
    s.add("date", f"{t_in:%Y-%m-%d}", "trade day")
    s.add("entry_time", f"{t_in:%H:%M} New York time", "entry time")
    s.add("exit_time", f"{t_out:%H:%M}" if t_in.date() == t_out.date() else f"{t_out:%Y-%m-%d %H:%M}", "exit time")
    s.add("setup", SETUP_NAMES.get(m["retracement_type"], m["retracement_type"].replace("_", " ").lower()),
          "why the rules were interested", required=True)
    s.add("setup_detail", m["retracement_detail"], "the engine's own note about the setup")
    s.add("trigger", _trigger_text(m["entry_trigger_detail"]), "the closed candle that triggered the entry")
    s.add("entry_price", f"{t['entry_price']:.2f}", "entry price")
    s.add("stop_price", f"{t['stop_loss']:.2f}", "first stop price")
    s.add("stop_anchor", m["sl_anchor_detail"], "which candle the first stop was placed behind")
    s.add("risk_points", f"{abs(t['entry_price'] - t['stop_loss']):.2f} points", "distance from entry to first stop")
    s.add("target", _target_text(m["target_type"]), "final target")
    s.add("planned_rr", f"{m['planned_rr']:.2f}R", "planned reward if the final target is reached")
    if t["variant"] != "pure":      # Layer 1 alone does not grade setups
        s.add("grade", m["grade"], "setup grade given before the entry")
    s.add("liquidity_taken", m["liquidity_already_taken"].lower(),
          "low / medium / high: how much of the nearby liquidity had already been taken before the entry")
    management = _management_text(m.get("management_summary") or "")
    if management:
        s.add("management", management, "stop moves and partial exits, in order")
    s.add("exit_reason", _exit_text(t, stop_moved), "why the trade closed", required=True)
    if stop_moved and t["exit_reason"] in ("STOP_LOSS", "BE_TRAILED_SL"):
        s.add("stop_side", _stop_side_text(t), "where the last stop was compared with the entry")
    s.add("breakdown", _breakdown_text(t), "how the parts of the position add up to the result", required=True)
    s.add("outcome", OUTCOMES[outcome], "how the trade is counted", required=True)
    s.add("result_r", fmt_r(t["r_multiple"]), "result after slippage, before commission",
          t["r_multiple"], required=True)
    s.add("net_pnl", f"{'-' if t['net_pnl'] < 0 else '+'}${abs(t['net_pnl']):,.2f}",
          "result in dollars after slippage and commission", t["net_pnl"])
    s.add("one_trade", "One trade cannot show whether the strategy works",
          "reminder that belongs in every trade explanation", required=True)
    s.add("price_note", "Prices are back-adjusted, so they can differ from the levels on a TradingView chart",
          "note about price levels")
    return s
