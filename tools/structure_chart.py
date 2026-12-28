# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Market structure on the candles, as it was known when a saved trade was entered.

    python tools/trade_chart.py --variant grade_a_only --date 2026-10-08 --structure

Marks 5-minute swings and fair value gaps, the highs and lows of the Asian and London sessions, and the 1-minute structure
break that triggered the entry. Everything is found by the same functions the engine uses (domain/, engine/session_engine.py),
from candles closed by the entry only. The gap and the break that the engine wrote down for the trade must be among the marks,
otherwise the picture is not drawn.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from core.data_loader import resample_timeframe
from domain.fvg import track_fvgs
from domain.swings import detect_swings
from engine.session_engine import extract_session_liquidity
from tools.trade_chart import (INK, MINUTE, STOP, STYLE, TARGET, DoesNotFit, draw_candles, finish_axes, label_levels, place)

MARK = "#8a5a00"
GAP_FACE = "#f3e6cc"
BEFORE, AFTER = 75, 20                              # 1-minute candles around the entry
LOOK_BACK = pd.Timedelta(days=60)                   # a gap the engine used can be weeks old
FIVE = pd.Timedelta(minutes=5)
SWING_KNOWN_AFTER = pd.Timedelta(minutes=14)        # the engine's delay for a 5-minute swing, counted from the candle's start
NAMES = {
    "uk": {"swing_high": "Вершина 5 хв", "swing_low": "Западина 5 хв", "gap": "Розрив FVG 5 хв", "Asia": "Азія", "London": "Лондон",
           "high": "максимум", "low": "мінімум", "entry": "Вхід", "stop": "Стоп", "target": "Кінцева ціль",
           "title": "{symbol}, {day}: структура ринку на момент входу", "sub": "{variant}; свічка 1 хв; після входу свічки лише для огляду"},
    "en": {"swing_high": "Swing high 5 min", "swing_low": "Swing low 5 min", "gap": "Fair value gap 5 min", "Asia": "Asia", "London": "London",
           "high": "high", "low": "low", "entry": "Entry", "stop": "Stop", "target": "Final target",
           "title": "{symbol}, {day}: market structure at the entry", "sub": "{variant}; 1-minute candles; candles after the entry only for orientation"},
}


@dataclass
class Marks:
    swings: List[Tuple[pd.Timestamp, float, bool]]                      # minute of the extreme, price, is it a high
    gaps: List[Tuple[pd.Timestamp, float, float]]                       # start of the third candle, bottom, top
    sessions: List[Tuple[str, bool, pd.Timestamp, float, Optional[pd.Timestamp]]]    # session, high?, formed, price, taken
    trigger: Optional[Tuple[str, float, pd.Timestamp]] = None           # name of the break, level, minute
    used_gap: Optional[Tuple[pd.Timestamp, float, float]] = None        # the gap the engine named for this trade


def structure(bars: pd.DataFrame, entry: pd.Timestamp) -> Marks:
    """bars may reach past the entry: only candles closed when the entry candle closes are read."""
    known = bars[bars.index <= entry]
    five = resample_timeframe(known, "5min")
    five = five[five.index + FIVE <= entry + MINUTE]                    # an unfinished 5-minute candle is not known yet

    swings = []
    for s in detect_swings(five):
        if s["time"] + SWING_KNOWN_AFTER <= entry:
            high = s["type"] == "SwingHigh"
            two = known[(known.index >= s["time"] - FIVE) & (known.index < s["time"] + FIVE)]
            if len(two):
                swings.append((two["high"].idxmax() if high else two["low"].idxmin(), float(s["price"]), high))
    gaps = [(g.creation_time, g.bottom, g.top) for g in track_fvgs(five) if g.is_active]

    evening = (entry - pd.Timedelta(days=1)).replace(hour=18, minute=0, second=0, microsecond=0)
    sessions = []
    for p in extract_session_liquidity(known[known.index >= evening]):
        if p["session"] not in ("Asia", "London"):
            continue
        high, end = p["type"] == "BSL", entry.replace(hour=3 if p["session"] == "Asia" else 9, minute=0, second=0, microsecond=0)
        later = known[known.index >= end]
        through = later.index[(later["high"] > p["price"]) if high else (later["low"] < p["price"])]
        sessions.append((p["session"], high, p["time"], float(p["price"]), through[0] if len(through) else None))
    return Marks(swings, gaps, sessions)


def check_marks(trade: Dict[str, Any], marks: Marks, bars: pd.DataFrame) -> None:
    """The gap and the trigger the engine wrote down must be found again. Fills in marks.used_gap and marks.trigger."""
    entry = pd.Timestamp(trade["entry_time"])
    m = re.search(r"5m (?:BISI|SIBI) \[([\d.]+)-([\d.]+)\] \(formed (\d\d):(\d\d)\)", trade["meta"].get("retracement_detail") or "")
    if m:
        same = [g for g in marks.gaps if abs(g[1] - float(m[1])) < 0.006 and abs(g[2] - float(m[2])) < 0.006
                and (g[0].hour, g[0].minute) == (int(m[3]), int(m[4]))]
        if not same:
            raise DoesNotFit(f"the gap {m[0]} was not found")
        marks.used_gap = same[-1]
    m = re.match(r"1m (?:Bullish|Bearish) (CHoCH|BOS|IFVG_BOS) \(([<>]) ([\d.]+)\) at (\d\d):(\d\d)", trade["meta"].get("entry_trigger_detail") or "")
    if m:
        at, level = entry.replace(hour=int(m[4]), minute=int(m[5])), float(m[3])
        if at > entry or at not in bars.index or (bars.at[at, "close"] - level) * (1 if m[2] == ">" else -1) < 0:
            raise DoesNotFit(f"the break {m[0]} is not on the candles")
        marks.trigger = (m[1].replace("IFVG_BOS", "BOS (IFVG)"), level, at)


def draw_structure(trade: Dict[str, Any], bars: pd.DataFrame, lang: str, path: Path) -> None:
    entry = pd.Timestamp(trade["entry_time"])
    if entry not in bars.index:
        raise DoesNotFit("the entry candle is missing")
    marks = structure(bars, entry)
    check_marks(trade, marks, bars)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patheffects import withStroke

    words = NAMES[lang]
    i = bars.index.get_loc(entry)
    shown = bars.iloc[max(0, i - BEFORE): i + 1 + AFTER]
    start, last = shown.index[0], len(shown) - 0.5
    x0 = place(shown, 1, entry, 1)
    levels = [(trade["entry_price"], words["entry"], INK), (trade["stop_loss"], words["stop"], STOP),
              (trade["take_profit"], words["target"], TARGET)]
    low = min(shown["low"].min(), *(p for p, _, _ in levels))
    high = max(shown["high"].max(), *(p for p, _, _ in levels))
    pad = 0.05 * (high - low)
    evening = (entry - pd.Timedelta(days=1)).replace(hour=18, minute=0)
    long, rim = trade["direction"] == "LONG", [withStroke(linewidth=3, foreground="white")]

    def x(at: pd.Timestamp, part: float = 0.5) -> float:
        return place(shown, 1, max(at, start), part) if at >= start else -0.5

    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8.2, 4.9), layout="constrained")
        ax.set_xlim(-1, last + 0.5)
        ax.set_ylim(low - pad, high + pad)
        named = False
        for gap in marks.gaps:                      # this session's gaps and the one the trade used
            at, bottom, top = gap
            if (at < evening and gap != marks.used_gap) or top < low or bottom > high:
                continue
            ax.fill_between([x(at), x0], bottom, top, facecolor=GAP_FACE, edgecolor=MARK, linewidth=0.8, zorder=1,
                            label=None if named else words["gap"])
            named = True
        draw_candles(ax, shown, high - low)
        for session, is_high, at, price, taken in marks.sessions:
            if low <= price <= high and (taken is None or taken > start):
                ax.plot([x(at), x(taken) if taken is not None else x0], [price] * 2, color=MARK, linewidth=1.6, dashes=(6, 2), zorder=4)
                ax.annotate(f"{words[session]}, {words['high' if is_high else 'low']}", (x(at) + 1.5, price), (0, 3 if is_high else -3),
                            textcoords="offset points", fontsize=10.5, va="bottom" if is_high else "top", zorder=7, path_effects=rim)
        for is_high, sign in ((True, "v"), (False, "^")):
            pts = [(x(at), price + (1 if is_high else -1) * 0.02 * (high - low)) for at, price, h in marks.swings if h == is_high and at >= start]
            if pts:
                ax.plot(*zip(*pts), marker=sign, linestyle="none", color="white", markeredgecolor=MARK, markeredgewidth=1.4, markersize=7,
                        zorder=5, label=words["swing_high" if is_high else "swing_low"])
        if marks.trigger is not None:
            name, level, at = marks.trigger
            end = x(at, 1)
            ax.plot([max(-0.5, end - 14), end], [level] * 2, color=INK, linewidth=1.4, linestyle=(0, (1, 1.2)), zorder=5)
            ax.annotate(name, (end - 1.5, level), (0, 4 if long else -4), textcoords="offset points", fontsize=10.5, ha="right",
                        va="bottom" if long else "top", zorder=7, path_effects=rim)     # on the side price has just left for
        for price, _, color in levels:
            ax.plot([x0, last], [price] * 2, color=color, linewidth=1.8, zorder=4)
        ax.axvline(x0, color="#b0b0b0", linewidth=0.8, zorder=1)
        ax.plot(x0, trade["entry_price"], marker="^" if long else "v", color=INK, markersize=11, linestyle="none",
                markeredgecolor="white", markeredgewidth=1.2, zorder=8, label=words["entry"])
        label_levels(ax, levels, high - low + 2 * pad, lang)
        ax.set_title(words["title"].format(symbol=trade["symbol"], day=entry.strftime("%d.%m.%Y")), loc="left", fontsize=13, pad=22)
        ax.text(0, 1.02, words["sub"].format(variant=trade["variant_name"]), transform=ax.transAxes, color="#666666", fontsize=11)
        finish_axes(ax, shown, 1, lang)
        fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False, fontsize=11)
        fig.savefig(path, dpi=200, facecolor="white")
        plt.close(fig)
