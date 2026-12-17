# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Economic calendar: FOMC statements, US bank holidays and USD high-impact news.

Everything here is *scheduled* information (dates, release times, titles), published
before the trading day, so the strategy may read it on any bar without lookahead.
Release outcomes (actual / forecast values) are deliberately not stored.

Files (data/calendars/, rebuilt by tools/build_calendars.py):
    fomc_statements.json   federalreserve.gov statement dates, 14:00 ET
    us_bank_holidays.json  Federal Reserve holidays (statutory rules + K.8 weekend rule)
    us_news_ff.json        Forex Factory USD high-impact events 08:00-17:00 NY + Trump speeches

Use:
    * stand-aside filters (strategies/experience.py): FOMC + bank holidays ON by default,
      one switch per news category OFF by default;
    * tagging (tag_trade / print_news_effect_report): which news fell on each trade's day,
      for measuring effects without changing any trade.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

CALENDAR_DIR = Path(__file__).resolve().parent.parent / "data" / "calendars"
FOMC_CALENDAR_PATH = CALENDAR_DIR / "fomc_statements.json"
BANK_HOLIDAY_PATH = CALENDAR_DIR / "us_bank_holidays.json"
NEWS_CALENDAR_PATH = CALENDAR_DIR / "us_news_ff.json"

# Entry window of the strategy (New York time); used to label news timing.
ENTRY_WINDOW = ("09:40", "10:30")

# Category -> title pattern (first match wins). Each category is one on/off switch.
NEWS_CATEGORIES: Tuple[Tuple[str, str], ...] = (
    ("FOMC", r"^(FOMC Statement|Federal Funds Rate|FOMC Press Conference|FOMC Economic Projections)$"),
    ("FOMC_MINUTES", r"^FOMC Meeting Minutes$"),
    ("FED_SPEAKERS", r"^(FOMC Member|Fed Chair|Fed Gov|Fed Announcement)"),
    ("CPI", r"^(Core )?CPI "),
    ("PPI", r"^(Core )?PPI "),
    ("NFP", r"^(Non-Farm Employment Change|Unemployment Rate|Average Hourly Earnings)"),
    ("ADP", r"^ADP "),
    ("JOBLESS_CLAIMS", r"^Unemployment Claims$"),
    ("PCE", r"PCE "),
    ("GDP", r"GDP "),
    ("RETAIL_SALES", r"^(Core )?Retail Sales "),
    ("ISM", r"^ISM "),
    ("JOLTS", r"^JOLTS "),
    ("CONSUMER_SENTIMENT", r"(UoM |CB Consumer Confidence)"),
    ("SP_GLOBAL_PMI", r"^(Flash|Final) .*PMI$"),
    ("REGIONAL_FED", r"^(Empire State|Philly Fed)"),
    ("TRUMP_SPEECH", r"^President Trump Speaks$"),
)
OTHER_CATEGORY = "OTHER_HIGH_IMPACT"
ALL_NEWS_CATEGORIES: Tuple[str, ...] = tuple(c for c, _ in NEWS_CATEGORIES) + (OTHER_CATEGORY,)
# Never usable as a stand-aside switch:
#   FOMC         -> already covered by the dedicated FOMC-day filter (federalreserve.gov dates);
#   TRUMP_SPEECH -> some entries are added to the calendar on the day itself, so blocking on
#                   them could use information not available before the session (lookahead).
TAG_ONLY_CATEGORIES = frozenset({"FOMC", "TRUMP_SPEECH"})
BLOCKABLE_NEWS_CATEGORIES: Tuple[str, ...] = tuple(c for c in ALL_NEWS_CATEGORIES if c not in TAG_ONLY_CATEGORIES)

_COMPILED = tuple((c, re.compile(p)) for c, p in NEWS_CATEGORIES)


def categorize(title: str) -> str:
    for cat, rx in _COMPILED:
        if rx.search(title):
            return cat
    return OTHER_CATEGORY


@dataclass(frozen=True)
class NewsEvent:
    trading_day: str  # "YYYY-MM-DD" (CME session the event belongs to)
    time_ny: pd.Timestamp
    title: str
    impact: str
    category: str

    @property
    def hm(self) -> str:
        return self.time_ny.strftime("%H:%M")

    def timing_vs_window(self) -> str:
        """BEFORE / DURING / AFTER the 09:40-10:30 entry window of its trading day."""
        if self.time_ny.strftime("%Y-%m-%d") != self.trading_day or self.hm < ENTRY_WINDOW[0]:
            return "BEFORE"
        return "DURING" if self.hm <= ENTRY_WINDOW[1] else "AFTER"


def _day(d: Any) -> str:
    return pd.Timestamp(d).strftime("%Y-%m-%d")


@lru_cache(maxsize=None)
def load_fomc_statement_dates(path: str = str(FOMC_CALENDAR_PATH)) -> Dict[str, str]:
    """Scheduled FOMC statement dates ("YYYY-MM-DD", New York) -> release time ("HH:MM" ET).

    The schedule is published by the Federal Reserve long before each meeting, so reading it
    on any bar is not lookahead. Every date in the file carries its federalreserve.gov source.
    """
    with open(path, encoding="utf-8") as f:
        cal = json.load(f)
    release = cal.get("statement_time_et", "14:00")
    return {m["statement_date"]: release for m in cal["meetings"]}


@lru_cache(maxsize=None)
def load_bank_holidays(path: str = str(BANK_HOLIDAY_PATH)) -> Dict[str, str]:
    """Federal Reserve bank holidays: "YYYY-MM-DD" -> holiday name."""
    with open(path, encoding="utf-8") as f:
        cal = json.load(f)
    return {d["date"]: d["holiday"] for d in cal["days"]}


@lru_cache(maxsize=None)
def load_news_by_day(path: str = str(NEWS_CALENDAR_PATH)) -> Dict[str, Tuple[NewsEvent, ...]]:
    """Trading day -> tuple of scheduled news events (sorted by time)."""
    with open(path, encoding="utf-8") as f:
        cal = json.load(f)
    by_day: Dict[str, List[NewsEvent]] = {}
    for e in cal["events"]:
        ev = NewsEvent(
            trading_day=e["trading_day"],
            time_ny=pd.Timestamp(e["time_ny"]),
            title=e["title"],
            impact=e["impact"],
            category=categorize(e["title"]),
        )
        by_day.setdefault(ev.trading_day, []).append(ev)
    return {d: tuple(sorted(v, key=lambda x: x.time_ny)) for d, v in by_day.items()}


def news_on(day: Any) -> Tuple[NewsEvent, ...]:
    return load_news_by_day().get(_day(day), ())


# ----------------------------------------------------------------------
# Tagging & effect report (analysis only; never changes a trade)
# ----------------------------------------------------------------------
def _ny(ts: pd.Timestamp) -> pd.Timestamp:
    ts = pd.Timestamp(ts)
    return ts.tz_convert("America/New_York").tz_localize(None) if ts.tzinfo is not None else ts


def tag_trade(trade: Any) -> Dict[str, Any]:
    """News context of one TradeRecord: events on its entry day, with timing labels."""
    entry, exit_ = _ny(trade.entry_time), _ny(trade.exit_time)
    day = entry.strftime("%Y-%m-%d")
    events = []
    for ev in news_on(day):
        if ev.time_ny < entry:
            vs_trade = "BEFORE_ENTRY"
        elif ev.time_ny <= exit_:
            vs_trade = "WHILE_OPEN"
        else:
            vs_trade = "AFTER_EXIT"
        events.append(
            {
                "category": ev.category,
                "title": ev.title,
                "time_ny": ev.time_ny.strftime("%Y-%m-%d %H:%M"),
                "impact": ev.impact,
                "vs_window": ev.timing_vs_window(),
                "vs_trade": vs_trade,
            }
        )
    return {
        "day": day,
        "fomc_day": day in load_fomc_statement_dates(),
        "bank_holiday": load_bank_holidays().get(day),
        "events": events,
        "categories": sorted({e["category"] for e in events}),
    }


def news_effect_rows(trades: Sequence[Any]) -> List[Dict[str, Any]]:
    """Per-category stats: trades on days with that category vs trades on days without any tracked news."""
    tagged = [(t, tag_trade(t)) for t in trades]
    rows: List[Dict[str, Any]] = []

    def _row(label: str, subset: Iterable[Any]) -> None:
        subset = list(subset)
        if not subset:
            return
        pnl = sum(float(t.net_pnl) for t in subset)
        r = [float(t.r_multiple) for t in subset]
        rows.append(
            {
                "group": label,
                "trades": len(subset),
                "net_pnl": pnl,
                "avg_r": sum(r) / len(r),
                "winners": sum(1 for t in subset if float(t.net_pnl) > 0),
            }
        )

    _row("ALL TRADES", (t for t, _ in tagged))
    _row("NO TRACKED NEWS", (t for t, g in tagged if not g["events"]))
    for cat in ALL_NEWS_CATEGORIES:
        if cat == "TRUMP_SPEECH":
            for when in ("BEFORE", "DURING", "AFTER"):
                _row(
                    f"TRUMP_SPEECH {when}",
                    (t for t, g in tagged if any(e["category"] == cat and e["vs_window"] == when for e in g["events"])),
                )
            continue
        _row(cat, (t for t, g in tagged if cat in g["categories"]))
    return rows


def print_news_effect_report(results: Sequence[Any]) -> None:
    """Tracking-only table: how trades on news days did. Nothing here filters or changes a trade."""
    print("\n" + "=" * 96)
    print("NEWS TRACKING (no effect on trades): trades grouped by the scheduled news on their entry day")
    print("Small samples: read as hypotheses to test on later data, not as results.")
    print("=" * 96)
    for r in results:
        if not getattr(r, "trades", None):
            continue
        print(f"\n{r.strategy_name} | {r.symbol}")
        print(f"  {'GROUP':<24} | {'TRADES':>6} | {'WINNERS':>7} | {'NET PnL ($)':>12} | {'AVG R':>6}")
        for row in news_effect_rows(r.trades):
            print(
                f"  {row['group']:<24} | {row['trades']:>6} | {row['winners']:>7} | "
                f"{row['net_pnl']:>+12.2f} | {row['avg_r']:>+5.2f}R"
            )
