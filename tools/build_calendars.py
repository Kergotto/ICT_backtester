# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Build the news / holiday calendars in data/calendars/ from their sources.

    python tools/build_calendars.py <path/to/forexfactory_calendar.csv>

1. us_bank_holidays.json: Federal Reserve holidays, generated from the statutory
   holiday rules (5 U.S.C. 6103) plus the Fed's weekend rule, and checked against
   the official K.8 table for 2026-2030 before anything is written.
2. us_news_ff.json: USD high-impact events released 08:00-17:00 New York time,
   plus every "President Trump Speaks" entry (any impact, any time), taken from a
   public Forex Factory calendar export (all times GMT in the export).

Only scheduled information goes into the files. Actual / forecast / previous
values are dropped on purpose: the backtester must never see a release outcome.
"""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "calendars"

FIRST_YEAR, LAST_YEAR = 2021, 2026
NEWS_FROM, NEWS_TO = "2021-10-01", "2026-12-31"
NY_WINDOW = ("08:00", "17:00")
FF_SOURCE_URL = "https://github.com/janickfarrell/newfac/releases/download/calendar-data/forexfactory_calendar.csv"
K8_URL = "https://www.federalreserve.gov/aboutthefed/k8.htm"

# Official K.8 table ("Holidays Observed by the Federal Reserve System 2026-2030",
# last update July 8, 2026), copied from the page. Used only to validate the rules below.
K8_TABLE = {
    "New Year's Day": ["2026-01-01", "2027-01-01", "2028-01-01", "2029-01-01", "2030-01-01"],
    "Birthday of Martin Luther King, Jr.": ["2026-01-19", "2027-01-18", "2028-01-17", "2029-01-15", "2030-01-21"],
    "Washington's Birthday": ["2026-02-16", "2027-02-15", "2028-02-21", "2029-02-19", "2030-02-18"],
    "Memorial Day": ["2026-05-25", "2027-05-31", "2028-05-29", "2029-05-28", "2030-05-27"],
    "Juneteenth National Independence Day": ["2026-06-19", "2027-06-19", "2028-06-19", "2029-06-19", "2030-06-19"],
    "Independence Day": ["2026-07-04", "2027-07-04", "2028-07-04", "2029-07-04", "2030-07-04"],
    "Labor Day": ["2026-09-07", "2027-09-06", "2028-09-04", "2029-09-03", "2030-09-02"],
    "Columbus Day": ["2026-10-12", "2027-10-11", "2028-10-09", "2029-10-08", "2030-10-14"],
    "Veterans Day": ["2026-11-11", "2027-11-11", "2028-11-11", "2029-11-11", "2030-11-11"],
    "Thanksgiving Day": ["2026-11-26", "2027-11-25", "2028-11-23", "2029-11-22", "2030-11-28"],
    "Christmas Day": ["2026-12-25", "2027-12-25", "2028-12-25", "2029-12-25", "2030-12-25"],
}


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> dt.date:
    """n-th (1-based) weekday of a month; n = -1 gives the last one. Monday = 0."""
    if n > 0:
        d = dt.date(year, month, 1)
        d += dt.timedelta(days=(weekday - d.weekday()) % 7)
        return d + dt.timedelta(weeks=n - 1)
    nxt = dt.date(year + (month == 12), month % 12 + 1, 1)
    d = nxt - dt.timedelta(days=1)
    return d - dt.timedelta(days=(d.weekday() - weekday) % 7)


def statutory_holidays(year: int) -> dict[str, dt.date]:
    """Legal public holidays (5 U.S.C. 6103) on their nominal dates."""
    h = {
        "New Year's Day": dt.date(year, 1, 1),
        "Birthday of Martin Luther King, Jr.": _nth_weekday(year, 1, 0, 3),
        "Washington's Birthday": _nth_weekday(year, 2, 0, 3),
        "Memorial Day": _nth_weekday(year, 5, 0, -1),
        "Independence Day": dt.date(year, 7, 4),
        "Labor Day": _nth_weekday(year, 9, 0, 1),
        "Columbus Day": _nth_weekday(year, 10, 0, 2),
        "Veterans Day": dt.date(year, 11, 11),
        "Thanksgiving Day": _nth_weekday(year, 11, 3, 4),
        "Christmas Day": dt.date(year, 12, 25),
    }
    if year >= 2021:  # Juneteenth enacted June 17, 2021
        h["Juneteenth National Independence Day"] = dt.date(year, 6, 19)
    return h


def fed_closed_days(year: int) -> list[dict]:
    """Days the Federal Reserve Banks are closed (K.8 weekend rule).

    Saturday holiday: Reserve Banks open the preceding Friday -> no closed weekday.
    Sunday holiday: all Federal Reserve offices closed the following Monday.
    """
    out = []
    for name, d in statutory_holidays(year).items():
        if d.weekday() == 5:
            continue
        observed = d + dt.timedelta(days=1) if d.weekday() == 6 else d
        out.append({"date": observed.isoformat(), "holiday": name, "nominal_date": d.isoformat()})
    return sorted(out, key=lambda x: x["date"])


def _validate_rules_against_k8() -> None:
    for name, dates in K8_TABLE.items():
        for i, expected in enumerate(dates):
            got = statutory_holidays(2026 + i)[name].isoformat()
            if got != expected:
                raise SystemExit(f"Holiday rule mismatch vs K.8: {name} {2026 + i}: {got} != {expected}")
    # K.8 footnotes: Saturday 2026-07-04 -> Reserve Banks open Friday 07-03; Sunday 2027-07-04 -> closed 07-05.
    c26 = {x["date"] for x in fed_closed_days(2026)}
    c27 = {x["date"] for x in fed_closed_days(2027)}
    assert "2026-07-03" not in c26 and "2026-07-04" not in c26
    assert "2027-07-05" in c27 and "2027-06-18" not in c27 and "2027-12-24" not in c27


def build_holidays() -> dict:
    _validate_rules_against_k8()
    days = [x for y in range(FIRST_YEAR, LAST_YEAR + 1) for x in fed_closed_days(y)]
    return {
        "description": "US bank holidays: weekdays on which the Federal Reserve Banks are closed. "
        "The bank-holiday filter blocks new entries on these New York calendar dates.",
        "rule": "Statutory holiday dates (5 U.S.C. 6103). Federal Reserve weekend rule (K.8): a holiday on "
        "Saturday -> Reserve Banks open the preceding Friday (no closed weekday); a holiday on Sunday -> "
        "closed the following Monday.",
        "validated_against": f"{K8_URL} (2026-2030 table, last update July 8, 2026): exact match.",
        "generated_by": "tools/build_calendars.py",
        "days": days,
    }


def _ny_trading_day(ts_ny: pd.Timestamp) -> str:
    """CME trading-day convention: anything from 18:00 ET belongs to the next weekday's session."""
    d = ts_ny.normalize()
    if ts_ny.hour >= 18:
        d += pd.Timedelta(days=1)
    while d.weekday() >= 5:
        d += pd.Timedelta(days=1)
    return d.strftime("%Y-%m-%d")


def build_news(ff_csv: Path) -> dict:
    df = pd.read_csv(ff_csv, encoding="utf-8-sig", dtype=str).fillna("")
    df = df[(df.currency == "USD") & df.time.str.match(r"^\d{1,2}:\d{2}$")].copy()
    utc = pd.to_datetime(
        pd.to_datetime(df["date"], format="%a %b %d %Y").dt.strftime("%Y-%m-%d") + " " + df.time
    ).dt.tz_localize("UTC")
    df["ny"] = utc.dt.tz_convert("America/New_York")
    df = df[(df.ny >= pd.Timestamp(NEWS_FROM, tz="America/New_York"))
            & (df.ny < pd.Timestamp(NEWS_TO, tz="America/New_York") + pd.Timedelta(days=1))]
    df["hm"] = df.ny.dt.strftime("%H:%M")
    trump = df.event.str.fullmatch("President Trump Speaks")
    high_in_window = (df.impact == "High") & (df.hm >= NY_WINDOW[0]) & (df.hm <= NY_WINDOW[1])
    sel = df[high_in_window | trump].sort_values("ny", kind="stable")
    events = [
        {
            "trading_day": _ny_trading_day(r.ny),
            "time_ny": r.ny.strftime("%Y-%m-%d %H:%M"),
            "title": r.event,
            "impact": r.impact,
        }
        for r in sel.itertuples()
    ]
    # Drop exact duplicates (same title at the same minute), keep order.
    seen, uniq = set(), []
    for e in events:
        k = (e["time_ny"], e["title"])
        if k not in seen:
            seen.add(k)
            uniq.append(e)
    return {
        "description": "USD high-impact news (Forex Factory impact rating as stored for each date) released "
        f"{NY_WINDOW[0]}-{NY_WINDOW[1]} New York time, plus every 'President Trump Speaks' entry at any time "
        "and any impact. Scheduled time and title only; no actual/forecast values.",
        "source": f"Forex Factory calendar, public export {FF_SOURCE_URL} (scraped from forexfactory.com, times GMT, "
        "converted to America/New_York).",
        "retrieved": dt.date.today().isoformat(),
        "trading_day_rule": "CME convention: events at or after 18:00 ET count for the next weekday's session.",
        "impact_note": "Forex Factory re-rates events over time (e.g. Unemployment Claims is Medium from March 2026); "
        "the rating stored for each date is used as-is.",
        "generated_by": "tools/build_calendars.py",
        "events": uniq,
    }


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hol = build_holidays()
    news = build_news(Path(sys.argv[1]))
    (OUT_DIR / "us_bank_holidays.json").write_text(json.dumps(hol, indent=1) + "\n", encoding="utf-8")
    with open(OUT_DIR / "us_news_ff.json", "w", encoding="utf-8", newline="\n") as f:
        head = {k: v for k, v in news.items() if k != "events"}
        f.write(json.dumps(head, indent=1)[:-2] + ',\n "events": [\n')
        f.write(",\n".join("  " + json.dumps(e) for e in news["events"]))
        f.write("\n ]\n}\n")
    print(f"holidays: {len(hol['days'])} days; news: {len(news['events'])} events")


if __name__ == "__main__":
    main()
