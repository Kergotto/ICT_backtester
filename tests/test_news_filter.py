# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only

import datetime as dt
from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest

from strategies.experience import ExperienceConfig, ICTExperienceLayer, load_fomc_statement_dates
from strategies.news_calendar import (
    ALL_NEWS_CATEGORIES,
    BLOCKABLE_NEWS_CATEGORIES,
    OTHER_CATEGORY,
    categorize,
    load_bank_holidays,
    load_news_by_day,
    tag_trade,
)


def _layer(**kw) -> ICTExperienceLayer:
    return ICTExperienceLayer(replace(ExperienceConfig.full(), **kw))


# ---------------------------------------------------------------- defaults
def test_calendar_defaults():
    full, pure = ExperienceConfig.full(), ExperienceConfig.pure_strategy()
    assert full.enable_fomc_day_filter is True and full.enable_bank_holiday_filter is True
    assert full.blocked_news_categories == ()
    assert pure.enable_fomc_day_filter is False and pure.enable_bank_holiday_filter is False
    assert pure.blocked_news_categories == ()
    pure_layer = ICTExperienceLayer(pure)
    assert pure_layer.check_calendar_day(dt.date(2026, 10, 28)) is None  # FOMC
    assert pure_layer.check_calendar_day(dt.date(2026, 10, 12)) is None  # Columbus Day


# ---------------------------------------------------------------- FOMC
def test_fomc_filter_blocks_only_statement_days():
    layer = _layer()
    msg = layer.check_fomc_day(dt.date(2026, 10, 28))
    assert msg is not None and "FOMC day" in msg and "14:00 ET" in msg
    assert layer.check_fomc_day(dt.date(2026, 10, 27)) is None  # meeting day 1: no statement
    assert layer.check_fomc_day(dt.date(2026, 10, 29)) is None
    assert _layer(enable_fomc_day_filter=False).check_fomc_day(dt.date(2026, 10, 28)) is None


def test_fomc_calendar_covers_the_data_sample():
    dates = sorted(load_fomc_statement_dates())
    assert len(dates) == len(set(dates))
    assert dates[0] <= "2021-11-08" and dates[-1] >= "2026-11-08"
    for year in ("2022", "2023", "2024", "2025", "2026"):
        assert sum(d.startswith(year) for d in dates) == 8


def test_ff_fomc_entries_match_federal_reserve_dates():
    fed = {d for d in load_fomc_statement_dates() if d >= "2021-10-01"}
    ff = {d for d, evs in load_news_by_day().items() if any(e.title == "FOMC Statement" for e in evs)}
    assert ff == fed


# ---------------------------------------------------------------- bank holidays
def test_bank_holidays_follow_fed_weekend_rule():
    hol = load_bank_holidays()
    assert hol["2026-10-12"] == "Columbus Day"
    assert hol["2026-11-11"] == "Veterans Day"
    assert "2026-07-03" not in hol and "2026-07-04" not in hol  # Saturday: Reserve Banks open Friday
    assert hol["2022-06-20"].startswith("Juneteenth")  # Sunday -> Monday
    assert hol["2022-12-26"] == "Christmas Day"
    for year in range(2022, 2027):
        assert 9 <= sum(d.startswith(str(year)) for d in hol) <= 11
    assert all(pd.Timestamp(d).weekday() < 5 for d in hol)


def test_bank_holiday_filter():
    msg = _layer().check_bank_holiday(dt.date(2026, 10, 12))
    assert msg is not None and "Columbus Day" in msg
    assert _layer().check_bank_holiday(dt.date(2026, 10, 13)) is None
    assert _layer(enable_bank_holiday_filter=False).check_bank_holiday(dt.date(2026, 10, 12)) is None


def test_calendar_order_fomc_first():
    msg = _layer(blocked_news_categories=("FOMC_MINUTES", "FED_SPEAKERS")).check_calendar_day("2026-10-28")
    assert msg is not None and msg.startswith("FOMC day")


# ---------------------------------------------------------------- news
def test_categories():
    assert categorize("Core CPI m/m") == "CPI"
    assert categorize("CPI y/y") == "CPI"
    assert categorize("Core PPI m/m") == "PPI"
    assert categorize("Non-Farm Employment Change") == "NFP"
    assert categorize("ADP Non-Farm Employment Change") == "ADP"
    assert categorize("Unemployment Claims") == "JOBLESS_CLAIMS"
    assert categorize("Core PCE Price Index m/m") == "PCE"
    assert categorize("Advance GDP q/q") == "GDP"
    assert categorize("Core Retail Sales m/m") == "RETAIL_SALES"
    assert categorize("ISM Services PMI") == "ISM"
    assert categorize("JOLTS Job Openings") == "JOLTS"
    assert categorize("Prelim UoM Consumer Sentiment") == "CONSUMER_SENTIMENT"
    assert categorize("Flash Manufacturing PMI") == "SP_GLOBAL_PMI"
    assert categorize("FOMC Meeting Minutes") == "FOMC_MINUTES"
    assert categorize("FOMC Member Powell Speaks") == "FED_SPEAKERS"
    assert categorize("FOMC Statement") == "FOMC"
    assert categorize("President Trump Speaks") == "TRUMP_SPEECH"
    assert categorize("30-y Bond Auction") == OTHER_CATEGORY
    assert "FOMC" not in BLOCKABLE_NEWS_CATEGORIES and "TRUMP_SPEECH" not in BLOCKABLE_NEWS_CATEGORIES
    assert set(BLOCKABLE_NEWS_CATEGORIES) < set(ALL_NEWS_CATEGORIES)


def test_news_calendar_covers_sample_and_window():
    days = sorted(load_news_by_day())
    assert days[0] <= "2021-11-08" and days[-1] >= "2026-11-08"
    for evs in load_news_by_day().values():
        for e in evs:
            assert e.category == "TRUMP_SPEECH" or "08:00" <= e.hm <= "17:00"


def test_news_switches_off_by_default_and_block_when_on():
    cpi_day = next(d for d, evs in sorted(load_news_by_day().items())
                   if d >= "2026-10-01" and any(e.category == "CPI" for e in evs))
    assert _layer().check_news_day(cpi_day) is None
    msg = _layer(blocked_news_categories=("CPI",)).check_news_day(cpi_day)
    assert msg is not None and msg.startswith("News day: CPI")
    assert _layer(blocked_news_categories=("PPI",)).check_news_day("2026-10-25") is None  # Sunday
    with pytest.raises(ValueError):
        _layer(blocked_news_categories=("TRUMP_SPEECH",)).check_news_day(cpi_day)


def test_trade_tagging_timing():
    day = next(d for d, evs in sorted(load_news_by_day().items())
               if any(e.category == "CPI" and e.hm == "08:30" for e in evs))
    trade = SimpleNamespace(entry_time=pd.Timestamp(f"{day} 09:45"), exit_time=pd.Timestamp(f"{day} 10:20"))
    tag = tag_trade(trade)
    cpi = [e for e in tag["events"] if e["category"] == "CPI"]
    assert cpi and all(e["vs_trade"] == "BEFORE_ENTRY" and e["vs_window"] == "BEFORE" for e in cpi)
    assert "CPI" in tag["categories"]
    # An evening Trump speech belongs to the next weekday's session and is BEFORE its window.
    evening = [e for evs in load_news_by_day().values() for e in evs
               if e.category == "TRUMP_SPEECH" and e.time_ny.hour >= 18]
    assert evening and all(e.timing_vs_window() == "BEFORE" for e in evening)
