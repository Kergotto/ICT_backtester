# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Draw saved trades on the candles: entry, stop and its moves, targets, partial exits, exit.

    python tools/trade_chart.py --variant grade_a_only --date 2026-10-08
    python tools/trade_chart.py --variant pure --date 2026-10 --symbol NQ     # every NQ trade of a month
    add --lang en for English labels, --structure for the market structure known at the entry (tools/structure_chart.py)

Reads the trades that tools/oos_run.py saved and the same price data; runs no backtest. Before a trade is drawn, its fills
are compared with the candles (see `check`): a trade that does not fit them is not drawn. Prices are back-adjusted for
contract rolls, so old trades show other prices than the contract had on that day. R includes slippage, not commission.
Saves data/oos/charts/<symbol>_<date>_<time>_<variant>_<lang>.png (or ..._structure.png).
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.oos_run import CONFIG_PATH, DATA_END, OUT_DIR, load_trades  # noqa: E402

CHART_DIR = OUT_DIR / "charts"
TICK = 0.25                             # ES and NQ
MINUTE = pd.Timedelta(minutes=1)
ROUNDING = 0.0051                       # the engine writes moved stops with two decimals
CANDLES = (1, 5, 15, 60)                # minutes; the first that keeps the trade within MAX_CANDLES
MAX_CANDLES = 120
BEFORE, AFTER = 40, 15                  # candles shown around the trade
TICK_STEPS = (5, 10, 15, 30, 60, 120, 240, 720, 1440)   # minutes between time labels
STOP, TARGET, INK, MUTED, GRID, CANDLE = "#d03b3b", "#2370cd", "#191919", "#666666", "#ececec", "#8a8a8a"
STYLE = {"font.family": ["Times New Roman", "DejaVu Serif"], "font.size": 12, "text.color": INK,
         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED}
WORDS = {
    "uk": {"LONG": "довга позиція", "SHORT": "коротка позиція", "entry": "Вхід", "exit": "Вихід", "partial": "Часткове закриття",
           "stop": "Стоп", "first_stop": "Початковий стоп", "moved_stop": "Переміщений стоп", "target": "Кінцева ціль",
           "tp": "Ціль {n} ({share} %)", "sub": "{variant}; свічка {m} хв; R без комісії", "x": "Час (Нью-Йорк)", "y": "Ціна, пункти"},
    "en": {"LONG": "long", "SHORT": "short", "entry": "Entry", "exit": "Exit", "partial": "Partial exit",
           "stop": "Stop", "first_stop": "First stop", "moved_stop": "Moved stop", "target": "Final target",
           "tp": "Target {n} ({share}%)", "sub": "{variant}; {m}-minute candles; R before commission", "x": "Time (New York)", "y": "Price, points"},
}


class DoesNotFit(ValueError):
    """The saved trade and the candles do not agree."""


@dataclass
class Events:
    partials: List[Tuple[pd.Timestamp, float]]      # time, price
    stops: List[Tuple[pd.Timestamp, float]]         # time, new stop; it counts from the next candle on


def events(trade: Dict[str, Any], bars: pd.DataFrame) -> Events:
    """Partial exits and stop moves from the engine's management line, which gives the hour but not the day."""
    out = Events([], [])
    now, end = pd.Timestamp(trade["entry_time"]), pd.Timestamp(trade["exit_time"])
    for step in (trade["meta"].get("management_summary") or "").split(" -> "):
        # "Changed SL a -> b [...] at t" is itself cut at the arrow: its second half starts with the new stop
        stop = re.match(r"([\d.]+)(?: \[.*\])? at (\d\d):(\d\d)$", step)
        partial = re.match(r"TP\d hit @ ([\d.]+) at (\d\d):(\d\d) ", step)
        m = stop or partial
        if not m:
            continue
        times = bars.index[(bars.index >= now) & (bars.index <= end)]
        times = times[(times.hour == int(m[2])) & (times.minute == int(m[3]))]
        if partial:                     # a trade held for days: the day on which that candle reached the price
            c = bars.loc[times]
            times = times[(c["high"] >= float(m[1])) if trade["direction"] == "LONG" else (c["low"] <= float(m[1]))]
        if not len(times):
            raise DoesNotFit(f"no candle for the step '{step}'")
        now = times[0]
        (out.stops if stop else out.partials).append((now, float(m[1])))
    return out


def check(trade: Dict[str, Any], bars: pd.DataFrame, ev: Events) -> None:
    """Entry, partial exits and exit must be where the broker rules put them, and nothing may have closed the trade earlier."""
    long = trade["direction"] == "LONG"
    way = 1 if long else -1
    entry, end = pd.Timestamp(trade["entry_time"]), pd.Timestamp(trade["exit_time"])
    if entry not in bars.index or end not in bars.index:
        raise DoesNotFit("the entry or exit candle is missing")
    if abs(bars.at[entry, "close"] + way * TICK - trade["entry_price"]) > 1e-6:
        raise DoesNotFit("the entry is not the close of its candle plus one tick")
    held = bars[(bars.index > entry) & (bars.index <= end)]
    good, bad = (held["high"], held["low"]) if long else (held["low"], held["high"])

    def first(reached: pd.Series) -> Any:
        return reached.idxmax() if reached.any() else None

    for at, price in ev.partials:
        if first((good - price) * way >= 0) != at:
            raise DoesNotFit(f"the partial target {price} was not first reached at {at}")
    stop = pd.Series(trade["stop_loss"], index=held.index)
    for at, price in ev.stops:
        stop[stop.index > at] = price
    if abs(stop.iloc[-1] - trade["final_stop_loss"]) > ROUNDING:
        raise DoesNotFit("the stop moves do not end at the saved last stop")
    stopped, done = first((bad - stop) * way <= -ROUNDING), first((good - trade["take_profit"]) * way >= 0)
    if trade["exit_reason"] == "TAKE_PROFIT":
        fits = done == end and stopped is None and trade["exit_price"] == trade["take_profit"]
    else:
        fits = (stopped in (end, None) and (bad.iloc[-1] - stop.iloc[-1]) * way <= ROUNDING and done in (end, None)
                and abs(trade["final_stop_loss"] - way * TICK - trade["exit_price"]) < 1e-6)
    if not fits:
        raise DoesNotFit("the candles close the trade at another time or price")


def candle_minutes(trade: Dict[str, Any], bars: pd.DataFrame) -> int:
    held = ((bars.index >= pd.Timestamp(trade["entry_time"])) & (bars.index <= pd.Timestamp(trade["exit_time"]))).sum()
    return next((m for m in CANDLES if held <= m * MAX_CANDLES), CANDLES[-1])


def candles(bars: pd.DataFrame, minutes: int) -> pd.DataFrame:
    if minutes == 1:
        return bars[["open", "high", "low", "close"]]
    start = bars.index.tz_convert("UTC").floor(f"{minutes}min").tz_convert(bars.index.tz)
    return bars.groupby(start).agg({"open": "first", "high": "max", "low": "min", "close": "last"})


def place(shown: pd.DataFrame, minutes: int, at: pd.Timestamp, part: float) -> float:
    """Position on the axis where candle 0 is centred on 0. part: 0.5 = inside that minute, 1 = at its close."""
    i = shown.index.searchsorted(at, side="right") - 1
    return i - 0.5 + ((at - shown.index[i]) / MINUTE + part) / minutes


def spread(levels: List[float], gap: float) -> List[float]:
    """Label heights: as close to their levels as possible, in the same order, at least `gap` apart."""
    order = sorted(range(len(levels)), key=lambda i: levels[i])
    groups: List[List[Any]] = []                    # [centre, members]; groups that touch are merged
    for i in order:
        groups.append([levels[i], [i]])
        while len(groups) > 1 and groups[-1][0] - groups[-2][0] < gap * (len(groups[-1][1]) + len(groups[-2][1])) / 2 - 1e-9:
            _, members = groups.pop()
            groups[-1][1] += members
            groups[-1][0] = sum(levels[k] for k in groups[-1][1]) / len(groups[-1][1])
    out = [0.0] * len(levels)
    for centre, members in groups:
        for k, i in enumerate(members):
            out[i] = centre + (k - (len(members) - 1) / 2) * gap
    return out


def number(value: float, spec: str, lang: str) -> str:
    text = f"{value:{spec}}".replace("-", "\u2212")
    return text.replace(".", ",") if lang == "uk" else text


def time_labels(index: pd.DatetimeIndex, minutes: int) -> Tuple[List[int], List[str]]:
    minute = index.hour * 60 + index.minute
    for step in TICK_STEPS:
        at = [i for i, m in enumerate(minute) if m % step == 0]
        if step >= minutes and len(at) <= 9:
            break
    text, day = [], index[0].date()
    for i in at:
        new = index[i].date() != day
        day = index[i].date()
        text.append(index[i].strftime("%H:%M\n%d.%m" if new else "%H:%M"))
    return at, text


def draw_candles(ax: Any, shown: pd.DataFrame, height: float) -> None:
    for up in (True, False):                        # rising candles hollow, falling candles filled: readable in black and white
        pick = [i for i, (o, c) in enumerate(zip(shown["open"], shown["close"])) if (c >= o) == up]
        c = shown.iloc[pick]
        ax.vlines(pick, c["low"], c["high"], color=CANDLE, linewidth=0.8, zorder=2)
        body = (c["close"] - c["open"]).abs().clip(lower=0.004 * height)
        ax.bar(pick, body, 0.64, bottom=c[["open", "close"]].min(axis=1), facecolor="white" if up else CANDLE,
               edgecolor=CANDLE, linewidth=0.8, zorder=3)


def label_levels(ax: Any, levels: List[Tuple[float, str, str]], height: float, lang: str) -> None:
    """Names and prices in a column on the right, each joined to its level."""
    side = ax.get_yaxis_transform()
    for (price, name, color), at in zip(levels, spread([p for p, _, _ in levels], 0.052 * height)):
        ax.plot([1.0, 1.03], [price, at], transform=side, color=color, linewidth=1, clip_on=False)
        ax.text(1.04, at, f"{name}: {number(price, '.2f', lang)}", transform=side, va="center", fontsize=11)


def finish_axes(ax: Any, shown: pd.DataFrame, minutes: int, lang: str) -> None:
    ax.set_xticks(*time_labels(shown.index, minutes))
    ax.yaxis.set_major_formatter(lambda v, _: number(v, ".0f" if v == round(v) else ".2f", lang))
    ax.set_xlabel(WORDS[lang]["x"])
    ax.set_ylabel(WORDS[lang]["y"])
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#b0b0b0")


def draw(trade: Dict[str, Any], bars: pd.DataFrame, lang: str, path: Path) -> None:
    """bars: 1-minute candles of the trade's market, with some room before the entry and after the exit."""
    ev = events(trade, bars)
    check(trade, bars, ev)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    words, long = WORDS[lang], trade["direction"] == "LONG"
    entry, end = pd.Timestamp(trade["entry_time"]), pd.Timestamp(trade["exit_time"])
    minutes = candle_minutes(trade, bars)
    shown = candles(bars, minutes)
    a, b = shown.index.searchsorted(entry, side="right") - 1, shown.index.searchsorted(end, side="right") - 1
    shown = shown.iloc[max(0, a - BEFORE): b + 1 + AFTER]
    x0, x1, right = place(shown, minutes, entry, 1), place(shown, minutes, end, 0.5), len(shown) - 0.5

    levels = [(trade["entry_price"], words["entry"], INK)]
    moved = bool(ev.stops)
    levels.append((trade["stop_loss"], words["first_stop" if moved else "stop"], STOP))
    if moved:
        levels.append((trade["final_stop_loss"], words["moved_stop"], STOP))
    targets = [(p["price"], words["tp"].format(n=p["label"][2:], share=round(100 * p["weight"]))) for p in trade["partial_targets"]]
    levels += [(price, name, TARGET) for price, name in targets + [(trade["take_profit"], words["target"])]]
    levels.append((trade["exit_price"], words["exit"], INK))

    low = min(shown["low"].min(), *(p for p, _, _ in levels))
    high = max(shown["high"].max(), *(p for p, _, _ in levels))
    pad = 0.05 * (high - low)

    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8.2, 4.9), layout="constrained")
        ax.set_xlim(-1, right + 0.5)
        ax.set_ylim(low - pad, high + pad)
        draw_candles(ax, shown, high - low)
        ax.plot([x0, x1], [trade["entry_price"]] * 2, color=INK, linewidth=1, zorder=4)
        for price, _ in targets:
            ax.plot([x0, x1], [price] * 2, color=TARGET, linewidth=1.4, dashes=(4, 3), zorder=4)
        ax.plot([x0, x1], [trade["take_profit"]] * 2, color=TARGET, linewidth=1.8, zorder=4)
        xs, ys = [x0], [trade["stop_loss"]]
        for at, price in ev.stops:
            xs.append(place(shown, minutes, at, 1))
            ys.append(price)
        ax.step(xs + [x1], ys + [ys[-1]], where="post", color=STOP, linewidth=1.8, zorder=4)

        ring = {"markeredgecolor": "white", "markeredgewidth": 1.2, "linestyle": "none", "zorder": 6, "clip_on": False}
        ax.plot(x0, trade["entry_price"], marker="^" if long else "v", color=INK, markersize=11, label=words["entry"], **ring)
        if ev.partials:
            ax.plot([place(shown, minutes, at, 0.5) for at, _ in ev.partials], [p for _, p in ev.partials], marker="o",
                    color=TARGET, markersize=9, label=words["partial"], **ring)
        ax.plot(x1, trade["exit_price"], marker="X", color=INK, markersize=11, label=words["exit"], **ring)

        label_levels(ax, levels, high - low + 2 * pad, lang)
        ax.set_title(f"{trade['symbol']}, {words[trade['direction']]}, {entry.strftime('%d.%m.%Y')}: "
                     f"{number(trade['r_multiple'], '+.2f', lang)}R", loc="left", fontsize=13, pad=22)
        ax.text(0, 1.02, words["sub"].format(variant=trade["variant_name"], m=minutes), transform=ax.transAxes, color=MUTED, fontsize=11)
        finish_axes(ax, shown, minutes, lang)
        fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False, fontsize=11)
        fig.savefig(path, dpi=200, facecolor="white")
        plt.close(fig)


def around(bars: pd.DataFrame, trade: Dict[str, Any], back: pd.Timedelta = pd.Timedelta(days=6)) -> pd.DataFrame:
    """The trade's candles with enough room on both sides for the largest candle size, weekends included."""
    room = pd.Timedelta(days=6)
    a = bars.index.searchsorted(pd.Timestamp(trade["entry_time"]) - back)
    return bars.iloc[a: bars.index.searchsorted(pd.Timestamp(trade["exit_time"]) + room)]


def price_data() -> Dict[str, pd.DataFrame]:
    """The candles the saved runs used: same files, same bad ticks dropped."""
    from core.data_loader import load_databento_pair
    from run_config import drop_bad_ticks, load_config

    cfg = load_config(str(CONFIG_PATH))
    pair = load_databento_pair(data_dir=ROOT / "data", end_date=DATA_END)
    return {s: drop_bad_ticks(cfg, s, df) for s, df in zip(("ES", "NQ"), pair)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--date", required=True, help="entry day YYYY-MM-DD, or a month YYYY-MM (New York)")
    ap.add_argument("--symbol", choices=("ES", "NQ", "ES+NQ"), default="ES+NQ")
    ap.add_argument("--lang", choices=tuple(WORDS), default="uk")
    ap.add_argument("--structure", action="store_true", help="market structure known at the entry instead of the trade itself")
    args = ap.parse_args()
    from tools.structure_chart import LOOK_BACK, draw_structure
    if not re.fullmatch(r"\d{4}-\d\d(-\d\d)?", args.date):
        raise SystemExit("--date must look like 2026-10-08 or 2026-10")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    saved = load_trades(include_calibration=True)
    if args.variant not in {t["variant"] for t in saved}:
        raise SystemExit(f"no saved trades of {args.variant}. Variants: {', '.join(sorted({t['variant'] for t in saved}))}")
    found = [t for t in saved if t["variant"] == args.variant and t["entry_time"].startswith(args.date)
             and args.symbol in (t["symbol"], "ES+NQ")]
    if not found:
        raise SystemExit(f"no saved {args.variant} trade on {args.date} ({args.symbol})")
    bars = price_data()
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    skipped = 0
    for t in sorted(found, key=lambda t: t["entry_time"]):
        when = pd.Timestamp(t["entry_time"])
        path = CHART_DIR / f"{t['symbol']}_{when:%Y-%m-%d_%H-%M}_{t['variant']}_{args.lang}{'_structure' * args.structure}.png"
        try:
            if args.structure:
                draw_structure(t, around(bars[t["symbol"]], t, LOOK_BACK), args.lang, path)
            else:
                draw(t, around(bars[t["symbol"]], t), args.lang, path)
        except DoesNotFit as e:
            skipped += 1
            print(f"Not drawn: {t['symbol']} {when:%Y-%m-%d %H:%M}: {e}")
        else:
            print(f"{t['symbol']} {t['direction']} {when:%Y-%m-%d %H:%M} {t['r_multiple']:+.2f}R: {path}")
    if skipped:
        raise SystemExit(f"{skipped} of {len(found)} trades do not fit the candles")


if __name__ == "__main__":
    main()
