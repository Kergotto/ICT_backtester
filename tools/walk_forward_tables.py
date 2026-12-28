# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Walk-forward result with commission inside R and whole trading days (ES and NQ together) as the unit.

    python tools/walk_forward_tables.py             # every table (about 10 minutes, mostly random entries)
    python tools/walk_forward_tables.py --jobs 1    # one process, less memory
    python tools/walk_forward_tables.py show        # print the saved tables again

Definitions, readings and limitations: docs/walk_forward_tables.md. Reads the saved trades and the report of
tools/walk_forward.py, runs no backtest and chooses nothing. Saves data/oos/walk_forward/net_tables.json / .txt
and every random run's average as net_random_<variant>_<version>.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_log import run_log  # noqa: E402
from tools import walk_forward as wf  # noqa: E402
from tools.oos_stats import ALPHA, mde  # noqa: E402

RUNS, YEAR_RUNS, SEED = 10_000, 2_000, 42
POINT_VALUE = {"ES": 50.0, "NQ": 20.0}
VERSIONS = ("walk-forward", "frozen")
NAMES = {"pure": "Pure", "exp_fixed_sl": "Exp (Fixed SL)"}
FAMILY = wf.EARLIER_TESTS + len(wf.TUNED)
MEMORY_MB = 2_300                      # one random-entry process, bars included
Trade = Dict[str, Any]


# ----------------------------------------------------------------------------- R with commission

def risk_usd(t: Trade) -> float:
    return abs(t["entry_price"] - t["stop_loss"]) * POINT_VALUE[t["symbol"]] * t["quantity"]


def cost_r(t: Trade) -> float:
    return t["commission"] / risk_usd(t)


def net_r(t: Trade) -> float:
    return t["r_multiple"] - cost_r(t)


def check_r(trades: Sequence[Trade]) -> None:
    """R with commission must equal the trade's net dollars over its dollars at risk."""
    bad = [t for t in trades if abs(net_r(t) - t["net_pnl"] / risk_usd(t)) > 1e-6]
    if bad:
        raise SystemExit(f"{len(bad)} trades whose R does not follow from their dollars, first: {bad[0]['entry_time']}")


# ----------------------------------------------------------------------------- whole days

def day(t: Trade) -> str:
    return t["entry_time"][:10]


def day_table(rows: Sequence[Trade], value: Callable[[Trade], float] = net_r) -> np.ndarray:
    """One row per trading day: [sum of R, trades]."""
    cells: Dict[str, List[float]] = {}
    for t in rows:
        c = cells.setdefault(day(t), [0.0, 0.0])
        c[0] += value(t)
        c[1] += 1
    return np.array([cells[d] for d in sorted(cells)], float).reshape(-1, 2)


def _resampled(a: np.ndarray, seed: int, boot: int) -> np.ndarray:
    """Column sums of `boot` samples of the rows of `a`, drawn with replacement."""
    rng = np.random.default_rng(seed)
    out = np.empty((boot, a.shape[1]))
    step = max(1, 2_000_000 // len(a))
    for i in range(0, boot, step):
        k = min(step, boot - i)
        out[i:i + k] = a[rng.integers(0, len(a), size=(k, len(a)))].sum(1)
    return out


def day_stats(rows: Sequence[Trade], seed: int = SEED, boot: int = wf.BOOT) -> Dict[str, float]:
    """Average R, its error and 95% interval with whole days as the unit."""
    if not rows:
        return {"trades": 0, "days": 0, "avg_r": None, "total_r": 0.0, "se": None, "lo": None, "hi": None}
    a = day_table(rows)
    s, n = a[:, 0], a[:, 1]
    mean, days = s.sum() / n.sum(), len(a)
    se = float(np.sqrt(days / (days - 1) * ((s - mean * n) ** 2).sum()) / n.sum()) if days > 1 else float("nan")
    q = _resampled(a, seed, boot)
    lo, hi = np.percentile(q[:, 0] / q[:, 1], [2.5, 97.5])
    return {"trades": int(n.sum()), "days": days, "avg_r": float(mean), "total_r": float(s.sum()), "se": se,
            "lo": float(lo), "hi": float(hi)}


def paired(a: Sequence[Trade], b: Sequence[Trade], seed: int = SEED, boot: int = wf.BOOT) -> Dict[str, float]:
    """Average R of `a` minus `b`; a pair is everything both did on one day, a one-sided day counts."""
    cells: Dict[str, List[float]] = {}
    for col, rows in ((0, a), (2, b)):
        for t in rows:
            c = cells.setdefault(day(t), [0.0] * 4)
            c[col] += net_r(t)
            c[col + 1] += 1
    m = np.array([cells[d] for d in sorted(cells)], float)
    q, tot = _resampled(m, seed, boot), m.sum(0)
    lo, hi = np.percentile(q[:, 0] / q[:, 1] - q[:, 2] / q[:, 3], [2.5, 97.5])
    return {"days": len(m), "diff": float(tot[0] / tot[1] - tot[2] / tot[3]), "lo": float(lo), "hi": float(hi)}


# ----------------------------------------------------------------------------- random entries

def shared_day_runs(rows: Sequence[Trade], windows: Dict[str, Dict[str, Tuple[int, int]]], bars: Dict[str, Any],
                    days: Sequence[str], runs: int, rng: np.random.Generator) -> np.ndarray:
    """Average R (without commission) of every random run in which each real day becomes ONE random day.

    ES and NQ trades of a real day land on the same random day and one coin flips both directions, so trades
    that went the same way still do. Everything else is matched as in tools/oos_random_test.py.
    """
    from tools.oos_random_test import geometry, simulate

    real_days = sorted({day(t) for t in rows})
    if len(real_days) > len(days):
        raise ValueError(f"{len(real_days)} real days, only {len(days)} days to draw from")
    where = {d: i for i, d in enumerate(real_days)}
    pick = np.argsort(rng.random((runs, len(days))), axis=1)[:, :len(real_days)]
    flip = rng.random((runs, len(real_days))) < 0.5
    total = np.zeros(runs)
    for sym in ("ES", "NQ"):
        sym_rows = [t for t in rows if t["symbol"] == sym]
        if not sym_rows:
            continue
        first, count = (np.array([windows[sym][d][k] for d in days]) for k in (0, 1))
        col = np.array([where[day(t)] for t in sym_rows])
        at = pick[:, col]
        entry = first[at] + (rng.random(at.shape) * count[at]).astype(np.int64)
        long = np.array([t["direction"] == "LONG" for t in sym_rows])[None, :] ^ flip[:, col]
        risk, part_d, part_w, tp_d = geometry(sym_rows)
        total += simulate(bars[sym], entry.ravel(), long.ravel(), np.tile(risk, runs), np.tile(part_d, (runs, 1)),
                          np.tile(part_w, (runs, 1)), np.tile(tp_d, runs)).reshape(at.shape).sum(1)
    return total / len(rows)


def independent_average(rows: Sequence[Trade], windows: Dict[str, Tuple[int, int]], bars: Any, days: Sequence[str],
                        runs: int, rng: np.random.Generator) -> float:
    """Average R (without commission) of random entries for one index, drawn as in tools/oos_random_test.py."""
    from tools.oos_random_test import geometry, simulate

    n = len(rows)
    first, count = (np.array([windows[d][k] for d in days]) for k in (0, 1))
    pick = np.argsort(rng.random((runs, len(days))), axis=1)[:, :n]
    if pick.shape[1] < n:
        raise ValueError(f"{n} trades, only {len(days)} days to draw from")
    entry = first[pick] + (rng.random(pick.shape) * count[pick]).astype(np.int64)
    long = rng.random(pick.shape) < 0.5
    risk, part_d, part_w, tp_d = geometry(rows)
    return float(simulate(bars, entry.ravel(), long.ravel(), np.tile(risk, runs), np.tile(part_d, (runs, 1)),
                          np.tile(part_w, (runs, 1)), np.tile(tp_d, runs)).mean())


def tradable_days(variant: str, bars: Dict[str, Any]) -> Tuple[Dict[str, Dict[str, Tuple[int, int]]], List[str]]:
    """Entry-window bars per index, and the test-year days the variant could trade on both indices."""
    from run_config import build_strategy, load_config
    from strategies.news_calendar import load_bank_holidays, load_fomc_statement_dates
    from tools.oos_random_test import window_bars_by_day

    strat = build_strategy(load_config(str(wf.CONFIG_PATH)), variant, "ES")
    exp = strat.experience_config
    skip = (set(load_fomc_statement_dates()) if exp.enable_fomc_day_filter else set()) | \
           (set(load_bank_holidays()) if exp.enable_bank_holiday_filter else set())
    windows = {s: window_bars_by_day(b, strat.entry_start_time, strat.entry_end_time) for s, b in bars.items()}
    days = sorted(d for d in windows["ES"].keys() & windows["NQ"].keys()
                  if d[:4] in wf.TEST_YEARS and d < wf.DATA_END[:10] and d not in skip
                  and not wf.CALIBRATION[0] <= d <= wf.CALIBRATION[1])
    return windows, days


def random_job(job: Tuple[str, str, List[Trade], int, int, int]) -> Dict[str, Any]:
    """All random entries for one variant and version (run in its own process)."""
    from tools.oos_random_test import load_bars

    variant, version, rows, seed, runs, year_runs = job
    bars = load_bars()
    windows, days = tradable_days(variant, bars)
    shared = shared_day_runs(rows, windows, bars, days, runs, np.random.default_rng([SEED, seed]))
    rng, cells = np.random.default_rng([SEED, seed, 1]), {}
    for year in wf.TEST_YEARS:
        for sym in ("ES", "NQ"):
            part = [t for t in rows if wf.year_of(t) == year and t["symbol"] == sym]
            if part:
                cells[f"{year} {sym}"] = independent_average(part, windows[sym], bars[sym], [d for d in days if d[:4] == year],
                                                             year_runs, rng)
    return {"key": (variant, version), "shared": shared.tolist(), "cells": cells, "days": len(days)}


# ----------------------------------------------------------------------------- tables

def versions(res: Dict[str, List[Trade]], variant: str, report: Dict[str, Any]) -> Dict[str, List[Trade]]:
    """The joined test-year trades of both versions, exactly those of the registered report."""
    x = report["variants"][variant]
    out = {"walk-forward": [t for w in x["windows"] for t in res[w["chosen"]] if wf.year_of(t) == w["test_year"]],
           "frozen": [t for t in res[wf.frozen_label(variant)] if wf.year_of(t) in wf.TEST_YEARS]}
    for name, j in (("walk-forward", x["joined"]), ("frozen", x["frozen_joined"])):
        rows = out[name]
        if len(rows) != j["trades"] or abs(wf.avg_r(rows) - j["avg_r"]) > 1e-9:
            raise SystemExit(f"{variant} {name}: the saved trades do not belong to the saved report")
        per_day = [(t["symbol"], day(t)) for t in rows]
        if len(set(per_day)) != len(per_day):
            raise SystemExit(f"{variant} {name}: more than one trade per index and day")
    return out


def edges(variant: str, ps: Dict[str, float]) -> List[str]:
    return [f"{p} {ps[p]:.2f}" for p in wf.TUNED[variant] if ps[p] in (wf.GRID[p][0], wf.GRID[p][-1])]


def choices(res: Dict[str, List[Trade]], variant: str, report: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The registered choice per window, and what the same rule picks with commission inside R (information only)."""
    net = {lb: [{**t, "r_multiple": net_r(t)} for t in rows] for lb, rows in res.items() if lb.split("|")[0] == variant}
    out = []
    for w in report["variants"][variant]["windows"]:
        again = wf.choose(net, variant, w["train_years"])[0]
        out.append({"test_year": w["test_year"], "chosen": w["chosen"], "at_edge": edges(variant, wf.parse_label(w["chosen"])[1]),
                    "chosen_with_commission": again})
    return out


def account(rows: Sequence[Trade]) -> Dict[str, float]:
    """Daily Sharpe and largest drawdown: of two accounts added together (one per index), as in tools/oos_run.py
    summary, and of a single account. The fall in dollars is the same, only the share of the account differs."""
    import pandas as pd

    from run_config import load_config
    from tools.oos_run import table_metrics

    days = pd.bdate_range(f"{wf.TEST_YEARS[0]}-01-01", wf.DATA_END[:10], inclusive="left")
    days = days[(days < pd.Timestamp(wf.CALIBRATION[0])) | (days > pd.Timestamp(wf.CALIBRATION[1]))]
    capital = float(load_config(str(wf.CONFIG_PATH)).engine["initial_capital"])
    m = table_metrics(list(rows), 2 * capital, days)
    return {**{k: m[k] for k in ("sharpe", "dd_pct", "dd_usd", "pnl", "pf")}, "capital": capital,
            "dd_pct_one_account": table_metrics(list(rows), capital, days)["dd_pct"]}


def cell_rows(rows: Sequence[Trade], cells: Dict[str, float]) -> List[Dict[str, Any]]:
    """Average R by year and by index beside random entries on days of the same year."""
    out = []
    for year in (*wf.TEST_YEARS, "all"):
        for sym in ("ES", "NQ", "ES+NQ"):
            part = [t for t in rows if year in ("all", wf.year_of(t)) and sym in ("ES+NQ", t["symbol"])]
            rand = [cells[f"{wf.year_of(t)} {t['symbol']}"] - cost_r(t) for t in part]
            out.append({"year": year, "symbol": sym, **day_stats(part), "random_avg_r": float(np.mean(rand)) if part else None})
    return out


def build(res: Dict[str, List[Trade]], report: Dict[str, Any], randoms: Dict[tuple, Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"runs": RUNS, "year_runs": YEAR_RUNS, "seed": SEED, "variants": {}}
    for variant in wf.TUNED:
        x, main = report["variants"][variant], {}
        both = versions(res, variant, report)
        for name, rows in both.items():
            j = x["joined" if name == "walk-forward" else "frozen_joined"]
            s, r = day_stats(rows), randoms[(variant, name)]
            cost, shared, gross = float(np.mean([cost_r(t) for t in rows])), np.array(r["shared"]), wf.avg_r(rows)
            symbols: Dict[str, set] = {}
            for t in rows:
                symbols.setdefault(day(t), set()).add(t["symbol"])
            main[name] = {**s, "cost_r": cost, "both_index_days": sum(len(v) == 2 for v in symbols.values()),
                          "random_avg_r": j["random_avg_r"] - cost, "p_registered": j["p_value"], "p_holm": j.get("p_holm"),
                          "p_shared_day": (1 + int((shared >= gross - 1e-12).sum())) / (len(shared) + 1),
                          "random_shared_avg_r": float(shared.mean()) - cost, "random_shared_sd": float(shared.std(ddof=1)),
                          "mde": mde(s["se"]), "mde_adjusted": mde(s["se"], ALPHA / FAMILY), **account(rows),
                          "cells": cell_rows(rows, r["cells"])}
        out["variants"][variant] = {"main": main, "paired": paired(both["walk-forward"], both["frozen"]),
                                    "windows": choices(res, variant, report)}
    return out


def _r(v: Any) -> str:
    return "-" if v is None else f"{v:+.3f}"


def text(d: Dict[str, Any]) -> str:
    lines = ["WALK-FORWARD, TEST YEARS 2024-2026, ES AND NQ TOGETHER (development month left out)",
             "R includes slippage and commission. Intervals: 95%, whole trading days resampled, ES and NQ together.", ""]
    head = (f"{'':<15} {'version':<13} {'trades':>6} {'days':>5} {'avg R':>7} {'95% interval':>17} {'total R':>8} {'random':>7} "
            f"{'p':>6} {'Holm':>6} {'p shared':>8} {'detect.':>8} {'(/8)':>6} {'Sharpe':>7} {'max DD':>7}")
    lines += [head, "-" * len(head)]
    for v, x in d["variants"].items():
        for name, m in x["main"].items():
            holm = "-" if m["p_holm"] is None else f"{m['p_holm']:.3f}"
            lines.append(f"{NAMES[v]:<15} {name:<13} {m['trades']:>6} {m['days']:>5} {_r(m['avg_r']):>7} "
                         f"{'[' + _r(m['lo']) + ', ' + _r(m['hi']) + ']':>17} {m['total_r']:>+8.1f} {_r(m['random_avg_r']):>7} "
                         f"{m['p_registered']:>6.3f} {holm:>6} {m['p_shared_day']:>8.3f} {m['mde']:>8.3f} {m['mde_adjusted']:>6.3f} "
                         f"{m['sharpe']:>7.2f} {m['dd_pct']:>6.1f}%")
    lines += ["", "p: registered test, one-sided. Holm: corrected for 8 tests. p shared: extra check outside the registered plan, an ES and",
              "an NQ trade of one day stay on one random day. detect.: smallest effect found with 80% power, (/8) with the correction.",
              "Sharpe and max DD: closed trades, two accounts added together (one per index); one account is given below.", ""]
    for v, x in d["variants"].items():
        p = x["paired"]
        lines.append(f"{NAMES[v]}: walk-forward minus frozen {_r(p['diff'])}R [{_r(p['lo'])}, {_r(p['hi'])}], {p['days']} days")
        for name, m in x["main"].items():
            lines.append(f"   {name}: commission {m['cost_r']:.4f}R per trade; both indices traded on {m['both_index_days']} days; "
                         f"random entries with shared days {_r(m['random_shared_avg_r'])}R, SD {m['random_shared_sd']:.4f}; "
                         f"largest fall ${m['dd_usd']:,.0f} = {m['dd_pct_one_account']:.1f}% of one ${m['capital']:,.0f} account, "
                         f"{m['dd_pct']:.1f}% of two")
    lines += ["", "CHOSEN NUMBERS"]
    for v, x in d["variants"].items():
        for w in x["windows"]:
            same = w["chosen"] == w["chosen_with_commission"]
            lines.append(f"  {NAMES[v]:<15} test {w['test_year']}: {wf._short(w['chosen'])}; at the edge of the grid: "
                         f"{', '.join(w['at_edge']) or 'none'}; with commission in R the rule picks "
                         + ("the same set" if same else wf._short(w["chosen_with_commission"])))
    lines += ["  The grid is not widened. Training windows overlap, so a stable choice is weak evidence."]
    for name in VERSIONS:
        lines += ["", f"BY YEAR AND INDEX, {name.upper()} (description only)"]
        for v, x in d["variants"].items():
            for c in x["main"][name]["cells"]:
                if c["trades"]:
                    lines.append(f"  {NAMES[v]:<15} {c['year']:<5} {c['symbol']:<6} {c['trades']:>5} trades  {_r(c['avg_r'])}R "
                                 f"[{_r(c['lo'])}, {_r(c['hi'])}]  random {_r(c['random_avg_r'])}R")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- command

def run(jobs: int) -> None:
    from tools.oos_run import available_memory_mb

    wf._refuse(wf.check_prereg() + wf.check_chunks())
    report = json.loads((wf.OUT_DIR / "report.json").read_text(encoding="utf-8"))
    res = wf.load_results()
    check_r([t for rows in res.values() for t in rows])
    work = [(v, name, rows, i * 2 + k, RUNS, YEAR_RUNS) for i, v in enumerate(wf.TUNED)
            for k, (name, rows) in enumerate(versions(res, v, report).items())]
    jobs = max(1, min(jobs, len(work), int(available_memory_mb() // MEMORY_MB)))
    print(f"Random entries: {len(work)} parts, {jobs} at a time ...", flush=True)
    if jobs == 1:
        done = [random_job(w) for w in work]
    else:
        with ProcessPoolExecutor(jobs) as pool:
            done = list(pool.map(random_job, work))
    d = build(res, report, {r["key"]: r for r in done})
    for r in done:
        (wf.OUT_DIR / f"net_random_{'_'.join(r['key'])}.csv").write_text(
            "run,avg_r_with_commission\n" + "".join(
                f"{i},{x - d['variants'][r['key'][0]]['main'][r['key'][1]]['cost_r']:.10f}\n" for i, x in enumerate(r["shared"])),
            encoding="utf-8")
    (wf.OUT_DIR / "net_tables.json").write_text(json.dumps(d, indent=1), encoding="utf-8")
    (wf.OUT_DIR / "net_tables.txt").write_text(text(d) + "\n", encoding="utf-8")
    print(text(d))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", choices=("run", "show"), default="run")
    ap.add_argument("--jobs", type=int, default=2, help="processes for the random entries (default 2, capped by free memory)")
    args = ap.parse_args()
    if args.cmd == "show":
        path = wf.OUT_DIR / "net_tables.json"
        if not path.exists():
            raise SystemExit("There are no saved tables yet: run tools/walk_forward_tables.py first")
        print(text(json.loads(path.read_text(encoding="utf-8"))))
    else:
        run(args.jobs)


if __name__ == "__main__":
    with run_log("walk_forward_tables"):
        main()
