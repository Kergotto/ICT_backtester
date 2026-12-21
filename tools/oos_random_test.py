# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Matched random-entry test of the out-of-sample trades (Stage 3, step 5).

    python tools/oos_random_test.py                 # 10,000 random runs per variant
    python tools/oos_random_test.py --runs 2000     # quicker
    python tools/oos_random_test.py --self-check    # replay the real trades through the simulator

Question: is a variant's average R better than random entries with the same
trade count, session and risk? For every real trade, each random run makes one
matched random trade:

- same index (ES or NQ) and the same number of trades;
- a random out-of-sample trading day (no day twice in one run), a random 1m bar
  inside the strategy's entry window (09:40-10:30 NY, both ends included), a
  random direction;
- the same stop distance in points (from the fill), the same partial targets
  (distance and weight) and the same final target distance as the real trade;
- the engine's fill rules: market entry at the bar close + 1 tick of slippage,
  exits only from the next bar on, stop checked first in every bar (fill 1 tick
  worse), partials and target filled at their price, open at the end of the data
  -> closed at the last close. The stop never moves.
- R exactly as the engine computes it: points P&L / initial risk in points
  (slippage included, commission not).
- Variants with the FOMC / bank-holiday stand-aside switched on draw only from
  days they could trade.

p-value (one-sided) = (1 + runs whose average R >= the variant's) / (runs + 1).

Limit: the two trailing-stop variants are compared with random trades whose stop
never moves, so their test mixes entry and trade management. The fixed-stop
variants (Pure, Exp Fixed SL, Exp Single TP1) are matched exactly; --self-check
proves the simulator reproduces their real trades' R.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.oos_run import CALIBRATION, CHUNKS, CONFIG_PATH, DATA_END, OUT_DIR, load_trades  # noqa: E402

FIXED_STOP_VARIANTS = ("pure", "exp_fixed_sl", "exp_single_tp", "exp_vol_scaled")
# Variants of the first 5-year run (v1.1-frozen), in the order they draw from the random stream.
# Variants added later draw after them, so the first run's p-values stay exactly reproducible.
FIRST_RUN_VARIANTS = ("pure", "exp_fixed_sl", "exp_single_tp", "allow_grade_b", "grade_a_only")
MAX_BLOCK_ELEMS = 6_000_000


class Bars:
    """One index's 1m bars over the whole out-of-sample range, as numpy arrays."""

    def __init__(self, df: pd.DataFrame, tick: float):
        self.ts = df.index
        self.high = df["high"].to_numpy(float)
        self.low = df["low"].to_numpy(float)
        self.close = df["close"].to_numpy(float)
        self.n = len(df)
        self.tick = tick
        self.ns = df.index.asi8 if df.index.tz is None else df.index.tz_convert("UTC").asi8

    def index_of(self, ts: pd.Timestamp) -> int:
        i = int(self.ts.searchsorted(ts))
        if i >= self.n or self.ts[i] != ts:
            raise KeyError(ts)
        return i


def window_bars_by_day(bars: Bars, start_t, end_t) -> Dict[str, Tuple[int, int]]:
    """NY day -> (first bar index, number of bars) of the entry window."""
    t = bars.ts.time
    days = bars.ts.strftime("%Y-%m-%d")
    mask = (t >= start_t) & (t <= end_t)
    out: Dict[str, Tuple[int, int]] = {}
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return out
    d = days[idx]
    cut = np.flatnonzero(d[1:] != d[:-1]) + 1
    for lo, hi in zip(np.r_[0, cut], np.r_[cut, idx.size]):
        first = idx[lo]
        if idx[hi - 1] - first != hi - lo - 1:
            raise ValueError(f"entry window bars of {d[lo]} are not contiguous")
        out[d[lo]] = (int(first), int(hi - lo))
    return out


def simulate(bars: Bars, entry: np.ndarray, long: np.ndarray, risk: np.ndarray,
             part_d: np.ndarray, part_w: np.ndarray, tp_d: np.ndarray) -> np.ndarray:
    """R of fixed-stop trades entered at the close of bar `entry` (vectors, one row per trade).

    part_d / part_w: (n, k) partial distances (points from the fill, sorted ascending,
    padded with +inf) and weights (padded with 0).
    """
    n = entry.size
    sign = np.where(long, 1.0, -1.0)
    slip = bars.tick
    fill = bars.close[entry] + sign * slip
    sl = fill - sign * risk
    tp = fill + sign * tp_d
    lv = fill[:, None] + sign[:, None] * part_d             # partial price levels (inf stays inf-ish)
    k = part_d.shape[1]

    BIG = np.iinfo(np.int64).max
    j_sl = np.full(n, BIG, np.int64)
    j_tp = np.full(n, BIG, np.int64)
    j_pt = np.full((n, k), BIG, np.int64)
    open_ = np.ones(n, bool)
    last = bars.n - 1

    offset, block = 1, 256
    while open_.any():
        rows = np.flatnonzero(open_)
        step = max(1, MAX_BLOCK_ELEMS // block)
        for s in range(0, rows.size, step):
            r = rows[s:s + step]
            pos = entry[r, None] + np.arange(offset, offset + block)[None, :]
            valid = pos <= last
            pos = np.minimum(pos, last)
            H = bars.high[pos]
            L = bars.low[pos]
            lg = long[r, None]
            adverse = np.where(lg, L <= sl[r, None], H >= sl[r, None]) & valid
            favour = np.where(lg, H >= tp[r, None], L <= tp[r, None]) & valid
            base = entry[r] + offset
            has = adverse.any(1)
            j_sl[r[has]] = base[has] + adverse[has].argmax(1)
            has = favour.any(1)
            j_tp[r[has]] = base[has] + favour[has].argmax(1)
            for q in range(k):
                lvq = lv[r, q][:, None]
                hit = np.where(lg, H >= lvq, L <= lvq) & valid
                has = hit.any(1) & (j_pt[r, q] == BIG)
                j_pt[r[has], q] = base[has] + hit[has].argmax(1)
            done = (j_sl[r] != BIG) | (j_tp[r] != BIG) | (entry[r] + offset + block - 1 >= last)
            open_[r[done]] = False
        offset += block
        block = min(block * 4, 65536)

    # Engine order inside a bar: stop first (returns), then partials, then the target.
    j_exit = np.minimum(j_sl, j_tp)
    stop_exit = j_sl <= j_tp
    eod = j_exit == BIG
    counted = (j_pt < j_sl[:, None]) & (j_pt <= j_exit[:, None]) & np.isfinite(part_d)
    w_eff = np.zeros_like(part_w)
    remaining = np.ones(n)
    for q in range(k):
        w = np.where(counted[:, q], np.minimum(part_w[:, q], remaining), 0.0)
        w_eff[:, q] = w
        remaining = np.round(np.maximum(0.0, remaining - w), 6)
    part_pts = np.where(counted, part_d, 0.0)
    realized = (w_eff * np.where(np.isfinite(part_pts), part_pts, 0.0)).sum(1)
    final_pts = np.where(stop_exit, -(risk + slip), tp_d)
    final_pts = np.where(eod, sign * (bars.close[last] - fill), final_pts)
    return (realized + remaining * final_pts) / risk


def geometry(trades: List[dict]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    k = max([len(t["partial_targets"]) for t in trades] + [1])
    risk = np.array([abs(t["entry_price"] - t["stop_loss"]) for t in trades])
    tp_d = np.array([abs(t["take_profit"] - t["entry_price"]) for t in trades])
    part_d = np.full((len(trades), k), np.inf)
    part_w = np.zeros((len(trades), k))
    for i, t in enumerate(trades):
        pts = sorted((abs(p["price"] - t["entry_price"]), p["weight"]) for p in t["partial_targets"])
        for q, (d, w) in enumerate(pts):
            part_d[i, q], part_w[i, q] = d, w
    return risk, part_d, part_w, tp_d


def load_bars() -> Dict[str, Bars]:
    from core.data_loader import load_databento_pair
    from engine.portfolio import Portfolio
    from run_config import drop_bad_ticks, load_config

    cfg = load_config(str(CONFIG_PATH))
    es, nq = load_databento_pair(data_dir=ROOT / "data", start_date=CHUNKS[0][0], end_date=DATA_END)
    return {
        "ES": Bars(drop_bad_ticks(cfg, "ES", es), Portfolio.get_tick_size("ES")),
        "NQ": Bars(drop_bad_ticks(cfg, "NQ", nq), Portfolio.get_tick_size("NQ")),
    }


def self_check(bars: Dict[str, Bars], trades: List[dict]) -> bool:
    ok = True
    for key in FIXED_STOP_VARIANTS:
        for sym in ("ES", "NQ"):
            rows = [t for t in trades if t["variant"] == key and t["symbol"] == sym]
            if not rows:
                continue
            b = bars[sym]
            entry = np.array([b.index_of(pd.Timestamp(t["entry_time"])) for t in rows])
            long = np.array([t["direction"] == "LONG" for t in rows])
            risk, part_d, part_w, tp_d = geometry(rows)
            fill = b.close[entry] + np.where(long, 1, -1) * b.tick
            fill_err = np.abs(fill - np.array([t["entry_price"] for t in rows])).max()
            r_sim = simulate(b, entry, long, risk, part_d, part_w, tp_d)
            r_real = np.array([t["r_multiple"] for t in rows])
            err = np.abs(r_sim - r_real)
            bad = int((err > 1e-6).sum())
            print(f"   self-check {key:<14} {sym}: {len(rows):>4} trades, max fill diff {fill_err:.2e}, "
                  f"max R diff {err.max():.2e}, mismatches {bad}")
            for i in np.flatnonzero(err > 1e-6)[:5]:
                t = rows[i]
                print(f"      {t['entry_time']} {t['direction']} real {r_real[i]:+.4f}R sim {r_sim[i]:+.4f}R ({t['exit_reason']})")
            ok &= bad == 0 and fill_err < 1e-6
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--dump-dist", metavar="DIR",
                    help="also save every random run's average R per row as DIR/<variant>_<symbol>.csv")
    args = ap.parse_args()
    dump_dir = Path(args.dump_dist) if args.dump_dist else None
    if dump_dir:
        dump_dir.mkdir(parents=True, exist_ok=True)

    from run_config import VARIANT_KEYS, build_strategy, load_config
    from strategies.news_calendar import load_bank_holidays, load_fomc_statement_dates

    cfg = load_config(str(CONFIG_PATH))
    trades = load_trades()
    bars = load_bars()
    print(f"Out-of-sample trades: {len(trades)} (entries Sep 29 - Oct 30 2026 excluded)")

    if args.self_check:
        ok = self_check(bars, trades)
        print("SELF-CHECK", "PASS" if ok else "FAIL")
        if not ok:
            raise SystemExit(1)
        return

    first_day = CHUNKS[0][0]
    last_day = (pd.Timestamp(DATA_END) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    fomc = set(load_fomc_statement_dates())
    holidays = set(load_bank_holidays())
    rng = np.random.default_rng(args.seed)
    report = []

    print(f"Matched random entries: {args.runs} runs per variant, seed {args.seed}")
    print("=" * 118)
    print(f"{'STRATEGY NAME':<34} | {'SYM':<5} | {'TRADES':>6} | {'AVG R':>6} | {'RANDOM AVG R':>12} | "
          f"{'RANDOM 95% RANGE':>17} | {'BEAT BY':>7} | {'p-value':>8}")
    print("-" * 118)
    order = list(FIRST_RUN_VARIANTS) + [k for k in VARIANT_KEYS if k not in FIRST_RUN_VARIANTS]
    for key in order:
        strat = build_strategy(cfg, key, "ES")
        exp = strat.experience_config
        skip_days = (fomc if exp.enable_fomc_day_filter else set()) | (holidays if exp.enable_bank_holiday_filter else set())
        sums: Dict[str, np.ndarray] = {}
        counts: Dict[str, int] = {}
        real: Dict[str, List[float]] = {}
        for sym in ("ES", "NQ"):
            rows = [t for t in trades if t["variant"] == key and t["symbol"] == sym]
            if not rows:
                continue
            b = bars[sym]
            win = window_bars_by_day(b, strat.entry_start_time, strat.entry_end_time)
            days = sorted(
                d for d in win
                if first_day <= d <= last_day and not (CALIBRATION[0] <= d <= CALIBRATION[1]) and d not in skip_days
            )
            n_tr, n_days = len(rows), len(days)
            first = np.array([win[d][0] for d in days])
            count = np.array([win[d][1] for d in days])
            risk, part_d, part_w, tp_d = geometry(rows)
            if n_tr <= n_days:
                pick = np.argsort(rng.random((args.runs, n_days)), axis=1)[:, :n_tr]
            else:
                pick = rng.integers(0, n_days, size=(args.runs, n_tr))
            entry = first[pick] + (rng.random(pick.shape) * count[pick]).astype(np.int64)
            long = rng.random(pick.shape) < 0.5
            R = simulate(
                b, entry.ravel(), long.ravel(),
                np.tile(risk, args.runs), np.tile(part_d, (args.runs, 1)), np.tile(part_w, (args.runs, 1)),
                np.tile(tp_d, args.runs),
            ).reshape(args.runs, n_tr)
            sums[sym], counts[sym] = R.sum(1), n_tr
            real[sym] = [t["r_multiple"] for t in rows]
        if counts:
            sums["ES+NQ"] = sum(sums[s] for s in counts)
            counts["ES+NQ"] = sum(counts[s] for s in list(counts))
            real["ES+NQ"] = sum((real[s] for s in ("ES", "NQ") if s in real), [])
        for sym in ("ES", "NQ", "ES+NQ"):
            if sym not in counts or (sym == "ES+NQ" and len([s for s in ("ES", "NQ") if s in real]) < 2):
                continue
            rand_avg = sums[sym] / counts[sym]
            obs = float(np.mean(real[sym]))
            p = (1 + int((rand_avg >= obs - 1e-12).sum())) / (args.runs + 1)
            lo, hi = np.percentile(rand_avg, [2.5, 97.5])
            row = {
                "variant": key, "name": cfg.variants[key].name, "symbol": sym, "trades": counts[sym],
                "avg_r": obs, "random_avg_r": float(rand_avg.mean()), "random_2_5": float(lo),
                "random_97_5": float(hi), "random_sd": float(rand_avg.std(ddof=1)),
                "p_value": p, "fixed_stop_match": key in FIXED_STOP_VARIANTS,
            }
            report.append(row)
            if dump_dir:
                (dump_dir / f"{key}_{sym.replace('+', '_')}.csv").write_text(
                    "run,avg_r\n" + "".join(f"{i},{v:.10f}\n" for i, v in enumerate(rand_avg)), encoding="utf-8")
            print(f"{row['name']:<34} | {sym:<5} | {counts[sym]:>6} | {obs:>+5.2f}R | {row['random_avg_r']:>+11.3f}R | "
                  f"{f'{lo:+.3f} .. {hi:+.3f}':>17} | {obs - row['random_avg_r']:>+6.2f}R | {p:>8.4f}")
        print("-" * 118)
    print("p-value: share of random runs with an average R at least as high as the variant's (one-sided).")
    print("Trailing-stop variants (Allow Grade B, Grade A/A+ Only) are compared with fixed-stop random trades.")
    out = OUT_DIR / "random_test.json"
    out.write_text(json.dumps({"runs": args.runs, "seed": args.seed, "rows": report}, indent=1), encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
