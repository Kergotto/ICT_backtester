# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Random-entry test of the 5-year run with shared days, and Holm over all eight tests.

    python tools/shared_day_test.py             # about 12 minutes, two processes
    python tools/shared_day_test.py --jobs 1    # one process, less memory
    python tools/shared_day_test.py show        # print the saved table again

tools/oos_random_test.py draws the ES day and the NQ day independently. Here the ES and NQ trades of one
real day move to the same random day, as in tools/walk_forward_tables.py. Definitions: docs/walk_forward_tables.md.
Reads saved trades and saved p-values, runs no backtest. Saves data/oos/shared_day_test.json / .txt.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_log import run_log  # noqa: E402
from tools import walk_forward as wf  # noqa: E402
from tools import walk_forward_tables as wt  # noqa: E402
from tools.oos_run import OUT_DIR, available_memory_mb, load_trades  # noqa: E402
from tools.oos_stats import holm  # noqa: E402

PARTS, RUNS_PER_PART, SEED = 4, 2_500, 42
# The position of a variant is part of its random seed: add new ones at the end only.
NAMES = {"pure": "Pure", "exp_fixed_sl": "Exp (Fixed SL)", "exp_single_tp": "Exp (Single TP1)",
         "exp_vol_scaled": "Exp (Vol-Scaled)", "allow_grade_b": "Allow Grade B", "grade_a_only": "Grade A/A+ Only"}
OUT = OUT_DIR / "shared_day_test.json"
Trade = Dict[str, Any]


def p_value(random_avg: np.ndarray, real_avg: float) -> float:
    """One-sided p: share of random runs at least as good, the real result counted as one run."""
    return (1 + int((random_avg >= real_avg - 1e-12).sum())) / (len(random_avg) + 1)


def check_trades(rows: Sequence[Trade], saved: Dict[str, Any]) -> None:
    """The trades must be those of the registered test, one per index and day."""
    if len(rows) != saved["trades"] or abs(wf.avg_r(rows) - saved["avg_r"]) > 1e-9:
        raise SystemExit(f"{saved['variant']}: the saved trades do not belong to the saved random test")
    if len({(t["symbol"], wt.day(t)) for t in rows}) != len(rows):
        raise SystemExit(f"{saved['variant']}: more than one trade per index and day")
    wt.check_r(rows)


def tradable_days(variant: str, bars: Dict[str, Any]) -> Tuple[Dict[str, Dict[str, Tuple[int, int]]], List[str]]:
    """Entry-window bars per index, and the days of the 5 years the variant could trade on both indices."""
    from run_config import build_strategy, load_config
    from strategies.news_calendar import load_bank_holidays, load_fomc_statement_dates
    from tools.oos_random_test import window_bars_by_day
    from tools.oos_run import CALIBRATION, CHUNKS, CONFIG_PATH, DATA_END

    strat = build_strategy(load_config(str(CONFIG_PATH)), variant, "ES")
    exp = strat.experience_config
    skip = (set(load_fomc_statement_dates()) if exp.enable_fomc_day_filter else set()) | \
           (set(load_bank_holidays()) if exp.enable_bank_holiday_filter else set())
    windows = {s: window_bars_by_day(b, strat.entry_start_time, strat.entry_end_time) for s, b in bars.items()}
    days = sorted(d for d in windows["ES"].keys() & windows["NQ"].keys()
                  if CHUNKS[0][0] <= d < DATA_END[:10] and d not in skip and not CALIBRATION[0] <= d <= CALIBRATION[1])
    return windows, days


def variant_job(job: Tuple[int, str, List[Trade], int]) -> Dict[str, Any]:
    """One variant against its random runs (run in its own process)."""
    from tools.oos_random_test import load_bars

    i, variant, rows, per_part = job
    bars = load_bars()
    windows, days = tradable_days(variant, bars)
    runs = np.concatenate([wt.shared_day_runs(rows, windows, bars, days, per_part, np.random.default_rng([SEED, 100 + i, k]))
                           for k in range(PARTS)])
    s = wt.day_stats(rows)
    cost = float(np.mean([wt.cost_r(t) for t in rows]))
    return {"variant": variant, "trades": len(rows), "days": s["days"], "avg_r_net": s["avg_r"], "lo": s["lo"], "hi": s["hi"],
            "random_net": float(runs.mean()) - cost, "p_shared": p_value(runs, wf.avg_r(rows)), "runs": len(runs)}


def family(five: Sequence[Dict[str, Any]], registered: Dict[str, float], walk: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The eight tests with both p-values, each kind corrected by Holm over all eight."""
    tests = [("5y " + x["variant"], registered[x["variant"]], x["p_shared"]) for x in five]
    for v in wf.TUNED:
        m = walk["variants"][v]["main"]["walk-forward"]
        tests.append(("wf " + v, m["p_registered"], m["p_shared_day"]))
    if len(tests) != wt.FAMILY:
        raise SystemExit(f"{len(tests)} tests, the design counts {wt.FAMILY}")
    a, b = holm([t[1] for t in tests]), holm([t[2] for t in tests])
    return [{"test": t[0], "p_registered": t[1], "holm_registered": x, "p_shared": t[2], "holm_shared": y}
            for t, x, y in zip(tests, a, b)]


def text(d: Dict[str, Any]) -> str:
    out = ["5-YEAR TEST WITH SHARED DAYS, ES+NQ, commission inside R", "",
           f"{'VERSION':<18} {'TRADES':>6} {'DAYS':>5} {'AVG R':>7} {'95% INTERVAL':>18} {'RANDOM':>7}"]
    for x in d["five_years"]:
        interval = f"[{x['lo']:+.3f}, {x['hi']:+.3f}]"
        out.append(f"{NAMES[x['variant']]:<18} {x['trades']:>6} {x['days']:>5} {x['avg_r_net']:>+7.3f} {interval:>18} "
                   f"{x['random_net']:>+7.3f}")
    out += ["", f"ALL {len(d['tests'])} TESTS{'':<20} {'p REGISTERED':>12} {'HOLM':>6} {'p SHARED DAY':>13} {'HOLM':>6}"]
    for t in d["tests"]:
        kind, variant = t["test"].split(" ")
        name = f"{'5 years' if kind == '5y' else 'walk-forward'}: {NAMES[variant]}"
        out.append(f"{name:<31} {t['p_registered']:>12.3f} {t['holm_registered']:>6.3f} {t['p_shared']:>13.3f} {t['holm_shared']:>6.3f}")
    out.append("")
    for key, label in (("holm_registered", "registered"), ("holm_shared", "shared-day")):
        n = sum(t[key] < wt.ALPHA for t in d["tests"])
        out.append(f"Corrected p below {wt.ALPHA}, {label}: {n} of {len(d['tests'])}"
                   + ("" if n else " (no statistically significant edge was found)"))
    out.append("The registered p-values stay the result. The shared-day test is a check outside the registered plan.")
    return "\n".join(out)


def run(jobs: int) -> None:
    tables = wf.OUT_DIR / "net_tables.json"
    if not tables.exists():
        raise SystemExit("Run tools/walk_forward_tables.py first: its two p-values belong to the eight tests")
    walk = json.loads(tables.read_text(encoding="utf-8"))
    wf.earlier_p_values()                   # refuses if the registered test does not hold its six ES+NQ rows
    saved = {r["variant"]: r for r in json.loads(wf.RANDOM_TEST_PATH.read_text(encoding="utf-8"))["rows"] if r["symbol"] == "ES+NQ"}
    trades, work = load_trades(), []
    for i, v in enumerate(NAMES):
        rows = [t for t in trades if t["variant"] == v]
        check_trades(rows, saved[v])
        work.append((i, v, rows, RUNS_PER_PART))
    free = available_memory_mb()
    jobs = max(1, min(jobs, len(work), int(free // wt.MEMORY_MB) if free == free else jobs))
    print(f"Random entries: {len(work)} versions, {jobs} at a time ...", flush=True)
    if jobs == 1:
        five = [variant_job(w) for w in work]
    else:
        with ProcessPoolExecutor(jobs) as pool:
            five = list(pool.map(variant_job, work))
    d = {"five_years": five, "tests": family(five, {v: r["p_value"] for v, r in saved.items()}, walk)}
    OUT.write_text(json.dumps(d, indent=1), encoding="utf-8")
    OUT.with_suffix(".txt").write_text(text(d) + "\n", encoding="utf-8")
    print(text(d))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", choices=("run", "show"), default="run")
    ap.add_argument("--jobs", type=int, default=2, help="processes for the random entries (default 2, capped by free memory)")
    args = ap.parse_args()
    if args.cmd == "run":
        run(args.jobs)
    elif OUT.exists():
        print(text(json.loads(OUT.read_text(encoding="utf-8"))))
    else:
        raise SystemExit("There is no saved table yet: run tools/shared_day_test.py first")


if __name__ == "__main__":
    with run_log("shared_day_test"):
        main()
