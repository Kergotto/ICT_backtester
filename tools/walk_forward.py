# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Walk-forward test of the frozen rules: numbers only, never logic (Stage 3, step 6).

Question: if the strategy's numbers had been re-chosen once a year, using ONLY the years
before, would the next (unseen) year have done better than the frozen numbers and than
matched random entries?

Design: docs/walk_forward_prereg.md (git tag `walk-forward-prereg`), written before the full run.
`run` and `report` refuse to work if the design or the code that produces the result differs from it.
- Variants: Pure (Layer 1) and Exp (Fixed SL) (Layers 1+2), each tuned on its own.
- Numbers (already in config/default.toml, so no rule code changes), 3 values each, the
  middle value is the frozen one:
    min_rr      1.40 / 1.65 / 1.90   minimum planned R:R of the final target
    max_rr      3.00 / 3.85 / 4.50   maximum planned R:R of the final target
    min_tp1_rr  0.60 / 0.80 / 1.00   minimum R of the first partial (Layer 2 only)
  Pure never reads min_tp1_rr (it is passed only to the experience layer), so Pure has
  9 sets and Exp (Fixed SL) 27. (In Exp (Fixed SL), with partials on, the experience layer
  floors the final-target minimum at 1.65R, so min_rr 1.40 is expected to act like 1.65; the
  report lists sets that gave identical trades. Ties go to the set closest to the frozen one.)
- Anchored windows: choose on 2022-03-14 .. end of the year before, test on the next year:
  2024, 2025, 2026 (to 2026-11-07). The calibration month Sep 29 - Oct 30 2026 is always out.
- Choice on a training window: highest average R among sets with >= MIN_TRAIN_TRADES trades;
  ties (same average R) -> the set closest to the frozen one; no qualifying set -> frozen.
- The three test years are joined and compared with the frozen numbers on the same years and
  with matched random entries (tools/oos_random_test.py method, p-value, Holm over 8 tests).
- Walk-forward minus frozen is also compared pair by pair (same index, same day) with a bootstrap
  95% interval. Only test years are printed; training results are used to choose, nothing else.
- The numbers chosen on all of 2022 - 2026 are the ones for the sealed final holdout (data after
  2026-11-07), to be run once.

    python tools/walk_forward.py run                 # every set, every yearly chunk (resumable)
    python tools/walk_forward.py run --jobs 2        # 2 chunks at a time (identical results)
    python tools/walk_forward.py run --frozen-only   # only the frozen sets (smoke test: must equal the 5-year run)
    python tools/walk_forward.py report              # choices, test years, p-values (from saved results)

Runs the same yearly chunks as tools/oos_run.py, one process per chunk. Results: data/oos/walk_forward/
(untracked). The rule code (incl. config/default.toml) must match the freeze tag.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics as st
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.oos_stats import ALPHA, bootstrap_ci, holm, mde, mean_ci  # noqa: E402
from tools.oos_run import (  # noqa: E402
    CALIBRATION,
    CHUNKS,
    CONFIG_PATH,
    DATA_END,
    FREEZE_TAG,
    RUN_ON_DAYS,
    _trade_sig,
    chunk_path as oos_chunk_path,
    peak_memory_mb,
    rules_match_freeze,
    run_chunk_processes,
    safe_jobs,
    trade_to_dict,
)

OUT_DIR = ROOT / "data" / "oos" / "walk_forward"
RANDOM_TEST_PATH = ROOT / "data" / "oos" / "random_test.json"
PREREG_TAG = "walk-forward-prereg"
PREREG_FILES = ("docs/walk_forward_prereg.md", "tools/walk_forward.py", "tools/oos_run.py",
                "tools/oos_random_test.py", "tools/oos_stats.py")
BOOT = 10_000
EARLIER_TESTS = 6   # ES+NQ tests of the 5-year run, already in the multiple-comparison family

GRID: Dict[str, Tuple[float, ...]] = {
    "min_rr": (1.40, 1.65, 1.90),
    "max_rr": (3.00, 3.85, 4.50),
    "min_tp1_rr": (0.60, 0.80, 1.00),
}
FROZEN: Dict[str, float] = {"min_rr": 1.65, "max_rr": 3.85, "min_tp1_rr": 0.80}
# Which numbers each variant tunes (the others stay at their frozen value).
TUNED: Dict[str, Tuple[str, ...]] = {
    "pure": ("min_rr", "max_rr"),
    "exp_fixed_sl": ("min_rr", "max_rr", "min_tp1_rr"),
}
FIRST_YEAR = "2022"
TEST_YEARS = ("2024", "2025", "2026")
MIN_TRAIN_TRADES = 60


# ----------------------------------------------------------------------------- parameter sets

def param_sets(variant: str) -> List[Dict[str, float]]:
    """Every set a variant tries, frozen values for the numbers it does not tune."""
    tuned = TUNED[variant]
    out = []
    for combo in itertools.product(*(GRID[p] for p in tuned)):
        ps = dict(FROZEN)
        ps.update(zip(tuned, combo))
        out.append(ps)
    return out


def set_label(variant: str, ps: Dict[str, float]) -> str:
    return variant + "|" + "|".join(f"{p}={ps[p]:.2f}" for p in GRID)


def parse_label(label: str) -> Tuple[str, Dict[str, float]]:
    variant, *parts = label.split("|")
    return variant, {k: float(v) for k, v in (p.split("=") for p in parts)}


def frozen_label(variant: str) -> str:
    return set_label(variant, FROZEN)


def distance_from_frozen(variant: str, ps: Dict[str, float]) -> int:
    """Grid steps away from the frozen set (tie-break: the closest set wins)."""
    return sum(abs(GRID[p].index(ps[p]) - GRID[p].index(FROZEN[p])) for p in TUNED[variant])


def check_frozen_matches_config(cfg: Any) -> None:
    """The grid's middle values must be the frozen config values, and no variant may override them."""
    for p, v in FROZEN.items():
        if abs(float(cfg.strategy[p]) - v) > 1e-12:
            raise SystemExit(f"config [strategy] {p} = {cfg.strategy[p]}, the walk-forward grid assumes {v}")
        if GRID[p][1] != v:
            raise SystemExit(f"GRID[{p}] middle value {GRID[p][1]} is not the frozen {v}")
    for variant in TUNED:
        over = set(cfg.variants[variant].strategy_overrides) & set(GRID)
        if over:
            raise SystemExit(f"variant {variant} overrides {sorted(over)}; the grid assumes the [strategy] values")


def wf_config(cfg: Any, variant: str, ps: Dict[str, float]) -> Tuple[Any, str]:
    """A copy of the config with one extra variant: `variant` with the numbers of `ps`."""
    base = cfg.variants[variant]
    key = "wf_" + set_label(variant, ps).replace("|", "_").replace("=", "").replace(".", "")
    v = replace(
        base,
        key=key,
        name=f"{base.name} [{', '.join(f'{p} {ps[p]:.2f}' for p in TUNED[variant])}]",
        strategy_overrides={**base.strategy_overrides, **{p: ps[p] for p in TUNED[variant]}},
    )
    return replace(cfg, variants={**cfg.variants, key: v}), key


def all_labels(frozen_only: bool = False) -> List[str]:
    out = []
    for variant in TUNED:
        sets = [FROZEN] if frozen_only else param_sets(variant)
        out += [set_label(variant, ps) for ps in sets]
    return out


# ----------------------------------------------------------------------------- pre-registration

def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def check_prereg() -> List[str]:
    """Problems that forbid the full run and the report (empty = fine)."""
    if _git("rev-parse", "-q", "--verify", f"refs/tags/{PREREG_TAG}").returncode != 0:
        return [f"tag {PREREG_TAG} does not exist"]
    if _git("diff", "--quiet", PREREG_TAG, "--", *PREREG_FILES).returncode != 0:
        return [f"the design or its code differs from tag {PREREG_TAG}: {', '.join(PREREG_FILES)}"]
    return []


def check_chunks() -> List[str]:
    """Saved chunks that were not made with the frozen rules."""
    bad = []
    for start, _ in CHUNKS:
        p = chunk_path(start)
        if p.exists():
            head = json.loads(p.read_text(encoding="utf-8"))
            if not head.get("rules_match_freeze") or head.get("freeze_tag") != FREEZE_TAG:
                bad.append(f"{p.name} was not made with the frozen rules ({FREEZE_TAG})")
    return bad


def _refuse(problems: List[str]) -> None:
    if problems:
        raise SystemExit("refusing to run:\n  " + "\n  ".join(problems))


# ----------------------------------------------------------------------------- running

def chunk_path(start: str) -> Path:
    return OUT_DIR / f"chunk_{start}.json"


def run_chunk(start: str, keep_until: str, allow_dirty: bool = False, frozen_only: bool = False) -> None:
    import pandas as pd

    import main as m
    from core.data_loader import load_databento_pair
    from run_config import build_engine, build_strategy, drop_bad_ticks, load_config

    if not rules_match_freeze() and not allow_dirty:
        raise SystemExit(f"Rule code differs from {FREEZE_TAG}; refusing to run.")
    out = chunk_path(start)
    done: Dict[str, Any] = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {"results": {}}
    t0 = time.perf_counter()
    cfg = load_config(str(CONFIG_PATH))
    check_frozen_matches_config(cfg)
    end = min(pd.Timestamp(keep_until) + pd.Timedelta(days=RUN_ON_DAYS), pd.Timestamp(DATA_END))
    end_str = end.strftime("%Y-%m-%d %H:%M:%S")
    print(f"Chunk {start} -> {keep_until} (runs to {end_str})", flush=True)
    df_es, df_nq = load_databento_pair(data_dir=ROOT / "data", start_date=start, end_date=end_str)
    df_es = drop_bad_ticks(cfg, "ES", df_es)
    df_nq = drop_bad_ticks(cfg, "NQ", df_nq)
    engines = {sym: build_engine(cfg, sym) for sym in ("ES", "NQ")}
    lo = pd.Timestamp(start).tz_localize("America/New_York")
    hi = pd.Timestamp(keep_until).tz_localize("America/New_York")

    for label in all_labels(frozen_only):
        if label in done["results"]:
            continue
        tv = time.perf_counter()
        variant, ps = parse_label(label)
        cfg2, key = wf_config(cfg, variant, ps)
        if variant == "pure":
            r_es = engines["ES"].run(df_es, strategy=build_strategy(cfg2, key, "ES"), df_secondary=df_nq, precompute_domain=True)
            r_nq = engines["NQ"].run(df_nq, strategy=build_strategy(cfg2, key, "NQ"), df_secondary=df_es, precompute_domain=True)
        else:
            r_es, _, r_nq, _ = m.run_cross_index_pair(cfg2, engines, df_es, df_nq, key)
        trades = [trade_to_dict(t, variant, cfg2.variants[key].name)
                  for r in (r_es, r_nq) for t in r.trades if lo <= t.entry_time < hi]
        done["results"][label] = trades
        done.update(start=start, keep_until=keep_until, run_end=end_str, freeze_tag=FREEZE_TAG,
                    rules_match_freeze=rules_match_freeze(), peak_memory_mb=round(peak_memory_mb(), 1))
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(done), encoding="utf-8")
        tmp.replace(out)
        print(f"   {label}: {len(trades)} trades ({time.perf_counter() - tv:.0f} s)", flush=True)
    print(f"Chunk {start} done ({time.perf_counter() - t0:.0f} s, peak {peak_memory_mb():.0f} MB)", flush=True)


def run_all(allow_dirty: bool = False, n_jobs: int = 1, frozen_only: bool = False) -> None:
    if not rules_match_freeze() and not allow_dirty:
        raise SystemExit(f"Rule code differs from {FREEZE_TAG}; refusing to run.")
    if not frozen_only and not allow_dirty:
        _refuse(check_prereg())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    labels = set(all_labels(frozen_only))
    jobs = []
    for start, keep_until in CHUNKS:
        p = chunk_path(start)
        if p.exists() and labels <= set(json.loads(p.read_text(encoding="utf-8"))["results"]):
            print(f"Chunk {start}: already done, skipped", flush=True)
            continue
        log = OUT_DIR / f"chunk_{start}.log"
        cmd = [sys.executable, str(Path(__file__).resolve()), "chunk", "--start", start, "--keep-until", keep_until]
        if allow_dirty:
            cmd.append("--allow-dirty")
        if frozen_only:
            cmd.append("--frozen-only")
        jobs.append((f"{start} -> {keep_until}", cmd, log))
    if jobs:
        run_chunk_processes(jobs, safe_jobs(min(n_jobs, len(jobs))))
    print("Done. Print the result with: python tools/walk_forward.py report")


# ----------------------------------------------------------------------------- choosing

def in_calibration(t: Dict[str, Any]) -> bool:
    return CALIBRATION[0] <= t["entry_time"][:10] <= CALIBRATION[1]


def year_of(t: Dict[str, Any]) -> str:
    return t["entry_time"][:4]


def load_results() -> Dict[str, List[Dict[str, Any]]]:
    """label -> out-of-sample trades (calibration month out) over every chunk done."""
    res: Dict[str, List[Dict[str, Any]]] = {}
    for start, _ in CHUNKS:
        p = chunk_path(start)
        if not p.exists():
            continue
        for label, trades in json.loads(p.read_text(encoding="utf-8"))["results"].items():
            res.setdefault(label, []).extend(t for t in trades if not in_calibration(t))
    return res


def chunks_done(label: str) -> int:
    n = 0
    for start, _ in CHUNKS:
        p = chunk_path(start)
        if p.exists() and label in json.loads(p.read_text(encoding="utf-8"))["results"]:
            n += 1
    return n


def train_years(test_year: str) -> List[str]:
    """Anchored window: every year from the first one up to (not including) the test year."""
    return [str(y) for y in range(int(FIRST_YEAR), int(test_year))]


def avg_r(trades: Sequence[Dict[str, Any]]) -> float:
    return sum(t["r_multiple"] for t in trades) / len(trades) if trades else float("nan")


def choose(results: Dict[str, List[Dict[str, Any]]], variant: str, years: Sequence[str],
           min_trades: int = MIN_TRAIN_TRADES) -> Tuple[str, List[Tuple[str, int, float]]]:
    """The set with the highest average R on `years` among sets with >= min_trades trades.

    Ties (same average R to 1e-9) go to the set closest to the frozen one, then to grid order.
    Returns (chosen label, every candidate as (label, trades, avg R) sorted best first).
    No set qualifies -> the frozen set.
    """
    yrs = set(years)
    cands = []
    for i, ps in enumerate(param_sets(variant)):
        label = set_label(variant, ps)
        rows = [t for t in results.get(label, []) if year_of(t) in yrs]
        cands.append((label, len(rows), avg_r(rows), distance_from_frozen(variant, ps), i))
    def rank(c: tuple) -> tuple:
        score = -round(c[2], 9) if c[1] else math.inf
        return (c[1] < min_trades, score, c[3], c[4])

    ranked = sorted(cands, key=rank)
    chosen = ranked[0][0] if ranked and ranked[0][1] >= min_trades else frozen_label(variant)
    return chosen, [(c[0], c[1], c[2]) for c in ranked]


def t_stat(rs: Sequence[float]) -> float:
    if len(rs) < 2 or st.stdev(rs) == 0:
        return float("nan")
    return st.mean(rs) / (st.stdev(rs) / math.sqrt(len(rs)))


# ----------------------------------------------------------------------------- walk-forward vs frozen, paired

def pair_table(wf_rows: Sequence[Dict[str, Any]], frozen_rows: Sequence[Dict[str, Any]],
               by_day: bool = False) -> Any:
    """One row per index and NY entry day (or per day): [R wf, trades wf, R frozen, trades frozen]."""
    import numpy as np

    pairs: Dict[tuple, List[float]] = {}
    for col, rows in ((0, wf_rows), (2, frozen_rows)):
        for t in rows:
            day = t["entry_time"][:10]
            cell = pairs.setdefault((day,) if by_day else (day, t["symbol"]), [0.0, 0.0, 0.0, 0.0])
            cell[col] += t["r_multiple"]
            cell[col + 1] += 1
    return np.array([pairs[k] for k in sorted(pairs)], float).reshape(-1, 4)


def paired_difference(wf_rows: Sequence[Dict[str, Any]], frozen_rows: Sequence[Dict[str, Any]],
                      boot: int = BOOT, seed: int = 42, by_day: bool = False) -> Dict[str, float]:
    """Average R of walk-forward minus frozen, with a percentile bootstrap 95% interval over the pairs.

    A day only one side traded is a pair with an empty other side, so skipped setups count.
    """
    import numpy as np

    a = pair_table(wf_rows, frozen_rows, by_day)
    if not len(wf_rows) or not len(frozen_rows):
        return {"pairs": len(a), "diff": float("nan"), "lo": float("nan"), "hi": float("nan")}

    def diff(s: Any) -> Any:
        with np.errstate(invalid="ignore", divide="ignore"):
            return s[..., 0] / s[..., 1] - s[..., 2] / s[..., 3]

    rng = np.random.default_rng(seed)
    out = np.empty(boot)
    step = max(1, 2_000_000 // len(a))
    for i in range(0, boot, step):
        k = min(step, boot - i)
        out[i:i + k] = diff(a[rng.integers(0, len(a), size=(k, len(a)))].sum(1))
    lo, hi = np.nanpercentile(out, [2.5, 97.5])
    return {"pairs": len(a), "diff": float(diff(a.sum(0))), "lo": float(lo), "hi": float(hi)}


def pair_counts(wf_rows: Sequence[Dict[str, Any]], frozen_rows: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    """How many index-days are identical, changed, or traded by one version only."""
    def by_key(rows: Sequence[Dict[str, Any]]) -> Dict[tuple, List[tuple]]:
        out: Dict[tuple, List[tuple]] = {}
        for t in rows:
            out.setdefault((t["symbol"], t["entry_time"][:10]), []).append(_trade_sig(t))
        return out

    a, b = by_key(wf_rows), by_key(frozen_rows)
    both = a.keys() & b.keys()
    same = sum(sorted(a[k]) == sorted(b[k]) for k in both)
    return {"identical": same, "changed": len(both) - same,
            "only_walk_forward": len(a.keys() - b.keys()), "only_frozen": len(b.keys() - a.keys())}


def verdicts(avg: float, p_holm: float, diff: Dict[str, float]) -> Tuple[str, str]:
    """The two readings fixed in docs/walk_forward_prereg.md."""
    edge = ("better than matched random entries" if avg > 0 and p_holm < ALPHA
            else "no statistically significant edge was found")
    if diff["lo"] > 0:
        tuning = "re-choosing the numbers helped"
    elif diff["hi"] < 0:
        tuning = "re-choosing the numbers hurt"
    else:
        tuning = "no statistically significant difference was found"
    return edge, tuning


def earlier_p_values() -> List[float]:
    """The ES+NQ p-values of the 5-year run, the first part of the Holm family."""
    rows = json.loads(RANDOM_TEST_PATH.read_text(encoding="utf-8"))["rows"]
    ps = [r["p_value"] for r in rows if r["symbol"] == "ES+NQ"]
    if len(ps) != EARLIER_TESTS:
        raise SystemExit(f"{RANDOM_TEST_PATH} has {len(ps)} ES+NQ tests, the design counts {EARLIER_TESTS}")
    return ps


# ----------------------------------------------------------------------------- matched random entries

def random_p_value(rows: List[Dict[str, Any]], variant: str, years: Sequence[str], bars: Dict[str, Any],
                   runs: int, rng: Any) -> Tuple[float, float]:
    """(random average R, one-sided p) for `rows`, drawn the way tools/oos_random_test.py draws,
    from the out-of-sample days of `years` only."""
    import numpy as np

    from run_config import build_strategy, load_config
    from strategies.news_calendar import load_bank_holidays, load_fomc_statement_dates
    from tools.oos_random_test import geometry, simulate, window_bars_by_day

    cfg = load_config(str(CONFIG_PATH))
    strat = build_strategy(cfg, variant, "ES")
    exp = strat.experience_config
    skip = (set(load_fomc_statement_dates()) if exp.enable_fomc_day_filter else set()) | \
           (set(load_bank_holidays()) if exp.enable_bank_holiday_filter else set())
    last_day = DATA_END[:10]
    yrs = set(years)
    total = np.zeros(runs)
    n_all = 0
    for sym in ("ES", "NQ"):
        sym_rows = [t for t in rows if t["symbol"] == sym]
        if not sym_rows:
            continue
        b = bars[sym]
        win = window_bars_by_day(b, strat.entry_start_time, strat.entry_end_time)
        days = sorted(d for d in win if d[:4] in yrs and d < last_day and not (CALIBRATION[0] <= d <= CALIBRATION[1])
                      and d not in skip)
        n_tr, n_days = len(sym_rows), len(days)
        first = np.array([win[d][0] for d in days])
        count = np.array([win[d][1] for d in days])
        risk, part_d, part_w, tp_d = geometry(sym_rows)
        if n_tr <= n_days:
            pick = np.argsort(rng.random((runs, n_days)), axis=1)[:, :n_tr]
        else:
            pick = rng.integers(0, n_days, size=(runs, n_tr))
        entry = first[pick] + (rng.random(pick.shape) * count[pick]).astype(np.int64)
        long = rng.random(pick.shape) < 0.5
        R = simulate(b, entry.ravel(), long.ravel(), np.tile(risk, runs), np.tile(part_d, (runs, 1)),
                     np.tile(part_w, (runs, 1)), np.tile(tp_d, runs)).reshape(runs, n_tr)
        total += R.sum(1)
        n_all += n_tr
    rand = total / n_all
    obs = avg_r(rows)
    return float(rand.mean()), (1 + int((rand >= obs - 1e-12).sum())) / (runs + 1)


# ----------------------------------------------------------------------------- report

def _short(label: str) -> str:
    variant, ps = parse_label(label)
    return ", ".join(f"{p} {ps[p]:.2f}" for p in TUNED[variant])


def report(runs: int = 10_000, seed: int = 42, allow_dirty: bool = False) -> None:
    import numpy as np

    if not allow_dirty:
        _refuse(check_prereg() + check_chunks())
    res = load_results()
    if not res:
        print("No results yet.")
        return
    bars = None
    rng = np.random.default_rng(seed)
    out: Dict[str, Any] = {"runs": runs, "seed": seed, "min_train_trades": MIN_TRAIN_TRADES,
                           "prereg_tag": PREREG_TAG, "git_head": _git("rev-parse", "HEAD").stdout.strip(),
                           "prereg_problems": check_prereg() + check_chunks(), "variants": {}}
    for variant in TUNED:
        flabel = frozen_label(variant)
        if flabel not in res:
            continue
        print("=" * 110)
        print(f"WALK-FORWARD: {variant}  (tunes {', '.join(TUNED[variant])}; frozen {_short(flabel)})")
        print("=" * 110)

        # Sanity check: the frozen set must reproduce the frozen 5-year run of the same variant.
        oos = []
        for s, _ in CHUNKS:
            p = oos_chunk_path(s)
            if p.exists() and chunk_path(s).exists():
                oos += [t for t in json.loads(p.read_text(encoding="utf-8"))["trades"]
                        if t["variant"] == variant and not in_calibration(t)]
        same = sorted(map(_trade_sig, oos)) == sorted(map(_trade_sig, res[flabel]))
        print(f"Frozen set reproduces the 5-year run trade for trade: {same} ({len(res[flabel])} trades)")

        labels = [set_label(variant, ps) for ps in param_sets(variant)]
        complete = [lb for lb in labels if chunks_done(lb) == len(CHUNKS)]
        if len(complete) < len(labels):
            print(f"Only {len(complete)}/{len(labels)} sets have all {len(CHUNKS)} chunks; run `run` first.")
            out["variants"][variant] = {"frozen_reproduces_5y": same, "complete": False}
            continue

        # Sets that gave exactly the same trades in every year (expected for inert numbers).
        groups: Dict[tuple, List[str]] = {}
        for lb in labels:
            groups.setdefault(tuple(sorted(map(_trade_sig, res[lb]))), []).append(lb)
        same_groups = [g for g in groups.values() if len(g) > 1]
        print(f"{len(groups)} different results among {len(labels)} sets" +
              ("; identical: " + "; ".join(" = ".join(_short(x) for x in g) for g in same_groups) if same_groups else ""))
        print()

        windows = []
        test_rows: List[Dict[str, Any]] = []
        frozen_rows: List[Dict[str, Any]] = []
        for ty in TEST_YEARS:
            tr = train_years(ty)
            chosen, table = choose(res, variant, tr)
            test = [t for t in res[chosen] if year_of(t) == ty]
            ftest = [t for t in res[flabel] if year_of(t) == ty]
            test_rows += test
            frozen_rows += ftest
            ctrain = next(c for c in table if c[0] == chosen)
            print(f"Chosen on {tr[0]}-{tr[-1]}: {_short(chosen)}" + ("  (= frozen)" if chosen == flabel else ""))
            print(f"   test {ty}: chosen {len(test)} trades {avg_r(test):+.3f}R ({sum(t['r_multiple'] for t in test):+.1f}R) | "
                  f"frozen {len(ftest)} trades {avg_r(ftest):+.3f}R ({sum(t['r_multiple'] for t in ftest):+.1f}R)")
            windows.append({"test_year": ty, "train_years": tr, "chosen": chosen, "train_trades": ctrain[1],
                            "train_avg_r": ctrain[2], "test_trades": len(test), "test_avg_r": avg_r(test),
                            "test_total_r": sum(t["r_multiple"] for t in test), "frozen_test_trades": len(ftest),
                            "frozen_test_avg_r": avg_r(ftest),
                            "training_table": [{"set": c[0], "trades": c[1], "avg_r": c[2]} for c in table]})
        changes = sum(1 for a, b in zip(windows, windows[1:]) if a["chosen"] != b["chosen"])
        print()
        if bars is None:
            from tools.oos_random_test import load_bars
            bars = load_bars()
        rand_avg, p = random_p_value(test_rows, variant, TEST_YEARS, bars, runs, rng)
        f_rand, f_p = random_p_value(frozen_rows, variant, TEST_YEARS, bars, runs, rng)
        joined = {}
        for name, rows, ravg, pv in (("walk-forward", test_rows, rand_avg, p), ("frozen", frozen_rows, f_rand, f_p)):
            rs = [t["r_multiple"] for t in rows]
            ci = mean_ci(rs)
            blo, bhi = bootstrap_ci(rs, BOOT, seed)
            joined[name] = {"trades": len(rs), "avg_r": ci["mean"], "total_r": sum(rs), "t": t_stat(rs),
                            "lo": ci["lo"], "hi": ci["hi"], "boot_lo": blo, "boot_hi": bhi,
                            "random_avg_r": ravg, "p_value": pv, "mde": mde(ci["se"]),
                            "mde_adjusted": mde(ci["se"], ALPHA / (EARLIER_TESTS + len(TUNED)))}
        print(f"JOINED TEST YEARS {TEST_YEARS[0]}-{TEST_YEARS[-1]} (calibration month out), ES and NQ together:")
        for name, j in joined.items():
            print(f"   {name + ':':<13} {j['trades']} trades, {j['avg_r']:+.3f}R per trade, 95% CI [{j['lo']:+.3f}, {j['hi']:+.3f}] "
                  f"(bootstrap [{j['boot_lo']:+.3f}, {j['boot_hi']:+.3f}]), {j['total_r']:+.1f}R total")
            print(f"   {'':<13} random {j['random_avg_r']:+.3f}R, p = {j['p_value']:.4f}; smallest detectable effect "
                  f"{j['mde']:.3f}R (corrected {j['mde_adjusted']:.3f}R)")
        diff = paired_difference(test_rows, frozen_rows, seed=seed)
        diff_day = paired_difference(test_rows, frozen_rows, seed=seed, by_day=True)
        counts = pair_counts(test_rows, frozen_rows)
        print(f"   PAIRED DIFFERENCE walk-forward - frozen: {diff['diff']:+.3f}R per trade, 95% CI "
              f"[{diff['lo']:+.3f}, {diff['hi']:+.3f}] ({diff['pairs']} pairs)")
        print(f"      pairs: {counts['identical']} identical, {counts['changed']} changed, "
              f"{counts['only_walk_forward']} only walk-forward, {counts['only_frozen']} only frozen; "
              f"whole days as the unit: [{diff_day['lo']:+.3f}, {diff_day['hi']:+.3f}]")
        print(f"   chosen set changed {changes} time(s) in {len(windows) - 1} step(s)")
        hold, htable = choose(res, variant, [str(y) for y in range(int(FIRST_YEAR), int(TEST_YEARS[-1]) + 1)])
        hrow = next(c for c in htable if c[0] == hold)
        print(f"   numbers for the sealed holdout (chosen on {FIRST_YEAR}-{TEST_YEARS[-1]}): {_short(hold)}")
        print()
        out["variants"][variant] = {
            "frozen_reproduces_5y": same, "complete": True, "windows": windows, "changes": changes,
            "identical_sets": same_groups,
            "joined": joined["walk-forward"], "frozen_joined": joined["frozen"],
            "paired_difference": diff, "paired_difference_by_day": diff_day, "pair_counts": counts,
            "holdout_numbers": hold, "holdout_training": {"trades": hrow[1], "avg_r": hrow[2]},
        }
    finished = [v for v, x in out["variants"].items() if x["complete"]]
    if len(finished) == len(TUNED):
        adj = holm(earlier_p_values() + [out["variants"][v]["joined"]["p_value"] for v in finished])[EARLIER_TESTS:]
        print(f"READING (rules fixed in docs/walk_forward_prereg.md; Holm over {EARLIER_TESTS + len(TUNED)} tests)")
        for v, ph in zip(finished, adj):
            x = out["variants"][v]
            x["joined"]["p_holm"] = ph
            x["verdict_edge"], x["verdict_tuning"] = verdicts(x["joined"]["avg_r"], ph, x["paired_difference"])
            print(f"   {v}: vs random p = {x['joined']['p_value']:.4f}, Holm {ph:.4f} -> {x['verdict_edge']}")
            print(f"   {'':<{len(v)}}  vs frozen -> {x['verdict_tuning']}")
        print()
    print("p-value: share of matched random runs (same index, trade count, stops and targets, random day / bar /")
    print("direction inside the test years) with an average R at least as high (one-sided).")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "report.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(f"Saved {OUT_DIR / 'report.json'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("chunk")
    c.add_argument("--start", required=True)
    c.add_argument("--keep-until", required=True)
    c.add_argument("--allow-dirty", action="store_true")
    c.add_argument("--frozen-only", action="store_true")
    a = sub.add_parser("run")
    a.add_argument("--allow-dirty", action="store_true")
    a.add_argument("--frozen-only", action="store_true", help="only the frozen sets (smoke test)")
    a.add_argument("--jobs", type=int, default=1,
                   help="chunks run at the same time (default 1; ~2.3 GB RAM each, capped by free RAM)")
    r = sub.add_parser("report")
    r.add_argument("--runs", type=int, default=10_000)
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--allow-dirty", action="store_true", help="skip the pre-registration check (tests only)")
    args = ap.parse_args()
    if args.cmd == "chunk":
        run_chunk(args.start, args.keep_until, args.allow_dirty, args.frozen_only)
    elif args.cmd == "run":
        run_all(args.allow_dirty, args.jobs, args.frozen_only)
    else:
        report(args.runs, args.seed, args.allow_dirty)


if __name__ == "__main__":
    main()
