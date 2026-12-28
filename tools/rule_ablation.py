# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Rule-by-rule test of the experience layer over the 5-year out-of-sample period.

Base: "ICT_Strategy+Exp (Fixed SL)" (Layers 1+2, min grade A, fixed stop, partials), exactly as
frozen (the first run used v1.1-frozen; v1.2-frozen and the v1.3-frozen speed-up leave this variant byte-identical). Each ablation switches ONE Layer 2 rule off (in memory, through the same
config builders as main.py) and re-runs the 5 years with the same chunks as tools/oos_run.py.

A rule's value in a year = base total R - total R without the rule. Positive means the rule
earned R that year (it removed losers or added winners); negative means it cost R. A rule backed
by real experience should help in most years, not only in the one it was designed on.

    python tools/rule_ablation.py run        # resumable, one process per yearly chunk
    python tools/rule_ablation.py run --jobs 3   # same, 3 chunks at a time (identical results)
    python tools/rule_ablation.py report     # table from the saved results

Results: data/oos/ablation/ (untracked). The rule code must match the freeze tag.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_log import run_log  # noqa: E402
from tools.oos_run import (  # noqa: E402
    CALIBRATION,
    CHUNKS,
    CONFIG_PATH,
    DATA_END,
    FREEZE_TAG,
    RUN_ON_DAYS,
    peak_memory_mb,
    rules_match_freeze,
    run_chunk_processes,
    safe_jobs,
    trade_to_dict,
)

BASE_KEY = "exp_fixed_sl"
OUT_DIR = ROOT / "data" / "oos" / "ablation"

# (label, what the rule does, experience overrides, strategy overrides)
ABLATIONS: List[Tuple[str, str, Dict[str, Any], Dict[str, Any]]] = [
    ("base", "Exp (Fixed SL) as frozen, every rule on", {}, {}),
    ("grading", "Setups are graded B / A / A+ and only Grade A or better is traded", {"enable_grading": False}, {}),
    ("min_grade_A", "Require Grade A (off = Grade B setups are also taken, fixed SL)", {}, {"min_grade": "B"}),
    ("ath_regime", "ATH / dual-index HTF-bullish regime rules (incl. ES 15 / NQ 120 pt from ATH)", {"enable_ath_regime": False}, {}),
    ("exhaustion", "Big-leg / liquidity exhaustion filter (ES 18 / NQ 150 pt leg)", {"enable_exhaustion_filter": False}, {}),
    ("anti_chasing", "Anti-chasing filter", {"enable_anti_chasing": False}, {}),
    ("symbol_sl", "Per-index stop placement heuristics", {"enable_symbol_sl_heuristics": False}, {}),
    ("one_trade_es_nq", "Max one trade a day across ES and NQ", {"enable_cross_index_exclusivity": False}, {}),
    ("discr_targets", "Discretionary partial targets (TP1 / TP2 choice)", {"enable_discretionary_targets": False}, {}),
    ("lot_rounding", "Whole-contract lot rounding (sizing only)", {"enable_partial_lot_quantization": False}, {}),
    ("dual_5m", "Model 1 needs ES and NQ 5m both aligned", {"enable_dual_index_5m_alignment": False}, {}),
    ("fvg_spent", "An FVG is spent after a continuation break", {"enable_fvg_continuation_invalidation": False}, {}),
    ("no_retrace_smt", "No-retrace entries need a strong intraday SMT, else Grade B", {"enable_no_retrace_smt_quality": False}, {}),
    ("two_sided", "Stand aside after 2+ post-open SMT bias flips", {"enable_two_sided_session_filter": False}, {}),
    ("tp1_distance", "Reject a plan whose TP1 is 2R or more away", {"enable_tp1_distance_filter": False}, {}),
    ("significant_smt", "SMT reversal needs an SMT that swept real liquidity", {"enable_significant_smt_filter": False}, {}),
    ("fomc", "No new entries on FOMC statement days", {"enable_fomc_day_filter": False}, {}),
    ("bank_holiday", "No new entries on Fed bank holidays", {"enable_bank_holiday_filter": False}, {}),
]


def ablation_config(cfg: Any, label: str) -> Tuple[Any, str]:
    """A copy of the config with one extra variant: the base with one rule switched off."""
    _, _, exp_over, strat_over = next(a for a in ABLATIONS if a[0] == label)
    base = cfg.variants[BASE_KEY]
    key = f"abl_{label}"
    variant = replace(
        base,
        key=key,
        name=f"{base.name} - {label}",
        strategy_overrides={**base.strategy_overrides, **strat_over},
        experience_overrides={**base.experience_overrides, **exp_over},
    )
    return replace(cfg, variants={**cfg.variants, key: variant}), key


def chunk_path(start: str) -> Path:
    return OUT_DIR / f"chunk_{start}.json"


def run_chunk(start: str, keep_until: str, allow_dirty: bool = False) -> None:
    import pandas as pd

    import main as m
    from core.data_loader import load_databento_pair
    from run_config import build_engine, drop_bad_ticks, load_config

    if not rules_match_freeze() and not allow_dirty:
        raise SystemExit(f"Rule code differs from {FREEZE_TAG}; refusing to run.")
    out = chunk_path(start)
    done: Dict[str, Any] = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {"results": {}}
    t0 = time.perf_counter()
    cfg = load_config(str(CONFIG_PATH))
    end = min(pd.Timestamp(keep_until) + pd.Timedelta(days=RUN_ON_DAYS), pd.Timestamp(DATA_END))
    end_str = end.strftime("%Y-%m-%d %H:%M:%S")
    print(f"Chunk {start} -> {keep_until} (runs to {end_str})", flush=True)
    df_es, df_nq = load_databento_pair(data_dir=ROOT / "data", start_date=start, end_date=end_str)
    df_es = drop_bad_ticks(cfg, "ES", df_es)
    df_nq = drop_bad_ticks(cfg, "NQ", df_nq)
    engines = {sym: build_engine(cfg, sym) for sym in ("ES", "NQ")}
    lo = pd.Timestamp(start).tz_localize("America/New_York")
    hi = pd.Timestamp(keep_until).tz_localize("America/New_York")

    for label, *_ in ABLATIONS:
        if label in done["results"]:
            continue
        tv = time.perf_counter()
        cfg2, key = ablation_config(cfg, label)
        r_es, _, r_nq, _ = m.run_cross_index_pair(cfg2, engines, df_es, df_nq, key)
        trades = [trade_to_dict(t, label, cfg2.variants[key].name) for r in (r_es, r_nq) for t in r.trades if lo <= t.entry_time < hi]
        done["results"][label] = trades
        done.update(start=start, keep_until=keep_until, run_end=end_str, freeze_tag=FREEZE_TAG,
                    rules_match_freeze=rules_match_freeze(), peak_memory_mb=round(peak_memory_mb(), 1))
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(done), encoding="utf-8")
        tmp.replace(out)
        print(f"   {label}: {len(trades)} trades ({time.perf_counter() - tv:.0f} s)", flush=True)
    print(f"Chunk {start} done ({time.perf_counter() - t0:.0f} s, peak {peak_memory_mb():.0f} MB)", flush=True)


def run_all(allow_dirty: bool = False, n_jobs: int = 1) -> None:
    if not rules_match_freeze() and not allow_dirty:
        raise SystemExit(f"Rule code differs from {FREEZE_TAG}; refusing to run.")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    labels = [a[0] for a in ABLATIONS]
    jobs = []
    for start, keep_until in CHUNKS:
        p = chunk_path(start)
        if p.exists() and set(labels) <= set(json.loads(p.read_text(encoding="utf-8"))["results"]):
            print(f"Chunk {start}: already done, skipped", flush=True)
            continue
        log = OUT_DIR / f"chunk_{start}.log"
        cmd = [sys.executable, str(Path(__file__).resolve()), "chunk", "--start", start, "--keep-until", keep_until]
        if allow_dirty:
            cmd.append("--allow-dirty")
        jobs.append((f"{start} -> {keep_until}", cmd, log))
    if jobs:
        # Logs are appended to (a resumed chunk keeps its earlier lines).
        run_chunk_processes(jobs, safe_jobs(min(n_jobs, len(jobs))))
    report()


def load_results() -> Dict[str, List[Dict[str, Any]]]:
    import pandas as pd

    res: Dict[str, List[Dict[str, Any]]] = {}
    for start, _ in CHUNKS:
        p = chunk_path(start)
        if not p.exists():
            continue
        for label, trades in json.loads(p.read_text(encoding="utf-8"))["results"].items():
            for t in trades:
                day = pd.Timestamp(t["entry_time"]).strftime("%Y-%m-%d")
                if not (CALIBRATION[0] <= day <= CALIBRATION[1]):
                    res.setdefault(label, []).append(t)
    return res


def _year(t: Dict[str, Any]) -> str:
    return t["entry_time"][:4]


def _key(t: Dict[str, Any]) -> Tuple[str, str]:
    return t["symbol"], t["entry_time"]


def report() -> None:
    import statistics as st

    res = load_results()
    if "base" not in res:
        print("No results yet.")
        return
    years = sorted({_year(t) for t in res["base"]})
    base = res["base"]
    base_r = {y: sum(t["r_multiple"] for t in base if _year(t) == y) for y in years}

    # Sanity check: the base must reproduce the frozen 5-year run of the same variant.
    oos = [t for s, _ in CHUNKS if (ROOT / "data" / "oos" / f"chunk_{s}.json").exists()
           for t in json.loads((ROOT / "data" / "oos" / f"chunk_{s}.json").read_text(encoding="utf-8"))["trades"]
           if t["variant"] == BASE_KEY and not (CALIBRATION[0] <= t["entry_time"][:10] <= CALIBRATION[1])]
    same = sorted((_key(t), round(t["r_multiple"], 9)) for t in oos) == sorted((_key(t), round(t["r_multiple"], 9)) for t in base)
    print(f"Base = Exp (Fixed SL), {len(base)} trades, {sum(t['r_multiple'] for t in base):+.1f}R. "
          f"Matches the 5-year run trade for trade: {same}")
    print("Rule value = base R - R with the rule switched off. Positive = the rule earned R that year.")
    print("Removed trades = trades that appear only with the rule off (what the rule kept you out of).")
    print()
    w = 16 + 9 * len(years) + 60
    print("=" * w)
    head = f"{'RULE':<16}" + "".join(f"{y:>9}" for y in years) + f"{'5Y TOTAL':>10} | {'HELPS':>5} | {'REMOVED TRADES: N, AVG R, t':>27} | {'TRADES':>7}"
    print(head)
    print("-" * w)
    rows = []
    for label, desc, *_ in ABLATIONS[1:]:
        if label not in res:
            continue
        abl = res[label]
        vals = [base_r[y] - sum(t["r_multiple"] for t in abl if _year(t) == y) for y in years]
        bk = {_key(t) for t in base}
        removed = [t["r_multiple"] for t in abl if _key(t) not in bk]
        if len(removed) >= 2 and st.stdev(removed) > 0:
            rem = f"{len(removed):>4}, {st.mean(removed):+.2f}R, t={st.mean(removed) / (st.stdev(removed) / len(removed) ** 0.5):+.1f}"
        elif removed:
            rem = f"{len(removed):>4}, {st.mean(removed):+.2f}R"
        else:
            rem = "   0"
        helps = sum(1 for v in vals if v > 0.05)
        rows.append((sum(vals), label, desc, vals, helps, rem, len(abl)))
    for total, label, desc, vals, helps, rem, n in sorted(rows, key=lambda r: -r[0]):
        print(f"{label:<16}" + "".join(f"{v:>+8.1f}R" for v in vals) + f"{total:>+9.1f}R | {helps:>2}/{len(years)} | {rem:>27} | {n:>7}")
    print("=" * w)
    print(f"Base trades per year: " + ", ".join(f"{y}: {sum(1 for t in base if _year(t) == y)} ({base_r[y]:+.1f}R)" for y in years))
    print()
    print("WHAT EACH RULE IS:")
    for label, desc, *_ in ABLATIONS[1:]:
        print(f"  {label:<16} {desc}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("chunk")
    c.add_argument("--start", required=True)
    c.add_argument("--keep-until", required=True)
    c.add_argument("--allow-dirty", action="store_true")
    a = sub.add_parser("run")
    a.add_argument("--allow-dirty", action="store_true")
    a.add_argument("--jobs", type=int, default=1,
                   help="chunks run at the same time (default 1; ~2 GB RAM each, capped by free RAM)")
    sub.add_parser("report")
    args = ap.parse_args()
    if args.cmd == "chunk":
        run_chunk(args.start, args.keep_until, args.allow_dirty)
    elif args.cmd == "run":
        run_all(args.allow_dirty, args.jobs)
    else:
        report()


if __name__ == "__main__":
    with run_log("rule_ablation"):
        main()
