# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Out-of-sample run of the frozen rules (Stage 3, step 5).

    python tools/oos_run.py all                 # every chunk, resumable, then a summary
    python tools/oos_run.py all --jobs 3        # same, 3 chunks at a time (identical results)
    python tools/oos_run.py summary             # summary of the chunks already done
    python tools/oos_run.py chunk --start 2023-01-01 --keep-until 2024-01-01 --out data/oos/chunk_2023.json

Runs every variant of config/default.toml on the whole Databento history with the
same flow as main.py: Pure per index, the other variants as ES/NQ pairs with
cross-index arbitration (max 1 trade a day across both).

- One calendar year per process, so memory stays bounded. Each chunk is loaded
  the way main.py loads the golden month (125 days of HTF look-back before its
  start), and it runs 21 days past its boundary so trades open there can finish.
  Only trades ENTERED inside [start, keep_until) are kept.
- The first chunk starts 2022-03-14, 126 days after the first bar (2021-11-08),
  so it has the full look-back too.
- The calibration month Sep 29 - Oct 30 2026 runs (the rules need continuous
  bars) but its trades are marked and left out of every out-of-sample number.
- Refuses to run if the rule code differs from the freeze tag.

Trades are saved as JSON (one file per chunk) in data/oos/.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Tag new runs must match. Chunk files record the tag they ran under (the first 5-year run:
# v1.1-frozen; v1.2-frozen adds the Vol-Scaled variant and leaves the others byte-identical,
# which every subset run re-checks by re-running Exp (Fixed SL), see load_trades()).
# v1.3-frozen is a speed-up only: the same rules, proven by re-running all 5 chunks with all
# 6 variants and getting every trade of the v1.1 / v1.2 files back unchanged.
FREEZE_TAG = "v1.3-frozen"
RULE_PATHS = ["strategies", "engine", "domain", "core", "config", "run_config.py"]
OUT_DIR = ROOT / "data" / "oos"
CONFIG_PATH = ROOT / "config" / "default.toml"

DATA_FIRST_DAY = "2021-11-08"
CHUNKS = [
    ("2022-03-14", "2023-01-01"),
    ("2023-01-01", "2024-01-01"),
    ("2024-01-01", "2025-01-01"),
    ("2025-01-01", "2026-01-01"),
    ("2026-01-01", "2026-11-07"),
]
RUN_ON_DAYS = 21
DATA_END = "2026-11-07 00:00:00"
CALIBRATION = ("2026-09-29", "2026-10-30")   # inclusive NY entry dates, excluded from OOS


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def rules_match_freeze() -> bool:
    diff = subprocess.run(
        ["git", "diff", "--quiet", FREEZE_TAG, "--", *RULE_PATHS], cwd=ROOT
    )
    return diff.returncode == 0


def peak_memory_mb() -> float:
    """Peak working set of this process (Windows); NaN elsewhere."""
    if os.name != "nt":
        return float("nan")

    class PMC(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    pmc = PMC()
    pmc.cb = ctypes.sizeof(PMC)
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
    if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
        return float("nan")
    return pmc.PeakWorkingSetSize / 2**20


# Memory one chunk process needs at its peak (measured: 1.4-2.0 GB per calendar year), plus margin.
CHUNK_MEMORY_MB = 2300


def available_memory_mb() -> float:
    """Free physical memory (Windows); NaN elsewhere."""
    if os.name != "nt":
        return float("nan")

    class MS(ctypes.Structure):
        _fields_ = [
            ("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    ms = MS()
    ms.dwLength = ctypes.sizeof(MS)
    if not ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(ctypes.byref(ms)):
        return float("nan")
    return ms.ullAvailPhys / 2**20


def safe_jobs(requested: int) -> int:
    """Cap parallel chunk processes by free RAM, so the machine never starts swapping."""
    requested = max(1, int(requested))
    free = available_memory_mb()
    if math.isnan(free):
        return requested
    fits = max(1, int(free // CHUNK_MEMORY_MB))
    if fits < requested:
        print(f"Only {free / 1024:.1f} GB RAM free: running {fits} chunk(s) at a time instead of {requested}.",
              flush=True)
    return min(requested, fits)


def run_chunk_processes(jobs: List[tuple], n_jobs: int) -> None:
    """Run chunk subprocesses, up to n_jobs at a time.

    jobs: (label, cmd, log_path). Each chunk is its own process with its own data load,
    engine and RNG, exactly as in the sequential run, so running several at once cannot
    change any trade. Only the order the chunks finish in differs.
    """
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    pending = list(jobs)
    running: List[tuple] = []
    failed: List[str] = []
    t0 = time.time()
    while pending or running:
        while pending and len(running) < n_jobs and not failed:
            label, cmd, log = pending.pop(0)
            fh = open(log, "a", encoding="utf-8")
            print(f"Chunk {label}: running (log {log.name})", flush=True)
            running.append((label, subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=fh,
                                                    stderr=subprocess.STDOUT), fh, log))
        if failed:
            pending.clear()
        for item in list(running):
            label, proc, fh, log = item
            rc = proc.poll()
            if rc is None:
                continue
            fh.close()
            running.remove(item)
            lines = log.read_text(encoding="utf-8").strip().splitlines()
            if rc != 0:
                failed.append(f"Chunk {label} failed (exit {rc}); see {log}")
                print("   " + failed[-1], flush=True)
            else:
                print(f"   {lines[-1] if lines else 'done'}  [{time.time() - t0:.0f} s since start]", flush=True)
        if running:
            time.sleep(2)
    if failed:
        raise SystemExit("\n".join(failed))


def _jsonable(v: Any) -> bool:
    return v is None or isinstance(v, (str, bool, int)) or (isinstance(v, float) and math.isfinite(v))


def trade_to_dict(t: Any, variant: str, variant_name: str) -> Dict[str, Any]:
    meta = t.metadata or {}
    scalars = {k: v for k, v in meta.items() if _jsonable(v)}
    partials = [
        {"price": float(p["price"]), "weight": float(p["weight"]), "label": str(p.get("label", ""))}
        for p in (meta.get("partial_targets") or [])
    ]
    return {
        "variant": variant,
        "variant_name": variant_name,
        "symbol": t.symbol,
        "direction": t.direction,
        "entry_time": t.entry_time.isoformat(),
        "exit_time": t.exit_time.isoformat(),
        "entry_price": float(t.entry_price),
        "exit_price": float(t.exit_price),
        "stop_loss": float(t.stop_loss),
        "final_stop_loss": float(meta.get("final_stop_loss", t.stop_loss)),
        "take_profit": float(t.take_profit),
        "partial_targets": partials,
        "quantity": float(t.quantity),
        "exit_reason": t.exit_reason,
        "points_pnl": float(t.points_pnl),
        "commission": float(t.commission),
        "net_pnl": float(t.net_pnl),
        "r_multiple": float(t.r_multiple),
        "meta": scalars,
    }


def run_chunk(start: str, keep_until: str, out: Path, allow_dirty: bool = False,
              variants: Optional[List[str]] = None) -> None:
    import pandas as pd

    import main as m
    from core.data_loader import load_databento_pair
    from run_config import VARIANT_KEYS, build_engine, build_strategy, drop_bad_ticks, load_config

    if not rules_match_freeze() and not allow_dirty:
        raise SystemExit(f"Rule code differs from {FREEZE_TAG}; refusing to run (see RULE_PATHS).")

    t0 = time.perf_counter()
    cfg = load_config(str(CONFIG_PATH))
    end = min(pd.Timestamp(keep_until) + pd.Timedelta(days=RUN_ON_DAYS), pd.Timestamp(DATA_END))
    end_str = end.strftime("%Y-%m-%d %H:%M:%S")
    print(f"Chunk {start} -> {keep_until} (runs to {end_str})", flush=True)

    df_es, df_nq = load_databento_pair(data_dir=ROOT / "data", start_date=start, end_date=end_str)
    df_es = drop_bad_ticks(cfg, "ES", df_es)
    df_nq = drop_bad_ticks(cfg, "NQ", df_nq)
    print(f"   ES {df_es.index[0]} -> {df_es.index[-1]} ({len(df_es)} bars)", flush=True)
    print(f"   NQ {df_nq.index[0]} -> {df_nq.index[-1]} ({len(df_nq)} bars)", flush=True)
    engines = {sym: build_engine(cfg, sym) for sym in ("ES", "NQ")}

    keys = list(variants) if variants else list(VARIANT_KEYS)
    unknown = [k for k in keys if k not in VARIANT_KEYS]
    if unknown:
        raise SystemExit(f"Unknown variant(s): {', '.join(unknown)}")
    results: Dict[str, List[Any]] = {}
    for key in keys:
        tv = time.perf_counter()
        if key == "pure":
            r_es = engines["ES"].run(df_es, strategy=build_strategy(cfg, key, "ES"), df_secondary=df_nq, precompute_domain=True)
            r_nq = engines["NQ"].run(df_nq, strategy=build_strategy(cfg, key, "NQ"), df_secondary=df_es, precompute_domain=True)
        else:
            r_es, _, r_nq, _ = m.run_cross_index_pair(cfg, engines, df_es, df_nq, key)
        results[key] = [r_es, r_nq]
        print(f"   {key}: ES {r_es.total_trades} / NQ {r_nq.total_trades} trades ({time.perf_counter() - tv:.0f} s)", flush=True)

    lo = pd.Timestamp(start).tz_localize("America/New_York")
    hi = pd.Timestamp(keep_until).tz_localize("America/New_York")
    trades: List[Dict[str, Any]] = []
    dropped = 0
    for key, pair in results.items():
        name = cfg.variants[key].name
        for r in pair:
            for t in r.trades:
                if lo <= t.entry_time < hi:
                    trades.append(trade_to_dict(t, key, name))
                else:
                    dropped += 1

    payload = {
        "start": start,
        "keep_until": keep_until,
        "run_end": end_str,
        "bars": {"ES": len(df_es), "NQ": len(df_nq)},
        "git_head": _git("rev-parse", "HEAD"),
        "freeze_tag": FREEZE_TAG,
        "rules_match_freeze": rules_match_freeze(),
        "seconds": round(time.perf_counter() - t0, 1),
        "peak_memory_mb": round(peak_memory_mb(), 1),
        "trades_outside_chunk_dropped": dropped,
        "variants": keys,
        "trades": trades,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    tmp.replace(out)
    print(f"Saved {len(trades)} trades to {out} ({payload['seconds']} s, peak {payload['peak_memory_mb']} MB)", flush=True)


def chunk_path(start: str, variants: Optional[List[str]] = None) -> Path:
    """The full run's file, or a subset run's file (`chunk_<start>__<v1>+<v2>.json`)."""
    if variants:
        return OUT_DIR / f"chunk_{start}__{'+'.join(variants)}.json"
    return OUT_DIR / f"chunk_{start}.json"


# Variants that a subset run re-ran although the full run already has them, with whether the
# re-run reproduced the full run's trades exactly (filled by load_trades, printed by summary).
REPRODUCED: Dict[str, List[bool]] = {}


def _trade_sig(t: Dict[str, Any]) -> tuple:
    return (t["symbol"], t["entry_time"], t["exit_time"], t["exit_reason"], round(t["r_multiple"], 9), round(t["net_pnl"], 6))


def load_trades(include_calibration: bool = False) -> List[Dict[str, Any]]:
    import pandas as pd

    rows: List[Dict[str, Any]] = []
    REPRODUCED.clear()
    for start, _ in CHUNKS:
        chunk_trades: List[Dict[str, Any]] = []
        full = chunk_path(start)
        have: set = set()
        if full.exists():
            chunk_trades = json.loads(full.read_text(encoding="utf-8"))["trades"]
            have = {t["variant"] for t in chunk_trades}
        for extra in sorted(OUT_DIR.glob(f"chunk_{start}__*.json")):
            payload = json.loads(extra.read_text(encoding="utf-8"))
            for key in payload.get("variants", []):
                new = [t for t in payload["trades"] if t["variant"] == key]
                if key in have:
                    old = [t for t in chunk_trades if t["variant"] == key]
                    REPRODUCED.setdefault(key, []).append(
                        sorted(map(_trade_sig, old)) == sorted(map(_trade_sig, new))
                    )
                else:
                    chunk_trades.extend(new)
                    have.add(key)
        for t in chunk_trades:
            day = pd.Timestamp(t["entry_time"]).strftime("%Y-%m-%d")
            t["calibration"] = CALIBRATION[0] <= day <= CALIBRATION[1]
            if include_calibration or not t["calibration"]:
                rows.append(t)
    return rows


def stop_was_moved(t: Dict[str, Any]) -> bool:
    """True when the stop really moved (trailed / to breakeven); `stop_loss` is the initial stop."""
    return abs(t["final_stop_loss"] - t["stop_loss"]) > 1e-9


def outcome(t: Dict[str, Any]) -> str:
    """W / BE / L for the summary table.

    The engine labels a stop-out BE_TRAILED_SL when the stop moved OR when partials made the
    trade net positive. With a fixed stop the second case is a partial profit followed by the
    rest stopped at the ORIGINAL stop, which is a win, not a breakeven. Here BE means only that
    the stop was really moved; every other trade is W or L by its net PnL. Display only: the
    engine label and every number in the table are unchanged.
    """
    if t["exit_reason"] == "BE_TRAILED_SL" and stop_was_moved(t):
        return "BE"
    return "W" if t["net_pnl"] > 0 else "L"


def table_metrics(rows: List[Dict[str, Any]], capital: float, days: Any) -> Dict[str, float]:
    """main.py's columns, computed from closed trades (no intrabar equity is saved)."""
    import numpy as np
    import pandas as pd

    n = len(rows)
    oc = [outcome(t) for t in rows]
    pnl = [t["net_pnl"] for t in rows]
    rs = [t["r_multiple"] for t in rows]
    gain = sum(p for p in pnl if p > 0)
    loss = -sum(p for p in pnl if p <= 0)
    ordered = sorted(rows, key=lambda t: t["exit_time"])
    eq = capital + np.cumsum([t["net_pnl"] for t in ordered])
    peak = np.maximum.accumulate(np.concatenate([[capital], eq]))[1:]
    dd = peak - eq
    i = int(np.argmax(dd / peak))
    daily = pd.Series(0.0, index=days)
    for t in rows:
        d = pd.Timestamp(t["exit_time"]).normalize().tz_localize(None)
        if d in daily.index:
            daily[d] += t["net_pnl"]
    ret = daily / capital
    sharpe = float(ret.mean() / ret.std() * np.sqrt(252)) if ret.std() > 0 else 0.0
    return {
        "n": n, "w": oc.count("W"), "be": oc.count("BE"), "l": oc.count("L"),
        "pnl": sum(pnl), "pf": gain / loss if loss > 0 else float("inf"), "sharpe": sharpe,
        "dd_pct": float(dd[i] / peak[i] * 100), "dd_usd": float(dd.max()),
        "avg_r": sum(rs) / n, "tot_r": sum(rs),
    }


def summary() -> None:
    import pandas as pd

    from run_config import VARIANT_KEYS, load_config

    cfg = load_config(str(CONFIG_PATH))
    done = [s for s, _ in CHUNKS if chunk_path(s).exists()]
    print(f"Chunks done: {len(done)}/{len(CHUNKS)} ({', '.join(done)})")
    for s in done:
        files = [chunk_path(s)] + sorted(OUT_DIR.glob(f"chunk_{s}__*.json"))
        for f in files:
            p = json.loads(f.read_text(encoding="utf-8"))
            what = "all variants" if f == chunk_path(s) else ", ".join(p.get("variants", []))
            print(f"   {s} ({what}): {p['seconds']} s, peak {p['peak_memory_mb']} MB, "
                  f"rules match {p['freeze_tag']}: {p['rules_match_freeze']}")
    trades = load_trades()
    for key, ok in REPRODUCED.items():
        print(f"Re-run of {key} under the newer tag reproduces the first run trade for trade: "
              f"{all(ok)} ({sum(ok)}/{len(ok)} chunks)")
    eod = [t for t in trades if t["exit_reason"] == "END_OF_DATA"]
    print(f"Out-of-sample trades {CHUNKS[0][0]} -> {CHUNKS[-1][1]} (calibration month {CALIBRATION[0]} - {CALIBRATION[1]} "
          f"excluded): {len(trades)}; END_OF_DATA exits: {len(eod)}")
    print()
    days = pd.bdate_range(CHUNKS[0][0], CHUNKS[-1][1], inclusive="left")
    days = days[(days < pd.Timestamp(CALIBRATION[0])) | (days > pd.Timestamp(CALIBRATION[1]))]
    capital = float(cfg.engine["initial_capital"])
    width = 132
    for sym in ("ES", "NQ", "ES+NQ"):
        print("=" * width)
        print(f"{sym} RESULTS" + ("  (two $%s accounts added together)" % f"{capital:,.0f}" if sym == "ES+NQ" else ""))
        print("-" * width)
        print(
            f"{'STRATEGY NAME':<34} | {'SYM':<5} | {'TRADES':>6} | {'W/BE/L':>11} | {'WIN %':>6} | {'NET PnL ($)':>12} | "
            f"{'PF':>5} | {'SHARPE':>6} | {'MAX DD %':>8} | {'MAX DD ($)':>10} | {'AVG R':>6} | {'TOTAL R':>8}"
        )
        print("-" * width)
        for key in VARIANT_KEYS:
            rows = [t for t in trades if t["variant"] == key and (sym == "ES+NQ" or t["symbol"] == sym)]
            if not rows:
                continue
            m = table_metrics(rows, capital * (2 if sym == "ES+NQ" else 1), days)
            pf = f"{m['pf']:.2f}" if m["pf"] != float("inf") else "INF"
            wbl = f"{m['w']}/{m['be']}/{m['l']}"
            print(
                f"{cfg.variants[key].name:<34} | {sym:<5} | {m['n']:>6} | {wbl:>11} | "
                f"{m['w'] / m['n'] * 100:>5.1f}% | {m['pnl']:>+12.2f} | {pf:>5} | {m['sharpe']:>6.2f} | "
                f"{m['dd_pct']:>7.2f}% | {m['dd_usd']:>10.0f} | {m['avg_r']:>+5.2f}R | {m['tot_r']:>+7.1f}R"
            )
        print("=" * width)
        print()
    print("NOTES:")
    print("  W/BE/L   BE = the stop was really moved (trailed / breakeven). A partial profit followed by the rest")
    print("           stopped at the ORIGINAL stop is a W (main.py's engine label calls it BE). WIN % = W / trades.")
    print("  PF       gross $ won / gross $ lost.  AVG R / TOTAL R: R = points / initial risk (slippage in, commission out).")
    print("  SHARPE   daily net PnL / capital, annualised with sqrt(252), every weekday counted (main.py uses minute equity).")
    print("  MAX DD   on the closed-trade equity curve from the start capital (main.py also counts open-trade swings).")
    print("           Every trade risks a fixed ~$1,000, so PnL adds up across the yearly chunks.")


def run_all(allow_dirty: bool = False, variants: Optional[List[str]] = None, n_jobs: int = 1) -> None:
    if not rules_match_freeze() and not allow_dirty:
        raise SystemExit(f"Rule code differs from {FREEZE_TAG}; refusing to run (see RULE_PATHS).")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = []
    for start, keep_until in CHUNKS:
        out = chunk_path(start, variants)
        if out.exists():
            print(f"Chunk {start}: already done, skipped", flush=True)
            continue
        log = out.with_suffix(".log")
        log.write_text("", encoding="utf-8")
        cmd = [sys.executable, str(Path(__file__).resolve()), "chunk", "--start", start,
               "--keep-until", keep_until, "--out", str(out)]
        if variants:
            cmd += ["--variants", ",".join(variants)]
        if allow_dirty:
            cmd.append("--allow-dirty")
        jobs.append((f"{start} -> {keep_until}", cmd, log))
    if jobs:
        run_chunk_processes(jobs, safe_jobs(min(n_jobs, len(jobs))))
    summary()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("chunk")
    c.add_argument("--start", required=True)
    c.add_argument("--keep-until", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--allow-dirty", action="store_true")
    c.add_argument("--variants", help="comma-separated variant keys (default: all)")
    a = sub.add_parser("all")
    a.add_argument("--allow-dirty", action="store_true")
    a.add_argument("--variants", help="comma-separated variant keys; saved to separate files and merged "
                                      "by summary (default: all variants, the full run)")
    a.add_argument("--jobs", type=int, default=1,
                   help="chunks run at the same time (default 1; each needs ~2 GB RAM, capped by free RAM). "
                        "Results are identical to a sequential run: every chunk is its own process.")
    sub.add_parser("summary")
    args = ap.parse_args()
    variants = [v.strip() for v in args.variants.split(",") if v.strip()] if getattr(args, "variants", None) else None
    if args.cmd == "chunk":
        run_chunk(args.start, args.keep_until, Path(args.out), args.allow_dirty, variants)
    elif args.cmd == "all":
        run_all(args.allow_dirty, variants, args.jobs)
    else:
        summary()


if __name__ == "__main__":
    main()
