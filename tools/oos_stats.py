# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Confidence intervals, detectable effect and multiple-comparison correction
for the 5-year out-of-sample result (supervisor's review, 2026-12-21).

    python tools/oos_stats.py                # needs data/oos/chunk_*.json and random_test.json
    python tools/oos_stats.py --boot 20000   # more bootstrap resamples

Reads only saved results; runs no backtest and changes no rule.

Per variant and index (ES, NQ, ES+NQ):
- average R with a 95% confidence interval two ways: normal approximation
  (mean +- 1.96 * SE, SE = sample SD / sqrt(n)) and a percentile bootstrap
  (resampling trades, fixed seed). The out-of-sample rows have 198+ trades, where
  the normal and Student-t quantiles differ by < 1%; the calibration month is too
  small for either, so it gets no interval;
- the same interval for "average R minus the matched random average R"
  (the random average comes from 10,000 runs, so its own error is negligible);
- minimum detectable effect (MDE): the smallest true improvement over random
  that a one-sided test at alpha = 0.05 finds with 80% power,
  MDE = (z_0.95 + z_0.80) * SE; also at the Holm/Bonferroni-adjusted alpha of the
  primary family (alpha / number of primary tests);
- the matched random-entry p-value (from tools/oos_random_test.py) with Holm
  (family-wise error) and Benjamini-Hochberg (false discovery rate) adjustment.

Families: the primary family is the ES+NQ row of every variant (one test per
variant); the full family adds the per-index rows. The calibration month
(Sep 29 - Oct 30 2026) is shown separately as the in-sample contrast.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import NormalDist
from typing import Dict, List, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.oos_run import OUT_DIR, load_trades  # noqa: E402

ALPHA = 0.05
POWER = 0.80
SYMBOLS = ("ES", "NQ", "ES+NQ")


def z(q: float) -> float:
    return NormalDist().inv_cdf(q)


def mean_ci(r: Sequence[float], level: float = 0.95) -> Dict[str, float]:
    """Mean, SD, SE and the normal-approximation interval."""
    a = np.asarray(r, float)
    n = a.size
    mean = float(a.mean()) if n else float("nan")
    sd = float(a.std(ddof=1)) if n > 1 else float("nan")
    se = sd / math.sqrt(n) if n > 1 else float("nan")
    h = z(0.5 + level / 2) * se
    return {"n": n, "mean": mean, "sd": sd, "se": se, "lo": mean - h, "hi": mean + h}


def bootstrap_ci(r: Sequence[float], boot: int, seed: int, level: float = 0.95) -> tuple:
    """Percentile bootstrap interval of the mean (resampling trades with replacement)."""
    a = np.asarray(r, float)
    if a.size < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = np.empty(boot)
    step = max(1, 4_000_000 // a.size)
    for s in range(0, boot, step):
        k = min(step, boot - s)
        means[s:s + k] = a[rng.integers(0, a.size, size=(k, a.size))].mean(1)
    lo, hi = np.percentile(means, [50 * (1 - level), 50 * (1 + level)])
    return float(lo), float(hi)


def mde(se: float, alpha: float = ALPHA, power: float = POWER) -> float:
    """Smallest true effect a one-sided z-test at `alpha` detects with `power`."""
    return (z(1 - alpha) + z(power)) * se


def holm(p: Sequence[float]) -> List[float]:
    """Holm step-down adjusted p-values (family-wise error rate)."""
    m = len(p)
    order = sorted(range(m), key=lambda i: p[i])
    out = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out


def bh(p: Sequence[float]) -> List[float]:
    """Benjamini-Hochberg adjusted p-values (false discovery rate)."""
    m = len(p)
    order = sorted(range(m), key=lambda i: p[i], reverse=True)
    out = [0.0] * m
    running = 1.0
    for rank, i in enumerate(order):
        running = min(running, p[i] * m / (m - rank))
        out[i] = running
    return out


def group(trades: List[dict], variant: str, sym: str) -> List[float]:
    return [t["r_multiple"] for t in trades if t["variant"] == variant and (sym == "ES+NQ" or t["symbol"] == sym)]


def build(trades: List[dict], calib: List[dict], random_rows: Optional[List[dict]], boot: int, seed: int) -> dict:
    variants: List[str] = []
    names: Dict[str, str] = {}
    for t in trades:
        if t["variant"] not in names:
            variants.append(t["variant"])
            names[t["variant"]] = t.get("variant_name", t["variant"])
    rand = {(r["variant"], r["symbol"]): r for r in (random_rows or [])}
    primary = [v for v in variants if (v, "ES+NQ") in rand]
    alpha_adj = ALPHA / max(1, len(primary))

    rows = []
    for v in variants:
        for sym in SYMBOLS:
            r = group(trades, v, sym)
            if not r:
                continue
            ci = mean_ci(r)
            blo, bhi = bootstrap_ci(r, boot, seed)
            rr = rand.get((v, sym))
            row = {
                "variant": v, "name": names[v], "symbol": sym, **ci, "boot_lo": blo, "boot_hi": bhi,
                "mde": mde(ci["se"]), "mde_adjusted": mde(ci["se"], alpha_adj),
                "random_avg_r": rr["random_avg_r"] if rr else None,
                "random_sd": rr.get("random_sd") if rr else None,
                "p_value": rr["p_value"] if rr else None,
            }
            if rr:
                row["excess"] = ci["mean"] - rr["random_avg_r"]
                row["excess_lo"] = ci["lo"] - rr["random_avg_r"]
                row["excess_hi"] = ci["hi"] - rr["random_avg_r"]
            c = group(calib, v, sym)
            if c:
                row["calibration"] = {"n": len(c), "mean": float(np.mean(c))}
            rows.append(row)

    for fam, pick in (("primary", lambda x: x["symbol"] == "ES+NQ"), ("full", lambda x: True)):
        sel = [x for x in rows if x["p_value"] is not None and pick(x)]
        for x, h, b in zip(sel, holm([x["p_value"] for x in sel]), bh([x["p_value"] for x in sel])):
            x[f"p_holm_{fam}"], x[f"p_bh_{fam}"] = h, b
    return {
        "alpha": ALPHA, "power": POWER, "bootstrap_resamples": boot, "seed": seed,
        "primary_tests": len(primary), "alpha_adjusted": alpha_adj, "rows": rows,
    }


def fmt_p(p: Optional[float]) -> str:
    return f"{p:.3f}" if p is not None else "  -  "


def print_report(rep: dict) -> None:
    rows = rep["rows"]
    w = 150
    print(f"95% confidence intervals of the average R (out of sample, calibration month out). "
          f"Bootstrap: {rep['bootstrap_resamples']} resamples, seed {rep['seed']}.")
    print("=" * w)
    print(f"{'STRATEGY NAME':<34} | {'SYM':<5} | {'N':>5} | {'AVG R':>6} | {'95% CI (normal)':>16} | "
          f"{'95% CI (bootstrap)':>18} | {'RANDOM':>7} | {'AVG - RANDOM, 95% CI':>26} | {'MDE':>5} | {'MDE adj':>7}")
    print("-" * w)
    last = None
    for x in rows:
        if last and x["variant"] != last:
            print("-" * w)
        last = x["variant"]
        exc = (f"{x['excess']:+.3f} [{x['excess_lo']:+.3f}, {x['excess_hi']:+.3f}]"
               if "excess" in x else "-")
        rnd = f"{x['random_avg_r']:+.3f}" if x["random_avg_r"] is not None else "-"
        ci_n = "[{:+.3f}, {:+.3f}]".format(x["lo"], x["hi"])
        ci_b = "[{:+.3f}, {:+.3f}]".format(x["boot_lo"], x["boot_hi"])
        print(f"{x['name']:<34} | {x['symbol']:<5} | {x['n']:>5} | {x['mean']:>+6.3f} | "
              f"{ci_n:>16} | {ci_b:>18} | "
              f"{rnd:>7} | {exc:>26} | {x['mde']:>5.3f} | {x['mde_adjusted']:>7.3f}")
    print("=" * w)
    print(f"MDE: smallest true improvement over random (in R per trade) that a one-sided test at alpha {rep['alpha']} "
          f"finds with {int(rep['power'] * 100)}% power, (z_0.95 + z_0.80) x SE.")
    print(f"MDE adj: the same at alpha {rep['alpha']}/{rep['primary_tests']} = {rep['alpha_adjusted']:.4f} "
          f"(Bonferroni over the {rep['primary_tests']} primary tests).")
    print()
    print("p-values vs matched random entries, raw and adjusted for multiple comparisons")
    print(f"(primary family = the ES+NQ row of each variant, {rep['primary_tests']} tests; full family = every row).")
    print("=" * 112)
    print(f"{'STRATEGY NAME':<34} | {'SYM':<5} | {'p raw':>6} | {'Holm (primary)':>14} | {'BH (primary)':>12} | "
          f"{'Holm (full)':>11} | {'BH (full)':>9}")
    print("-" * 112)
    for x in rows:
        if x["p_value"] is None:
            continue
        print(f"{x['name']:<34} | {x['symbol']:<5} | {fmt_p(x['p_value']):>6} | {fmt_p(x.get('p_holm_primary')):>14} | "
              f"{fmt_p(x.get('p_bh_primary')):>12} | {fmt_p(x.get('p_holm_full')):>11} | {fmt_p(x.get('p_bh_full')):>9}")
    print("=" * 112)
    print()
    print("In-sample contrast: calibration month Sep 29 - Oct 30 2026 (the rules were built on it), same runner.")
    print("=" * 72)
    print(f"{'STRATEGY NAME':<34} | {'SYM':<5} | {'N':>4} | {'AVG R':>6} | {'OOS AVG R':>9}")
    print("-" * 72)
    for x in rows:
        c = x.get("calibration")
        if not c:
            continue
        print(f"{x['name']:<34} | {x['symbol']:<5} | {c['n']:>4} | {c['mean']:>+6.2f} | {x['mean']:>+9.3f}")
    print("=" * 72)
    print("No interval for the calibration month: 2-42 trades per row are too few for the normal approximation.")
    print("The runner's month runs to Oct 30 inside the 2026 chunk, so its counts differ slightly from main.py's")
    print("golden month (Sep 29 - Oct 27).")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boot", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    every = load_trades(include_calibration=True)
    trades = [t for t in every if not t["calibration"]]
    calib = [t for t in every if t["calibration"]]
    rpath = OUT_DIR / "random_test.json"
    random_rows = json.loads(rpath.read_text(encoding="utf-8"))["rows"] if rpath.exists() else None
    if random_rows is None:
        print(f"note: {rpath} not found, p-values and the random comparison are left out "
              f"(run tools/oos_random_test.py first)")
    rep = build(trades, calib, random_rows, args.boot, args.seed)
    print_report(rep)
    out = OUT_DIR / "stats.json"
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
