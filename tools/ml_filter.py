# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""ML filter: can facts known at entry tell good trades from bad ones? (Stage 3)

The design, the pass/fail rule and every setting are pre-registered in
docs/ml_filter_prereg.md (git tag `ml-prereg`), written before any result.

    python tools/ml_filter.py features   # build the feature tables only (shape and gaps, no outcomes)
    python tools/ml_filter.py run        # fit on train, test once; result is SEALED in a file
    python tools/ml_filter.py report     # print the sealed result

`run` refuses to start if this file or the pre-registration differs from the tag, or if
the saved trades were not made with the frozen rules. It prints no result, so the person
running it can stay blind until they choose to open the report.
Reads the saved out-of-sample trades (data/oos/chunk_*.json) and the 1m parquet data; writes
data/oos/ml_filter/ (untracked).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.oos_run import CHUNKS, CONFIG_PATH, FREEZE_TAG, chunk_path, load_trades  # noqa: E402
from tools.oos_stats import holm, mean_ci  # noqa: E402

PREREG_TAG = "ml-prereg"
PREREG_FILES = ("tools/ml_filter.py", "docs/ml_filter_prereg.md")
OUT_DIR = ROOT / "data" / "oos" / "ml_filter"

TRAIN = ("2022-03-14", "2024-09-30")      # inclusive NY entry dates
TEST = ("2024-10-01", "2026-11-06")
SETS = {"pure": "Pure", "exp_fixed_sl": "Exp (Fixed SL)"}
MODELS = ("logistic", "gbm")
PRIMARY = ("pure", "logistic")
PASS_P = 0.05
C_GRID = (0.01, 0.03, 0.1, 0.3, 1.0)
TREES_GRID = (50, 100, 200)
CV_BLOCKS = 6
RANDOM_FILTERS = 10_000
SEED = 42
TYPICAL_DAYS = 60
TREND_SESSIONS = 20

SETUP_TYPES = ("SMT_REVERSAL_MODEL", "1M_COUNTER_BOS_ONLY", "5M_FVG_RETRACE", "5M_EQ_RETRACE")
GRADE = {"B": 0, "A": 1, "A/A+": 2, "A+": 3}
LIQ_TAKEN = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
WEEKDAYS = ("tue", "wed", "thu", "fri")   # Monday is the base

PLAN_COLS = [
    "is_nq", "is_long", "grade", "score", "target_tier", "planned_rr",
    *[f"setup_{s.lower()}" for s in SETUP_TYPES], "liq_taken",
    "sweep_with", "sweep_against", "smt_with", "smt_against", "fvg_with", "fvg_against", "n_partials",
]
MARKET_COLS = [
    "typical_range_bp", "stop_in_typical", "move_since_open", "range_since_open", "overnight_gap",
    "trend_20", "below_high", "minutes_from_open", *[f"wd_{d}" for d in WEEKDAYS],
]
FEATURES = PLAN_COLS + MARKET_COLS


# ----------------------------------------------------------------------------- features: the plan

def plan_features(t: Dict[str, Any]) -> Dict[str, float]:
    """Facts the strategy logged in the trade's plan at entry."""
    m = t.get("meta", {})
    long = t["direction"] == "LONG"
    setup = m.get("retracement_type", "")
    ssl, bsl = bool(m.get("ssl_swept")), bool(m.get("bsl_swept"))
    bull, bear = bool(m.get("bullish_smt")), bool(m.get("bearish_smt"))
    bisi, sibi = float(m.get("bisi_fvg_count") or 0), float(m.get("sibi_fvg_count") or 0)
    out = {
        "is_nq": float(t["symbol"] == "NQ"),
        "is_long": float(long),
        "grade": float(GRADE.get(m.get("grade"), np.nan)),
        "score": float(m.get("score", np.nan)),
        "target_tier": float(m.get("target_tier", np.nan)),
        "planned_rr": float(m.get("planned_rr", np.nan)),
        "liq_taken": float(LIQ_TAKEN.get(m.get("liquidity_already_taken"), np.nan)),
        # a long is helped by sell-side liquidity taken below / a bullish SMT / bullish gaps
        "sweep_with": float(ssl if long else bsl),
        "sweep_against": float(bsl if long else ssl),
        "smt_with": float(bull if long else bear),
        "smt_against": float(bear if long else bull),
        "fvg_with": bisi if long else sibi,
        "fvg_against": sibi if long else bisi,
        "n_partials": float(len(t.get("partial_targets") or [])),
    }
    for s in SETUP_TYPES:
        out[f"setup_{s.lower()}"] = float(setup == s)
    return out


# ----------------------------------------------------------------------------- features: the market

class MarketBars:
    """One index's 1m bars (NY time) plus a per-day table, for entry-time features."""

    def __init__(self, df: pd.DataFrame):
        from engine.session_stats import typical_first_hour_range

        idx = df.index
        if idx.tz is None:
            raise ValueError("bars need a time-zone aware index")
        idx = idx.tz_convert("America/New_York").as_unit("ns")   # asi8 must be ns, like Timestamp.value
        df = df.set_axis(idx)
        self.ns = idx.asi8
        self.open = df["open"].to_numpy(float)
        self.high = df["high"].to_numpy(float)
        self.low = df["low"].to_numpy(float)
        self.close = df["close"].to_numpy(float)
        self.cummax_high = np.maximum.accumulate(self.high)
        self.tz = idx.tz

        local = idx.tz_localize(None)
        minutes = local.hour * 60 + local.minute
        rth = (minutes >= 9 * 60 + 30) & (minutes < 16 * 60)
        day = local.normalize()
        g = pd.DataFrame({"open": self.open[rth], "close": self.close[rth]}, index=day[rth]).groupby(level=0)
        days = pd.DataFrame({"rth_open": g["open"].first(), "rth_close": g["close"].last()})
        days["typical"] = typical_first_hour_range(df, TYPICAL_DAYS).reindex(days.index)
        self.days = days
        self.day_list = list(days.index)
        self.day_pos = {d: i for i, d in enumerate(self.day_list)}

    def features(self, entry_time: str, direction: str, entry_price: float, stop_loss: float) -> Dict[str, float]:
        et = pd.Timestamp(entry_time).tz_convert(self.tz)
        sign = 1.0 if direction == "LONG" else -1.0
        day = et.tz_localize(None).normalize()
        i = int(np.searchsorted(self.ns, et.value))          # first bar at/after entry; use [:i] only
        nan = float("nan")
        out = {c: nan for c in MARKET_COLS}
        for d in WEEKDAYS:
            out[f"wd_{d}"] = float(et.strftime("%a").lower() == d)
        out["minutes_from_open"] = (et - et.normalize() - pd.Timedelta(hours=9, minutes=30)).total_seconds() / 60
        if i == 0 or day not in self.day_pos:
            return out
        typ = float(self.days.at[day, "typical"])
        last_close = self.close[i - 1]
        if not np.isfinite(typ) or typ <= 0:
            return out
        out["typical_range_bp"] = typ / last_close * 1e4
        out["stop_in_typical"] = abs(entry_price - stop_loss) / typ
        out["below_high"] = (self.cummax_high[i - 1] - last_close) / typ

        open_ns = (et.normalize() + pd.Timedelta(hours=9, minutes=30)).value
        j = int(np.searchsorted(self.ns, open_ns))
        if j < i:
            rth_open = self.open[j]
            out["move_since_open"] = sign * (last_close - rth_open) / typ
            out["range_since_open"] = (self.high[j:i].max() - self.low[j:i].min()) / typ
            pos = self.day_pos[day]
            if pos >= 1:
                prev_close = float(self.days["rth_close"].iloc[pos - 1])
                out["overnight_gap"] = sign * (rth_open - prev_close) / typ
            if pos >= 1 + TREND_SESSIONS:
                c_prev = float(self.days["rth_close"].iloc[pos - 1])
                c_old = float(self.days["rth_close"].iloc[pos - 1 - TREND_SESSIONS])
                out["trend_20"] = sign * (c_prev - c_old) / typ
        return out


def load_market() -> Dict[str, MarketBars]:
    from run_config import load_config

    cfg = load_config(str(CONFIG_PATH))
    out = {}
    for sym in ("ES", "NQ"):
        df = pd.read_parquet(ROOT / "data" / f"{sym.lower()}_1m_databento_badj.parquet")
        df = df[(df["high"] - df["low"]) < cfg.symbols[sym].bad_tick_range]   # same bad-tick rule as the runs
        out[sym] = MarketBars(df)
    return out


def entry_day(t: Dict[str, Any]) -> str:
    return pd.Timestamp(t["entry_time"]).strftime("%Y-%m-%d")


def feature_table(trades: List[Dict[str, Any]], market: Dict[str, MarketBars]) -> pd.DataFrame:
    rows = []
    for t in sorted(trades, key=lambda x: pd.Timestamp(x["entry_time"])):
        r = {"entry_time": t["entry_time"], "day": entry_day(t), "symbol": t["symbol"], "r": t["r_multiple"]}
        r.update(plan_features(t))
        r.update(market[t["symbol"]].features(t["entry_time"], t["direction"], t["entry_price"], t["stop_loss"]))
        rows.append(r)
    df = pd.DataFrame(rows)
    df["win"] = (df["r"] > 0).astype(int)
    df["period"] = np.where(df["day"] <= TRAIN[1], "train", np.where(df["day"] >= TEST[0], "test", "gap"))
    return df[(df["day"] >= TRAIN[0]) & (df["day"] <= TEST[1])].reset_index(drop=True)


# ----------------------------------------------------------------------------- models

def make_model(kind: str, param: float):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if kind == "logistic":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=param, max_iter=10_000))
    if kind == "gbm":
        return make_pipeline(SimpleImputer(strategy="median"), HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, min_samples_leaf=40, max_iter=int(param),
            early_stopping=False, random_state=SEED))
    raise ValueError(kind)


def grid(kind: str) -> Tuple[float, ...]:
    return C_GRID if kind == "logistic" else TREES_GRID


def cv_folds(n: int, blocks: int = CV_BLOCKS) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Expanding time folds: fit on blocks 1..k, score on block k+1 (k = 1..blocks-1)."""
    edges = np.linspace(0, n, blocks + 1).astype(int)
    return [(np.arange(0, edges[k]), np.arange(edges[k], edges[k + 1])) for k in range(1, blocks)]


def choose_param(kind: str, X: np.ndarray, y: np.ndarray) -> Tuple[float, Dict[str, float]]:
    """Setting with the lowest mean validation log loss; ties -> the simpler (earlier in the grid)."""
    from sklearn.metrics import log_loss

    scores: Dict[str, float] = {}
    best, best_loss = None, float("inf")
    for p in grid(kind):
        losses = []
        for tr, va in cv_folds(len(y)):
            model = make_model(kind, p).fit(X[tr], y[tr])
            losses.append(log_loss(y[va], model.predict_proba(X[va])[:, 1], labels=[0, 1]))
        loss = float(np.mean(losses))
        scores[str(p)] = loss
        if loss < best_loss - 1e-12:
            best, best_loss = p, loss
    return best, scores


def random_filter_p(r: np.ndarray, k: int, observed: float, runs: int = RANDOM_FILTERS,
                    seed: int = SEED) -> Optional[float]:
    """Share of random same-size subsets with an average R at least as high (one-sided, +1 smoothing)."""
    n = r.size
    if k <= 0 or n == 0:
        return None
    rng = np.random.default_rng(seed)
    hits = 0
    step = max(1, 8_000_000 // n)
    for s in range(0, runs, step):
        m = min(step, runs - s)
        pick = np.argsort(rng.random((m, n)), axis=1)[:, :k]
        hits += int((r[pick].mean(1) >= observed - 1e-12).sum())
    return (1 + hits) / (runs + 1)


def evaluate(df: pd.DataFrame, kind: str) -> Dict[str, Any]:
    from sklearn.metrics import roc_auc_score

    train = df[df["period"] == "train"]
    test = df[df["period"] == "test"]
    Xtr, ytr = train[FEATURES].to_numpy(float), train["win"].to_numpy(int)
    Xte, yte = test[FEATURES].to_numpy(float), test["win"].to_numpy(int)
    param, cv_scores = choose_param(kind, Xtr, ytr)
    model = make_model(kind, param).fit(Xtr, ytr)
    threshold = float(np.median(model.predict_proba(Xtr)[:, 1]))
    p_test = model.predict_proba(Xte)[:, 1]
    keep = p_test >= threshold
    r = test["r"].to_numpy(float)
    kept, skipped = r[keep], r[~keep]
    p_val = random_filter_p(r, int(keep.sum()), float(kept.mean()) if kept.size else float("nan"))
    out: Dict[str, Any] = {
        "model": kind, "param": param, "cv_log_loss": cv_scores, "threshold": threshold,
        "train_trades": int(len(train)), "train_win_rate": float(ytr.mean()),
        "test_trades": int(len(test)), "test_win_rate": float(yte.mean()),
        "all": mean_ci(r), "kept": mean_ci(kept) if kept.size else None,
        "skipped": mean_ci(skipped) if skipped.size else None,
        "kept_share": float(keep.mean()), "p_value": p_val,
        "test_auc": float(roc_auc_score(yte, p_test)) if len(set(yte)) == 2 else None,
    }
    if kind == "logistic":
        coefs = model[-1].coef_[0]
        out["coefficients"] = dict(sorted(zip(FEATURES, map(float, coefs)), key=lambda kv: -abs(kv[1])))
    return out


# ----------------------------------------------------------------------------- run / report

def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def check_prereg() -> List[str]:
    """Problems that forbid the run (empty = fine)."""
    problems = []
    if _git("rev-parse", "-q", "--verify", f"refs/tags/{PREREG_TAG}").returncode != 0:
        problems.append(f"tag {PREREG_TAG} does not exist")
    elif _git("diff", "--quiet", PREREG_TAG, "--", *PREREG_FILES).returncode != 0:
        problems.append(f"{' / '.join(PREREG_FILES)} differ from tag {PREREG_TAG}")
    for start, _ in CHUNKS:
        p = chunk_path(start)
        if not p.exists():
            problems.append(f"missing {p}")
            continue
        head = json.loads(p.read_text(encoding="utf-8"))
        if not head.get("rules_match_freeze") or head.get("freeze_tag") != FREEZE_TAG:
            problems.append(f"{p.name} was not made with the frozen rules ({FREEZE_TAG})")
    return problems


def build_tables(market: Optional[Dict[str, MarketBars]] = None) -> Dict[str, pd.DataFrame]:
    trades = load_trades()               # development month already left out
    market = market or load_market()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tables = {}
    for key in SETS:
        df = feature_table([t for t in trades if t["variant"] == key], market)
        df.to_csv(OUT_DIR / f"features_{key}.csv", index=False)
        tables[key] = df
    return tables


def report_text(res: Dict[str, Any]) -> str:
    lines = [f"ML FILTER RESULT (pre-registered: docs/ml_filter_prereg.md, tag {PREREG_TAG})",
             f"train {TRAIN[0]} .. {TRAIN[1]}, test {TEST[0]} .. {TEST[1]} (development month left out)",
             "=" * 100]
    for row in res["rows"]:
        a, k, s = row["all"], row["kept"], row["skipped"]
        lines.append(f"{SETS[row['set']]} / {row['model']} (setting {row['param']}, threshold {row['threshold']:.3f})")
        lines.append(f"   train {row['train_trades']} trades, win rate {row['train_win_rate']:.1%}; "
                     f"test {row['test_trades']} trades, win rate {row['test_win_rate']:.1%}, "
                     f"AUC {row['test_auc']:.3f}" if row["test_auc"] is not None else "   AUC n/a")
        lines.append(f"   all test trades : {a['n']:>4} trades, avg R {a['mean']:+.3f} [{a['lo']:+.3f}, {a['hi']:+.3f}]")
        if k:
            lines.append(f"   kept by filter  : {k['n']:>4} trades ({row['kept_share']:.0%}), avg R {k['mean']:+.3f} "
                         f"[{k['lo']:+.3f}, {k['hi']:+.3f}]")
        if s:
            lines.append(f"   skipped         : {s['n']:>4} trades, avg R {s['mean']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]")
        p = row["p_value"]
        lines.append(f"   vs {RANDOM_FILTERS:,} random same-size filters: p = "
                     + (f"{p:.4f}, Holm over 4 tests: {row['p_holm']:.4f}" if p is not None else "n/a (kept nothing)"))
        if "coefficients" in row:
            top = list(row["coefficients"].items())[:8]
            lines.append("   largest logistic coefficients (standardised): "
                         + ", ".join(f"{f} {c:+.2f}" for f, c in top))
        lines.append("-" * 100)
    lines.append(f"PASS RULE: {SETS[PRIMARY[0]]} / {PRIMARY[1]} kept trades beat random filters at p < {PASS_P} "
                 f"and average more than 0R  ->  {'PASS' if res['pass'] else 'FAIL'}")
    return "\n".join(lines)


def run(allow_dirty: bool = False) -> None:
    problems = check_prereg()
    if problems and not allow_dirty:
        raise SystemExit("refusing to run:\n  " + "\n  ".join(problems))
    tables = build_tables()
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        for key, df in tables.items():
            for kind in MODELS:
                rows.append({"set": key, **evaluate(df, kind)})
    for row, ph in zip(rows, holm([r["p_value"] if r["p_value"] is not None else 1.0 for r in rows])):
        row["p_holm"] = ph
    prim = next(r for r in rows if (r["set"], r["model"]) == PRIMARY)
    passed = bool(prim["p_value"] is not None and prim["p_value"] < PASS_P and prim["kept"]["mean"] > 0)
    head = _git("rev-parse", "HEAD").stdout.strip()
    res = {"prereg_tag": PREREG_TAG, "git_head": head, "prereg_problems": problems, "pass": passed, "rows": rows}
    (OUT_DIR / "result.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    (OUT_DIR / "report.txt").write_text(report_text(res) + "\n", encoding="utf-8")
    sizes = ", ".join(f"{SETS[k]}: train {int((d['period'] == 'train').sum())} / test {int((d['period'] == 'test').sum())}"
                      for k, d in tables.items())
    print(f"ML run done, result sealed in {OUT_DIR / 'report.txt'} ({sizes}).")
    print("Open it with: python tools/ml_filter.py report")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("features", "run", "report"))
    ap.add_argument("--allow-dirty", action="store_true", help="run even if the pre-registration check fails")
    args = ap.parse_args()
    if args.command == "features":
        for key, df in build_tables().items():
            gaps = df[FEATURES].isna().sum()
            print(f"{SETS[key]}: {len(df)} trades (train {int((df['period'] == 'train').sum())}, "
                  f"test {int((df['period'] == 'test').sum())}, between {int((df['period'] == 'gap').sum())}); "
                  f"missing values: {dict(gaps[gaps > 0]) or 'none'}")
    elif args.command == "run":
        run(args.allow_dirty)
    else:
        p = OUT_DIR / "report.txt"
        print(p.read_text(encoding="utf-8") if p.exists() else "No sealed result yet: run `run` first.")


if __name__ == "__main__":
    main()
