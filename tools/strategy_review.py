# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Strategy review: which rules, exits and market conditions hold up, what changed, what to test next.

    python tools/strategy_review.py check [--reviews 1000] [--jobs 4]   # invented trades only
    python tools/strategy_review.py run                                 # rules and exits, saved 5-year trades
    python tools/strategy_review.py run --conditions                    # also the market conditions

Rules: docs/strategy_review_prereg.md (git tag `strategy-review-prereg`), written before the first run.
`run` refuses if that document or the code that decides differs from the tag, or if the saved trades do
not belong together. `--conditions` refuses until the ML filter's result has been opened.
Results: data/oos/strategy_review/ (untracked). Nothing here changes the strategy.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from review import conditions as cond  # noqa: E402
from review.findings import SUPPORTED, WORTH_TESTING, Comparison, review  # noqa: E402
from review.stats import Trades, difference  # noqa: E402

PREREG_TAG = "strategy-review-prereg"
PREREG_FILES = ("docs/strategy_review_prereg.md", "tools/strategy_review.py", "review/stats.py", "review/findings.py",
                "review/conditions.py")
OUT_DIR = ROOT / "data" / "oos" / "strategy_review"
ML_OPENED = ROOT / "data" / "oos" / "ml_filter" / "OPENED"      # made by hand after that result was opened
FIRST_DAY, LAST_DAY = "2022-03-14", "2026-11-06"
BASE = "exp_fixed_sl"
EXITS = ("exp_single_tp", "exp_vol_scaled", "grade_a_only")

PLANTED = (0.2, 0.3, 0.4, 0.6)             # planted effects, R per trade
PLANTED_RULE, PLANTED_CONDITION, PLANTED_FACT = "min_grade_A", "high_or_low_planned_rr", "planned_rr"


# ----------------------------------------------------------------------------- invented trades

def _invented(job: Tuple[int, float]) -> Tuple[bool, bool, int, str, str]:
    from review.invented import invented_review

    seed, effect = job
    r = invented_review(seed, (PLANTED_RULE, effect) if effect else None, (PLANTED_FACT, effect) if effect else None)
    labels = {f.id: f.label for f in r.findings}
    return (bool(r.with_label(SUPPORTED)), bool(r.with_label(SUPPORTED, change=True)), len(r.with_label(WORTH_TESTING)),
            labels[PLANTED_RULE], labels[PLANTED_CONDITION])


def check(reviews: int, n_jobs: int) -> None:
    with ProcessPoolExecutor(n_jobs) as pool:
        res = list(pool.map(_invented, [(s, 0.0) for s in range(reviews)], chunksize=10))
        false = sum(a or b for a, b, *_ in res)
        print(f"No weakness, {reviews} invented reviews: false 'supported' in {false / reviews:.1%} (limit 5%); "
              f"findings {sum(x[0] for x in res) / reviews:.1%}, changes {sum(x[1] for x in res) / reviews:.1%}; "
              f"'worth testing' per review {sum(x[2] for x in res) / reviews:.2f}", flush=True)
        for effect in PLANTED:
            res = list(pool.map(_invented, [(1_000_000 + s, effect) for s in range(reviews // 10)], chunksize=5))
            for what, i in (("rule", 3), ("condition", 4)):
                print(f"Planted {effect:.1f}R, {what}: " + ", ".join(f"{k} {v / len(res):.0%}" for k, v in
                                                                    Counter(x[i] for x in res).most_common()), flush=True)


# ----------------------------------------------------------------------------- saved trades

def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def check_prereg() -> List[str]:
    if _git("rev-parse", "-q", "--verify", f"refs/tags/{PREREG_TAG}").returncode != 0:
        return [f"tag {PREREG_TAG} does not exist"]
    if _git("diff", "--quiet", PREREG_TAG, "--", *PREREG_FILES).returncode != 0:
        return [f"the rules or the code that decides differ from tag {PREREG_TAG}: {', '.join(PREREG_FILES)}"]
    return []


def _outcomes(trades: Trades) -> List[Tuple[str, str, float]]:
    return sorted((t["symbol"], t["entry_time"], round(t["r_multiple"], 9)) for t in trades)


def data_problems(rules: Dict[str, Any], variants: Dict[str, Any], chunks: int, expected_chunks: int) -> List[str]:
    from tools.rule_ablation import ABLATIONS

    out = []
    if chunks != expected_chunks:
        out.append(f"rule-by-rule files: {chunks} of {expected_chunks} yearly chunks")
    missing = [a[0] for a in ABLATIONS if a[0] not in rules] + [v for v in (BASE, "pure", *EXITS) if v not in variants]
    if missing:
        out.append("no saved trades for: " + ", ".join(missing))
    elif _outcomes(rules["base"]) != _outcomes(variants[BASE]):
        out.append("the rule-by-rule base differs from the 5-year run of the same variant")
    return out


def saved_comparisons(rules: Dict[str, Trades], variants: Dict[str, Trades]) -> List[Comparison]:
    """Rule: on (first group) against off. Exit: the other way (first group) against the fixed stop with partials."""
    base = rules["base"]
    return ([Comparison(k, "rule", base, v) for k, v in rules.items() if k != "base"]
            + [Comparison(k, "exit", variants[k], variants[BASE]) for k in EXITS])


def run(with_conditions: bool, allow_dirty: bool = False) -> None:
    from review.report import review_data, review_text
    from tools.oos_run import CHUNKS, load_trades
    from tools.rule_ablation import chunk_path, load_results

    if with_conditions and not cond.ml_result_opened(ML_OPENED):
        raise SystemExit("The market conditions use the same facts as the ML filter, whose result is still sealed. Refusing.")
    problems = check_prereg()
    rules = load_results()
    variants: Dict[str, Any] = {}
    for t in load_trades():
        variants.setdefault(t["variant"], []).append(t)
    data = data_problems(rules, variants, sum(chunk_path(s).exists() for s, _ in CHUNKS), len(CHUNKS))
    if data or (problems and not allow_dirty):
        raise SystemExit("Refusing to run: " + "; ".join(data + problems))

    parts = saved_comparisons(rules, variants)
    exp_check: List[Dict[str, Any]] = []
    if with_conditions:
        from tools.ml_filter import feature_table, load_market

        market = load_market()
        rows = {k: feature_table(variants[k], market).rename(columns={"r": "r_multiple"}).to_dict("records")
                for k in ("pure", BASE)}
        parts += cond.comparisons(rows["pure"])
        exp_check = [{"id": c.id, "n_a": len(c.a), "n_b": len(c.b), "difference": difference(c.a, c.b)}
                     for c in cond.comparisons(rows[BASE], cut_from=rows["pure"])]
    r = review(parts, FIRST_DAY, LAST_DAY)
    text = review_text(r, exp_check)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "review.txt").write_text(text + "\n", encoding="utf-8")
    (OUT_DIR / "review.json").write_text(json.dumps(review_data(r, exp_check), indent=1), encoding="utf-8")
    print(text)


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check")
    c.add_argument("--reviews", type=int, default=1000)
    c.add_argument("--jobs", type=int, default=4)
    r = sub.add_parser("run")
    r.add_argument("--conditions", action="store_true")
    a = p.parse_args(argv)
    if a.command == "check":
        check(a.reviews, a.jobs)
    else:
        run(a.conditions)


if __name__ == "__main__":
    main()
