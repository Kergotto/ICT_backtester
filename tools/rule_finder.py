# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Search for new, readable rules in the mechanical (Pure) trades, and test whether searching works at all.

    python tools/rule_finder.py check [--markets 1000] [--jobs 6]   # invented trades only
    python tools/rule_finder.py run                                 # saved 5-year trades

Rules: docs/rule_finder_prereg.md (git tag `rule-finder-prereg`), written before the first run. `run` refuses if that
document or the code that decides differs from the tag, and until the ML filter's result has been opened.
Results: data/oos/rule_finder/ (untracked). Nothing here changes the strategy.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")       # `check` already uses one process per core

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from review.conditions import ml_result_opened  # noqa: E402

PREREG_TAG = "rule-finder-prereg"
PREREG_FILES = ("docs/rule_finder_prereg.md", "tools/rule_finder.py", "review/finder.py", "review/entry_facts.py", "review/stats.py")
OUT_DIR = ROOT / "data" / "oos" / "rule_finder"
ML_OPENED = ROOT / "data" / "oos" / "ml_filter" / "OPENED"      # made by hand after that result was opened
PLANTED = (("one", 0.3), ("one", 0.5), ("two", 0.5), ("two", 0.8), ("changing", 0.3), ("changing", 0.5))
CHECK_SHUFFLES, CHECK_SEARCH_SHUFFLES = 1_000, 300


# ----------------------------------------------------------------------------- invented trades

def _invented(job: Tuple[int, str, float]) -> Tuple[bool, bool, bool]:
    from review.finder import search
    from review.invented_market import market

    s = search(market(*job), CHECK_SHUFFLES, CHECK_SEARCH_SHUFFLES, seed=job[0])
    return s.adapting[0].works, s.adapting[1].works, any(f.worth_testing for f in s.found)


def check(markets: int, n_jobs: int) -> None:
    jobs = [(s, "none", 0.0) for s in range(markets)]
    jobs += [(1_000_000 + s, plant, effect) for plant, effect in PLANTED for s in range(markets // 10)]
    count: Dict[Tuple[str, float], Counter] = {}
    with ProcessPoolExecutor(n_jobs) as pool:
        for (_, plant, effect), res in zip(jobs, pool.map(_invented, jobs, chunksize=5)):
            c = count.setdefault((plant, effect), Counter())
            c.update(n=1, all=res[0], recent=res[1], found=res[2], any=any(res))
    for (plant, effect), c in count.items():
        what = "nothing planted" if plant == "none" else f"{plant}, {effect:.1f}R"
        print(f"{what:16} ({c['n']:4} markets): reports anything {c['any'] / c['n']:5.1%} | adapting, all years "
              f"{c['all'] / c['n']:5.1%} | adapting, last 12 months {c['recent'] / c['n']:5.1%} | whole search {c['found'] / c['n']:5.1%}")


# ----------------------------------------------------------------------------- saved trades

def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def check_prereg() -> List[str]:
    if _git("rev-parse", "-q", "--verify", f"refs/tags/{PREREG_TAG}").returncode != 0:
        return [f"tag {PREREG_TAG} does not exist"]
    if _git("diff", "--quiet", PREREG_TAG, "--", *PREREG_FILES).returncode != 0:
        return [f"the rules or the code that decides differ from tag {PREREG_TAG}: {', '.join(PREREG_FILES)}"]
    return []


def rows_with_facts(trades: List[Dict[str, Any]], market: Dict[str, Any]) -> List[Dict[str, Any]]:
    from review.entry_facts import extra_facts
    from tools.ml_filter import feature_table

    rows = feature_table(trades, market).rename(columns={"r": "r_multiple"}).to_dict("records")
    for t in rows:
        own, other = (market[s] for s in (("NQ", "ES") if t["symbol"] == "NQ" else ("ES", "NQ")))
        t.update(extra_facts(t["entry_time"], "LONG" if t["is_long"] else "SHORT", own, other))
    return rows


def run() -> None:
    if not ml_result_opened(ML_OPENED):
        raise SystemExit("The search uses the same facts as the ML filter, whose result is still sealed. Refusing.")
    problems = check_prereg()
    if problems:
        raise SystemExit("Refusing to run: " + "; ".join(problems))
    from review.finder import search, table
    from review.finder_report import finder_data, finder_text
    from tools.ml_filter import load_market
    from tools.oos_run import load_trades

    s = search(table(rows_with_facts([t for t in load_trades() if t["variant"] == "pure"], load_market())))
    text = finder_text(s)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "rules.txt").write_text(text + "\n", encoding="utf-8")
    (OUT_DIR / "rules.json").write_text(json.dumps(finder_data(s), indent=1), encoding="utf-8")
    print(text)


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check")
    c.add_argument("--markets", type=int, default=1000)
    c.add_argument("--jobs", type=int, default=6)
    sub.add_parser("run")
    a = p.parse_args(argv)
    if a.command == "check":
        check(a.markets, a.jobs)
    else:
        run()


if __name__ == "__main__":
    main()
