# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Explain a saved result or a saved trade in plain language (reads data/oos/ only, runs no backtest).

    python tools/explain_saved.py result --variant pure                     # ES+NQ, 5-year test
    python tools/explain_saved.py result --variant exp_fixed_sl --symbol NQ
    python tools/explain_saved.py trade --variant grade_a_only --date 2022-07-20
    add --facts to print the fact sheet, --prompt to print what a language model would receive
    add --model to let an online language model write the text (costs money, needs an API key or sign-in);
        --model sonnet picks another one: opus (default), sonnet, fable, haiku or a full model id;
        --model gemini is Google's free model (needs a free Google key in GEMINI_API_KEY)
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from explain.facts import FactSheet, result_facts, trade_facts
from explain.online_model import DEFAULT_MODEL, connect
from explain.writer import SYSTEM, Explanation, ModelUnavailable, explain, user_message
from tools.oos_run import OUT_DIR, load_trades, outcome, stop_was_moved


def result_sheet(variant: str, symbol: str) -> FactSheet:
    path = OUT_DIR / "stats.json"
    if not path.exists():
        raise SystemExit("data/oos/stats.json is missing: run tools/oos_stats.py first")
    stats = json.loads(path.read_text(encoding="utf-8"))
    rows = [r for r in stats["rows"] if r["variant"] == variant and r["symbol"] == symbol]
    if not rows:
        known = sorted({r["variant"] for r in stats["rows"]})
        raise SystemExit(f"no saved result for {variant} on {symbol}. Variants: {', '.join(known)}")
    trades = [t for t in load_trades() if t["variant"] == variant and symbol in (t["symbol"], "ES+NQ")]
    return result_facts(rows[0], trades, stats)


def trade_sheets(variant: str, date: str, symbol: str) -> list:
    found = [t for t in load_trades(include_calibration=True)
             if t["variant"] == variant and t["entry_time"][:10] == date and symbol in (t["symbol"], "ES+NQ")]
    if not found:
        raise SystemExit(f"no saved {variant} trade on {date} ({symbol})")
    return [trade_facts(t, outcome(t), stop_was_moved(t)) for t in found]


def source_note(e: Explanation, model: Any) -> str:
    """One line on who wrote the text and what it cost."""
    if e.source == "model":
        who = f"written by {model.calls[-1]['model']}"
    elif e.unavailable:
        who = f"written by the template, because the model could not be used: {e.unavailable}"
    else:
        who = "written by the template, because every draft of the model broke a rule"
    cost = "unknown" if model.cost is None else f"about ${model.cost:.3f}"
    return f"[{who}; drafts rejected: {len(e.rejected)}; cost: {cost}]"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("result", "trade"):
        p = sub.add_parser(name)
        p.add_argument("--variant", required=True)
        p.add_argument("--symbol", choices=("ES", "NQ", "ES+NQ"), default="ES+NQ")
        if name == "trade":
            p.add_argument("--date", required=True, help="entry day, YYYY-MM-DD (New York)")
        p.add_argument("--facts", action="store_true")
        p.add_argument("--prompt", action="store_true")
        p.add_argument("--model", nargs="?", const=DEFAULT_MODEL, metavar="NAME")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sheets = [result_sheet(args.variant, args.symbol)] if args.cmd == "result" \
        else trade_sheets(args.variant, args.date, args.symbol)
    for sheet in sheets:
        if args.facts:
            print(json.dumps(sheet.to_dict(), ensure_ascii=False, indent=2))
        elif args.prompt:
            print(SYSTEM + "\n\n" + user_message(sheet))
        else:
            try:
                model = connect(args.model) if args.model else None
            except ModelUnavailable as e:
                raise SystemExit(str(e))
            e = explain(sheet, model)
            print(f"{sheet.title}\n\n{e.text}\n")
            if model:
                print(source_note(e, model))
                for n, problems in enumerate(e.rejected, 1):
                    print(f"  rejected draft {n}: " + "; ".join(problems))


if __name__ == "__main__":
    main()
