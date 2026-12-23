# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""The strategy review explained in plain words (reads saved results only, runs no backtest).

    python tools/mentor.py review                              # the whole review
    python tools/mentor.py list                                # every rule, exit and condition with its label
    python tools/mentor.py finding min_grade_A                 # one of them
    python tools/mentor.py finding min_grade_A --examples 2    # plus the latest trades that rule skipped
    add --facts to print the facts, --prompt to print what a language model would receive
    add --model [NAME] to let an online language model write the text: gemini (free tier, Google may use what
        is sent), opus (default, costs money), sonnet, haiku or a full model id. Without it nothing is sent anywhere.

Needs data/oos/strategy_review/review.json, written by tools/strategy_review.py run.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from explain.online_model import DEFAULT_MODEL, connect  # noqa: E402
from explain.writer import ModelUnavailable, user_message  # noqa: E402
from review.cards import CARDS  # noqa: E402
from review.mentor import SYSTEM, MentorSheet, finding_facts, load, review_facts, skipped_examples, write  # noqa: E402
from tools.explain_saved import source_note  # noqa: E402

REVIEW = ROOT / "data" / "oos" / "strategy_review" / "review.json"
EXAMPLE_NOTE = "These are the latest trades the rule skipped. They show what it does, not whether it helps."


def read_review(path: Path = REVIEW) -> Dict[str, Any]:
    if not path.exists():
        raise SystemExit("There is no saved review yet: run tools/strategy_review.py run first")
    return load(path)


def list_text(d: Dict[str, Any]) -> str:
    width = max(len(f["id"]) for f in d["findings"])
    return "\n".join(f"{f['id']:<{width}}  {CARDS[f['id']].title}: {f['label']}" for f in d["findings"])


def example_texts(rule: str, n: int) -> List[str]:
    """The latest skipped trades, always told by the template: they are saved facts, no model is needed."""
    from explain.facts import trade_facts
    from explain.writer import explain
    from tools.oos_run import outcome, stop_was_moved
    from tools.rule_ablation import load_results

    saved = load_results()
    if rule not in saved or "base" not in saved:
        raise SystemExit(f"There are no saved trades with the rule '{rule}' switched off")
    found = skipped_examples(saved["base"], saved[rule], n)
    return [explain(trade_facts(t, outcome(t), stop_was_moved(t))).text for t in found]


def show(sheet: MentorSheet, args: argparse.Namespace) -> None:
    if args.facts:
        print(json.dumps(sheet.to_dict(), ensure_ascii=False, indent=2))
        return
    if args.prompt:
        print(SYSTEM + "\n\n" + user_message(sheet))
        return
    try:
        model = connect(args.model) if args.model else None
    except ModelUnavailable as e:
        raise SystemExit(str(e))
    e = write(sheet, model)
    print(f"{sheet.title}\n\n{e.text}")
    if model:
        print("\n" + source_note(e, model))
        for n, problems in enumerate(e.rejected, 1):
            print(f"  rejected draft {n}: " + "; ".join(problems))


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    for name in ("review", "finding"):
        p = sub.add_parser(name)
        if name == "finding":
            p.add_argument("id", help="as shown by `list`")
            p.add_argument("--examples", type=int, default=0, metavar="N", help="latest trades the rule skipped")
        p.add_argument("--facts", action="store_true")
        p.add_argument("--prompt", action="store_true")
        p.add_argument("--model", nargs="?", const=DEFAULT_MODEL, metavar="NAME")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    d = read_review()
    if args.cmd == "list":
        print(list_text(d))
        return
    if args.cmd == "review":
        show(review_facts(d), args)
        return
    try:
        sheet = finding_facts(d, args.id)
    except ValueError as e:
        raise SystemExit(str(e))
    if args.examples and next(f for f in d["findings"] if f["id"] == args.id)["group"] != "rule":
        raise SystemExit("Examples exist only for rules: they are the trades a rule skipped")
    show(sheet, args)
    if args.facts or args.prompt:
        return
    if not CARDS[args.id].checked:
        print("\n[The description of this rule is a draft that the author of the strategy has not confirmed yet.]")
    if args.examples:
        texts = example_texts(args.id, args.examples)
        print("\nEXAMPLES\n" + (EXAMPLE_NOTE if texts else "The rule skipped no trades."))
        for n, text in enumerate(texts, 1):
            print(f"\n{n}. {text}")


if __name__ == "__main__":
    main()
