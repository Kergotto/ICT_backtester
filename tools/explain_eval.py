# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Blind comparison of the writers of explanations: Opus, Sonnet, Google's free model and the template.

    python tools/explain_eval.py items                  # the 12 items, chosen by a fixed rule (free)
    python tools/explain_eval.py write --budget 1.00    # let the models write (costs money)
    python tools/explain_eval.py rate                   # rate the texts without seeing who wrote them
    python tools/explain_eval.py report                 # who wrote what, and the result of the rule

The rules are in docs/explain_eval_prereg.md. `write` refuses to start unless that file, this file
and explain/ are identical to the git tag. Every step can be stopped and continued.
"""

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from explain.facts import FactSheet, trade_facts
from explain.online_model import DECLINED, connect
from explain.writer import explain
from tools.explain_saved import result_sheet
from tools.oos_run import OUT_DIR, load_trades, outcome, stop_was_moved

EVAL_DIR = OUT_DIR / "explain_eval"
TAG = "explain-eval-prereg"
TAG_FILES = ("explain", "tools/explain_eval.py", "docs/explain_eval_prereg.md")

SEED = 42
QUOTAS = {"W": 4, "L": 3, "BE": 3}
MAX_PER_VARIANT = 2
SEEN_DATES = {"2022-07-20"}             # the trade the instructions were improved on
RESULTS = ("pure", "grade_a_only")      # ES+NQ

WRITERS = ("template", "gemini", "sonnet", "opus")  # cheapest first
FREE = ("template", "gemini")                       # never held back by the spending limit
MARGIN = 0.3                                        # score points
MAX_WRONG = 1                                       # texts with a wrong statement
RESERVE = 0.10                                      # dollars kept free before each new text


def pick_trades(trades: Sequence[Dict[str, Any]], outcome_of: Callable = outcome) -> List[Dict[str, Any]]:
    """10 out-of-sample trades: fixed seed, fixed mix of outcomes, no day twice."""
    pool = sorted(trades, key=lambda t: (t["variant"], t["entry_time"], t["symbol"]))
    random.Random(SEED).shuffle(pool)
    left, per_variant, days, out = dict(QUOTAS), {}, set(SEEN_DATES), []
    for t in pool:
        o, day = outcome_of(t), t["entry_time"][:10]
        if left[o] and day not in days and per_variant.get(t["variant"], 0) < MAX_PER_VARIANT:
            left[o] -= 1
            days.add(day)
            per_variant[t["variant"]] = per_variant.get(t["variant"], 0) + 1
            out.append(t)
    if any(left.values()):
        raise SystemExit(f"not enough saved trades for the fixed mix (missing: {left})")
    return sorted(out, key=lambda t: t["entry_time"])


def sheets() -> List[FactSheet]:
    picked = pick_trades(load_trades())
    return ([trade_facts(t, outcome(t), stop_was_moved(t)) for t in picked]
            + [result_sheet(v, "ES+NQ") for v in RESULTS])


def tag_problems() -> List[str]:
    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)

    if git("rev-parse", "-q", "--verify", f"refs/tags/{TAG}").returncode != 0:
        return [f"tag {TAG} does not exist yet"]
    if git("diff", "--quiet", TAG, "--", *TAG_FILES).returncode != 0:
        return [f"the rules or the code differ from tag {TAG}"]
    return []


def _load(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _save(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def write_texts(items: Sequence[FactSheet], path: Path, budget: float,
                make_model: Callable[[str], Any] = connect) -> str:
    """One text per item and writer. A text that exists is never written again. Returns why it stopped."""
    data = _load(path)
    for sheet in items:
        entry = data.setdefault(sheet.title, {"facts": sheet.to_dict()["facts"], "texts": {}})
        for writer in WRITERS:
            if writer in entry["texts"]:
                continue
            if writer == "template":
                e, cost, answered = explain(sheet), 0.0, []
            else:
                spent = sum(t["cost"] for x in data.values() for t in x["texts"].values())
                if writer not in FREE and spent + RESERVE > budget:
                    return f"stopped: ${spent:.2f} spent, the limit is ${budget:.2f}"
                model = make_model(writer)
                e = explain(sheet, model)
                if e.unavailable and e.unavailable != DECLINED:
                    return f"stopped: {e.unavailable}"
                cost, answered = model.cost, [c["model"] for c in model.calls]
                if cost is None:
                    return "stopped: the cost of the last text is unknown"
            entry["texts"][writer] = {"text": e.text, "source": e.source, "rejected": e.rejected,
                                      "cost": cost, "answered_by": answered}
            _save(path, data)
        if "order" not in entry:            # truly random and not shown anywhere before the report
            different = sorted({t["text"] for t in entry["texts"].values()})
            entry["order"] = random.SystemRandom().sample(different, len(different))
            _save(path, data)
    return ""


def complete(data: Dict[str, Any], items: Sequence[str]) -> bool:
    return all(set(data.get(x, {}).get("texts", {})) == set(WRITERS) for x in items)


def rate_texts(data: Dict[str, Any], path: Path, ask: Callable[[str], str] = input,
               show: Callable[[str], None] = print) -> bool:
    """Ask for a score and a wrong-statement mark per text. False if the reader stopped early."""
    ratings = _load(path)

    def answer(question: str, allowed: str, facts: str) -> Optional[str]:
        while True:
            a = ask(question).strip().lower()
            if a == "q":
                return None
            if a == "f":
                show(facts)
            elif a and a in allowed.split():
                return a

    for n, (title, entry) in enumerate(data.items(), 1):
        done = ratings.setdefault(title, {})
        facts = "\n".join(f"  {f['meaning']}: {f['text']}" for f in entry["facts"])
        for k, text in enumerate(entry["order"]):
            if str(k) in done:
                continue
            show(f"\n{'=' * 78}\nItem {n} of {len(data)}: {title}\nText {'ABCD'[k]}\n\n{text}\n")
            score = answer("Helps a trader understand what happened and why, 1 (no) to 5 (very well) "
                           "[f = facts, q = stop]: ", "1 2 3 4 5", facts)
            wrong = score and answer("Does it say anything wrong? y / n [f = facts, q = stop]: ", "y n", facts)
            if not wrong:
                return False
            done[str(k)] = {"score": int(score), "wrong": wrong == "y"}
            _save(path, ratings)
    return True


def summarize(data: Dict[str, Any], ratings: Dict[str, Any]) -> Dict[str, Any]:
    """Scores per writer, and the writer chosen by the rule fixed in advance."""
    rows: Dict[str, Any] = {}
    for w in WRITERS:
        texts = [(title, entry["texts"][w], entry["order"]) for title, entry in data.items()]
        marks = [ratings[title][str(order.index(t["text"]))] for title, t, order in texts]
        rows[w] = {
            "avg_score": sum(m["score"] for m in marks) / len(marks),
            "scores": [m["score"] for m in marks],
            "wrong": sum(m["wrong"] for m in marks),
            "first_try": sum(t["source"] == "model" and not t["rejected"] for _, t, _ in texts),
            "fell_back": sum(w != "template" and t["source"] == "template" for _, t, _ in texts),
            "cost": sum(t["cost"] for _, t, _ in texts),
            "answered_by": sorted({m for _, t, _ in texts for m in t["answered_by"]}),
        }
    able = [w for w in WRITERS if rows[w]["wrong"] <= MAX_WRONG]
    best = max((rows[w]["avg_score"] for w in able), default=None)
    chosen = next((w for w in able if rows[w]["avg_score"] >= best - MARGIN - 1e-9), None)
    return {"writers": rows, "chosen": chosen}


def report_text(s: Dict[str, Any], n: int) -> str:
    lines = [f"{'writer':<10}{'avg score':>10}{'wrong':>7}{'first try':>11}{'fell back':>11}{'cost':>9}"]
    for w, r in s["writers"].items():
        first = "-" if w == "template" else f"{r['first_try']}/{n}"
        lines.append(f"{w:<10}{r['avg_score']:>10.2f}{r['wrong']:>7}{first:>11}{r['fell_back']:>11}{r['cost']:>9.3f}")
    lines += [f"  {w} answered by: {', '.join(r['answered_by'])}" for w, r in s["writers"].items() if r["answered_by"]]
    lines.append(f"\nChosen by the rule: {s['chosen'] or 'none, every writer made too many wrong statements'}")
    lines.append(f"One reader and {n} items: a choice for this project, not a general ranking of models.")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("items")
    w = sub.add_parser("write")
    w.add_argument("--budget", type=float, required=True, help="most US dollars to spend in total")
    sub.add_parser("rate")
    sub.add_parser("report")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    texts, ratings = EVAL_DIR / "texts.json", EVAL_DIR / "ratings.json"

    if args.cmd in ("items", "write"):
        items = sheets()
        if args.cmd == "items":
            for n, s in enumerate(items, 1):
                print(f"{n:>2}. {s.title}" + (f" [{s.facts['outcome'].text}]" if s.kind == "trade" else ""))
            return
        problems = tag_problems()
        if problems:
            raise SystemExit("not started: " + "; ".join(problems))
        why = write_texts(items, texts, args.budget)
        data = _load(texts)
        spent = sum(t["cost"] for x in data.values() for t in x["texts"].values())
        print(why or "all texts are written; next: python tools/explain_eval.py rate")
        print(f"spent so far: about ${spent:.2f}")
        return

    data = _load(texts)
    if not data or not complete(data, list(data)) or len(data) != sum(QUOTAS.values()) + len(RESULTS):
        raise SystemExit("not every text is written yet: python tools/explain_eval.py write --budget 1.00")
    if args.cmd == "rate":
        done = rate_texts(data, ratings)
        print("\nAll texts are rated; next: python tools/explain_eval.py report" if done
              else "\nSaved. Run the same command to continue.")
        return
    marks = _load(ratings)
    if any(len(marks.get(title, {})) < len(entry["order"]) for title, entry in data.items()):
        raise SystemExit("not every text is rated yet, so the writers stay hidden: python tools/explain_eval.py rate")
    result = summarize(data, marks)
    _save(EVAL_DIR / "report.json", result)
    print(report_text(result, len(data)))


if __name__ == "__main__":
    main()
