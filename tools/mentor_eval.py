# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Blind comparison of the writers of the strategy review: the template, Google's free model, Sonnet, Opus.

    python tools/mentor_eval.py items                  # the 5 items, chosen by a fixed rule (free)
    python tools/mentor_eval.py write --budget 1.00    # let the models write (costs money)
    python tools/mentor_eval.py rate                   # rate the texts without seeing who wrote them
    python tools/mentor_eval.py report                 # who wrote what, and the result of the rule

The rules are in docs/mentor_eval_prereg.md. `write` refuses to start unless that file and the code that
makes the texts are identical to the git tag. Every step can be stopped and continued.
"""

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from explain.online_model import DECLINED, connect  # noqa: E402
from review.invented import invented_review  # noqa: E402
from review.mentor import MentorSheet, finding_facts, highlights, review_facts, tempting, write  # noqa: E402
from review.report import review_data  # noqa: E402
from tools.mentor import read_review  # noqa: E402

EVAL_DIR = ROOT / "data" / "oos" / "mentor_eval"
TAG = "mentor-eval-prereg"
TAG_FILES = ("explain", "review", "tools/mentor.py", "tools/mentor_eval.py", "docs/mentor_eval_prereg.md")

WRITERS = ("template", "gemini", "sonnet", "opus")  # cheapest first
FREE = ("template", "gemini")                       # never held back by the spending limit
MARGIN = 0.3                                        # score points
MAX_BAD = 1                                         # texts that say something wrong or sound too certain
RESERVE = 0.15                                      # dollars kept free before each new text

FIRST_SEED = 2026
PLANTED = 0.4                                       # R per trade
QUESTIONS = (
    ("score", "Would this help you improve the strategy, 1 (no) to 5 (very much)", "1 2 3 4 5"),
    ("wrong", "Does it say anything wrong? y / n", "y n"),
    ("too_sure", "Does it sound more certain than the evidence? y / n", "y n"),
)


def invented() -> Dict[str, Any]:
    """An invented review with a planted weakness: the first seed that leads to a next test."""
    for seed in range(FIRST_SEED, FIRST_SEED + 100):
        d = json.loads(json.dumps(review_data(invented_review(seed, ("min_grade_A", PLANTED), ("planned_rr", PLANTED)))))
        if d["next_test"]:
            return d
    raise SystemExit("no invented review leads to a next test")


def items(d: Dict[str, Any]) -> List[Tuple[str, MentorSheet]]:
    """The saved review, the finding it talks about, the one easiest to misread, and the invented review with its next test."""
    closest, trap, other = highlights(d), tempting(d), invented()
    if not closest or not trap:
        raise SystemExit("the saved review has no finding to compare the writers on")
    return [("Your review", review_facts(d)),
            ("Your review, one rule", finding_facts(d, closest[0]["id"])),
            ("Your review, another rule", finding_facts(d, trap["id"])),
            ("INVENTED example (not your trades), the review", review_facts(other)),
            ("INVENTED example (not your trades), one finding", finding_facts(other, other["next_test"]["id"]))]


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


def write_texts(todo: List[Tuple[str, MentorSheet]], path: Path, budget: float,
                make_model: Callable[[str], Any] = connect) -> str:
    """One text per item and writer. A text that exists is never written again. Returns why it stopped."""
    data = _load(path)
    for title, sheet in todo:
        facts = sheet.to_dict()["facts"]
        entry = data.setdefault(title, {"facts": facts, "texts": {}})
        if entry["facts"] != facts:
            return f"stopped: the facts of '{title}' changed since the first texts were written"
        for writer in WRITERS:
            if writer in entry["texts"]:
                continue
            cost, answered = 0.0, []
            if writer == "template":
                e = write(sheet)
            else:
                spent = sum(t["cost"] for x in data.values() for t in x["texts"].values())
                if writer not in FREE and spent + RESERVE > budget:
                    return f"stopped: ${spent:.2f} spent, the limit is ${budget:.2f}"
                model = make_model(writer)
                e = write(sheet, model)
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


def complete(data: Dict[str, Any]) -> bool:
    return len(data) == 5 and all(set(x["texts"]) == set(WRITERS) and "order" in x for x in data.values())


def rate_texts(data: Dict[str, Any], path: Path, ask: Callable[[str], str] = input,
               show: Callable[[str], None] = print) -> bool:
    """Ask the questions for every text. False if the reader stopped early."""
    ratings = _load(path)
    for n, (title, entry) in enumerate(data.items(), 1):
        done = ratings.setdefault(title, {})
        facts = "\n".join(f"  {f['meaning']}: {f['text']}" for f in entry["facts"])
        for k, text in enumerate(entry["order"]):
            if str(k) in done:
                continue
            show(f"\n{'=' * 78}\nItem {n} of {len(data)}: {title}\nText {'ABCD'[k]}\n\n{text}\n")
            marks: Dict[str, Any] = {}
            for key, question, allowed in QUESTIONS:
                a = ""
                while a not in allowed.split():
                    a = ask(f"{question} [f = facts, q = stop]: ").strip().lower()
                    if a == "q":
                        return False
                    if a == "f":
                        show(facts)
                marks[key] = int(a) if key == "score" else a == "y"
            done[str(k)] = marks
            _save(path, ratings)
    return True


def rated(data: Dict[str, Any], ratings: Dict[str, Any]) -> bool:
    return all(str(k) in ratings.get(title, {}) for title, x in data.items() for k in range(len(x["order"])))


def summarize(data: Dict[str, Any], ratings: Dict[str, Any]) -> Dict[str, Any]:
    """Scores per writer, and the writer chosen by the rule fixed in advance."""
    rows: Dict[str, Any] = {}
    for w in WRITERS:
        texts = [x["texts"][w] for x in data.values()]
        marks = [ratings[title][str(x["order"].index(x["texts"][w]["text"]))] for title, x in data.items()]
        rows[w] = {
            "avg_score": sum(m["score"] for m in marks) / len(marks),
            "scores": [m["score"] for m in marks],
            "wrong": sum(m["wrong"] for m in marks),
            "too_sure": sum(m["too_sure"] for m in marks),
            "bad": sum(m["wrong"] or m["too_sure"] for m in marks),
            "first_try": sum(t["source"] == "model" and not t["rejected"] for t in texts),
            "fell_back": sum(w != "template" and t["source"] == "template" for t in texts),
            "cost": sum(t["cost"] for t in texts),
            "answered_by": sorted({m for t in texts for m in t["answered_by"]}),
        }
    able = [w for w in WRITERS if rows[w]["bad"] <= MAX_BAD]
    best = max((rows[w]["avg_score"] for w in able), default=0.0)
    chosen = next((w for w in able if rows[w]["avg_score"] >= best - MARGIN - 1e-9), None)
    return {"writers": rows, "chosen": chosen}


def report_text(s: Dict[str, Any], n: int) -> str:
    lines = [f"{'writer':<10}{'avg score':>10}{'wrong':>7}{'too sure':>10}{'first try':>11}{'fell back':>11}{'cost':>9}"]
    for w, r in s["writers"].items():
        first = "-" if w == "template" else f"{r['first_try']}/{n}"
        lines.append(f"{w:<10}{r['avg_score']:>10.2f}{r['wrong']:>7}{r['too_sure']:>10}{first:>11}{r['fell_back']:>11}{r['cost']:>9.3f}")
    lines += [f"  {w} answered by: {', '.join(r['answered_by'])}" for w, r in s["writers"].items() if r["answered_by"]]
    lines.append(f"\nChosen by the rule: {s['chosen'] or 'none, every writer made too many bad texts'}")
    lines.append(f"One reader and {n} items: a choice for this project, not a general ranking of models.")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("items")
    w = sub.add_parser("write")
    w.add_argument("--budget", type=float, required=True, help="most US dollars to spend in total")
    sub.add_parser("rate")
    sub.add_parser("report")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    texts, marks = EVAL_DIR / "texts.json", EVAL_DIR / "ratings.json"
    if args.cmd == "items":
        for title, sheet in items(read_review()):
            print(f"{title}: {sheet.title}")
        return
    if args.cmd == "write":
        problems = tag_problems()
        if problems:
            raise SystemExit("Refusing to write: " + "; ".join(problems))
        stopped = write_texts(items(read_review()), texts, args.budget)
        print(stopped or "All texts are written. Next: python tools/mentor_eval.py rate")
        return
    data = _load(texts)
    if not complete(data):
        raise SystemExit("The texts are not finished: run `write` first")
    if args.cmd == "rate":
        print("Done. Next: python tools/mentor_eval.py report" if rate_texts(data, marks)
              else "Stopped. Run `rate` again to continue.")
        return
    ratings = _load(marks)
    if not rated(data, ratings):
        raise SystemExit("Not every text is rated yet: run `rate` first")
    s = summarize(data, ratings)
    text = report_text(s, len(data))
    _save(EVAL_DIR / "report.json", s)
    (EVAL_DIR / "report.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
