# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Rules a draft must pass before a reader sees it.

What this can prove: every figure comes from the engine, the required facts are present, and no
listed phrase is used. What it cannot prove: that a reason given in words is right. That part is
limited by the instructions in writer.py and has to be judged by a person.
"""

import re
from typing import List, Sequence

from explain.facts import FactSheet

PLACEHOLDER = re.compile(r"\{([A-Za-z0-9_]+)\}")
MAX_SENTENCES = 14
MAX_PARAGRAPHS = 4
MAX_PER_PARAGRAPH = 5
Draft = Sequence[Sequence[str]]         # paragraphs of sentences

_NUMBER_WORDS = re.compile(
    r"\b(two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|"
    r"eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundreds?|thousands?|millions?|"
    r"thirds|a third of|one[- ]third|half|halved|twice|doubled?|tripled?|quarter|per ?cent)\b", re.I)

BANNED = [
    (re.compile(r"\b(will|going to|guarantee[sd]?|next (day|week|month|year|trade|time)|tomorrow)\b", re.I),
     "predicts the future"),
    (re.compile(r"\b(should|must|ought to|recommend(ed|s)?|advise[sd]?|consider (buying|selling|trading))\b", re.I),
     "gives advice"),
    (re.compile(r"\b(no|zero|without( any| an)?) edge\b|\b(does not|doesn't|do not|don't) work\b|\bworthless\b", re.I),
     "claims there is no edge; a test can only fail to find one"),
    (re.compile(r"\b(proves?|proven|proof)\b", re.I), "claims proof"),
    (re.compile(r"\blive trad(e|es|ing)\b", re.I), "calls a simulation live trading"),
]

_POSITIVE = re.compile(r"\b(made|earned|gain(ed|s)?|profit(able|s)?|positive|above zero)\b", re.I)
_NEGATIVE = re.compile(r"\b(lost|loses?|losing|loss(es)?|negative|below zero)\b", re.I)
_NEGATION = re.compile(r"\b(not|no|never|nor|neither|without)\b|n't", re.I)


def check(draft: Draft, sheet: FactSheet) -> List[str]:
    """Problems found in the draft (empty = it may be shown)."""
    sentences = [x for paragraph in draft for x in paragraph]
    if not sentences:
        return ["the draft is empty"]
    issues: List[str] = []
    if len(sentences) > MAX_SENTENCES:
        issues.append(f"{len(sentences)} sentences, at most {MAX_SENTENCES} allowed")
    if len(draft) > MAX_PARAGRAPHS:
        issues.append(f"{len(draft)} paragraphs, at most {MAX_PARAGRAPHS} allowed")
    for i, paragraph in enumerate(draft, 1):
        if len(paragraph) > MAX_PER_PARAGRAPH:
            issues.append(f"paragraph {i}: {len(paragraph)} sentences, at most {MAX_PER_PARAGRAPH} allowed")
    used = set()
    for i, sentence in enumerate(sentences, 1):
        ids = PLACEHOLDER.findall(sentence)
        used.update(ids)
        for unknown in sorted({x for x in ids if x not in sheet.facts}):
            issues.append(f"sentence {i}: unknown fact {{{unknown}}}")
        words = PLACEHOLDER.sub(" ", sentence)
        if "{" in words or "}" in words:
            issues.append(f"sentence {i}: broken placeholder")
        if any(c.isnumeric() for c in words) or "%" in words:
            issues.append(f"sentence {i}: a number was typed instead of using a fact")
        m = _NUMBER_WORDS.search(words)
        if m:
            issues.append(f"sentence {i}: the quantity '{m.group(0)}' was typed instead of using a fact")
        for pattern, why in BANNED:
            m = pattern.search(words)
            if m:
                issues.append(f"sentence {i}: '{m.group(0)}' {why}")
        signs = {sheet.facts[x].sign for x in ids if x in sheet.facts and sheet.facts[x].sign}
        if len(signs) == 1 and not _NEGATION.search(words):
            wrong = (_POSITIVE if signs == {-1} else _NEGATIVE).search(words)
            right = (_NEGATIVE if signs == {-1} else _POSITIVE).search(words)
            if wrong and not right:
                issues.append(f"sentence {i}: '{wrong.group(0)}' contradicts the sign of the result")
    for missing in [x for x in sheet.required if x not in used]:
        issues.append(f"required fact {{{missing}}} is missing")
    return issues


def fill(draft: Draft, sheet: FactSheet) -> str:
    """Put the engine's values into a checked draft."""
    def show(sentence: str) -> str:
        text = PLACEHOLDER.sub(lambda m: sheet.facts[m.group(1)].text, sentence).strip()
        return text[:1].upper() + text[1:]

    return "\n\n".join(" ".join(show(x) for x in paragraph) for paragraph in draft)
