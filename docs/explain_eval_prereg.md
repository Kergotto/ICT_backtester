# Who should write the explanations: rules fixed in advance

Written before any text of this comparison exists. The git tag `explain-eval-prereg` marks this
file, `tools/explain_eval.py` and `explain/`; the tool refuses to write texts if any of them differs
from the tag. Nothing below is changed after the first text is written.

## Decision rule

**Use the cheapest writer whose average score is within 0.3 points of the best average, counting
only writers with at most one text that contains a wrong statement.**

Cost order: template (free), Sonnet, Opus. If no writer qualifies, none is chosen and the
instructions are fixed first. Everything else below is reported but does not decide.

## Question

Does a language model explain saved results and trades better than the fixed template, and is the
more expensive model worth its price?

## Writers

- **template**: the fixed sentences in `explain/writer.py`, no model.
- **sonnet**: `claude-sonnet-5-6`, medium effort.
- **opus**: `claude-opus-5-6`, medium effort.

All three get the same facts. Both models get the same instructions, and their drafts pass the same
automatic check. A model has two attempts; if both fail, the reader would see the template, so the
template's text and its score count for that model.

## Items (12)

Chosen by `python tools/explain_eval.py items` with seed 42, not by hand:

- 10 trades from the five-year test (the development month is left out): 4 wins, 3 losses and 3
  exits at a moved stop, at most 2 per variant, no day twice. The trade of 2022-07-20 is excluded
  because the instructions were improved on it.
- 2 results on ES and NQ together: Pure (the mechanical layer) and Grade A/A+ Only.

## Writing

Each writer writes each text once. A finished text is never written again, so no better version can
be picked. A stop for a technical reason (no connection, no credit, spending limit) is not a failed
attempt; the same command continues later.

## Rating

One reader, the author of the strategy, sees the texts of an item in random order without the
writer's name, and answers two questions for each:

1. How well does it help a trader who knows charts but not statistics understand what happened and
   why? 1 (not at all) to 5 (very well).
2. Does it say anything wrong? Yes or no, checked against the facts, which can be shown.

The names stay hidden until every text is rated.

## Also reported

Share of texts that passed the automatic check on the first try, how often a model fell back to the
template, cost, and which model answered (the provider may pass a declined request to another model).

## Limits

- One reader and 12 items: a choice for this project, not a general ranking of models and not a
  test of statistical significance.
- The template always uses the same sentences, so the reader will recognise it. Only the
  comparison between the two models is truly blind.
- The reader wrote the strategy and knows its terms, so a beginner could judge clarity differently.
