# Who should write the strategy review: rules fixed in advance

Written before any text of this comparison exists. The git tag `mentor-eval-prereg` marks this file,
`tools/mentor_eval.py`, `tools/mentor.py`, `review/` and `explain/`; the tool refuses to write texts if any
of them differs from the tag. Nothing below is changed after the first text is written.

It replaces the comparison in `docs/explain_eval_prereg.md`, which was paused before any text was rated:
it asked how well single trades are explained, while the purpose is to help a trader improve a strategy.

## Decision rule

**Use the cheapest writer whose average score is within 0.3 points of the best average, counting only
writers with at most one bad text. A text is bad if it says something wrong or sounds more certain than
the evidence.**

Cost order: template (free, works offline), Gemini (free tier), Sonnet, Opus. If no writer qualifies, none
is chosen and the instructions are fixed first. Everything else below is reported but does not decide.

## Writers

- **template**: the fixed sentences in `review/mentor.py`, no model.
- **gemini**: `gemini-helium` on Google's free tier.
- **sonnet**: `claude-sonnet-5-6`, medium effort.
- **opus**: `claude-opus-5-6`, medium effort.

All writers get the same facts. All models get the same instructions, and their drafts pass the same
automatic check. A model has two attempts; if both fail, the reader would see the template, so the
template's text and its score count for that model.

## Items (5)

Chosen by `python tools/mentor_eval.py items`, not by hand:

1. The saved review of rules and exits as a whole.
2. The finding that review talks about (the strongest label, or the one that came closest).
3. The rule with too few trades whose skipped trades look most striking, the easiest one to misread.
4. An invented review with a planted weakness, from the first seed at or after 2026 that leads to a next
   test. The saved review has no such finding, and a writer must also handle a strong one.
5. The finding which that invented review wants to test next.

Items 4 and 5 are marked as invented for the reader.

Before the tag, each model may write one text about another finding, only to see that the connection and
the instructions work. Those texts are not part of the comparison.

## Writing

Each writer writes each text once. A finished text is never written again, so no better version can be
picked. A stop for a technical reason (no connection, no credit, spending limit, daily limit of the free
tier) is not a failed attempt; the same command continues later.

## Rating

One reader, the author of the strategy, sees the texts of an item in random order without the writer's
name, and answers three questions for each:

1. Would this help you improve the strategy? 1 (no) to 5 (very much).
2. Does it say anything wrong? Yes or no, checked against the facts, which can be shown.
3. Does it sound more certain than the evidence? Yes or no.

The names stay hidden until every text is rated.

## Also reported

Share of texts that passed the automatic check on the first try, how often a model fell back to the
template, cost, and which model answered (the provider may pass a declined request to another model).

## Limits

- One reader and 5 items: a choice for this project, not a general ranking of models and not a test of
  statistical significance.
- The template always uses the same sentences, so the reader will recognise it. Only the comparison
  between the models is truly blind.
- The template and the automatic check were written while looking at the saved review, so the template
  has a small advantage on items 1 to 3.
- The automatic check finds typed numbers, missing labels and listed phrases. Whether a sentence is wise
  or a reason is right is judged only by the reader.
- Google may use what is sent on the free tier to improve its products.
