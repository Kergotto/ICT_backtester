# Search for new rules: written before the first run

Written and committed before the search was run on saved trades. The git tag `rule-finder-prereg` marks this
text and the code that decides; `tools/rule_finder.py run` refuses if any of these differs from the tag: this
document, `tools/rule_finder.py`, `review/finder.py`, `review/entry_facts.py`, `review/stats.py`. The wording
of the report (`review/finder_report.py`) may still be improved: it holds no thresholds and decides nothing.

## Question

Can short, readable rules that the trader did not write be learned from past trades, and does learning them again
every year improve the next year? The trader's own rules are the guide: they show which kinds of facts matter.

## Data

Saved out-of-sample trades of the mechanical variant (Pure), the one with the most trades: entries 2022-03-14 to
2026-11-06, ES and NQ together, development month (2026-09-29 to 2026-10-30) left out. R includes slippage, not
commission.

**Order of the runs.** The facts are close to those of the pre-registered ML filter, whose result has not been
opened yet. The search refuses to run until it has been.

## What a rule looks like

"Skip the trade when A", or "skip the trade when A and B". A and B are about different facts. Rules only skip
trades; they never add one and never change a stop or a target. A trade whose fact is not known is kept.

There are 23 facts, all known before the entry bar:

- numbers, used as "low" (lower third) or "high" (upper third): `typical_range_bp` (usual first-hour range),
  `stop_in_typical` (stop size against it), `move_since_open`, `last_30m_move`, `range_since_open`,
  `other_index_move` (move of the other index since the open), `overnight_gap`, `trend_20` (20 sessions),
  `below_high` (distance to the highest price in the data), `minutes_from_open`, `planned_rr`;
- yes or no: `is_nq`, `is_long`, `setup_smt_reversal_model`, `liq_high` and `liq_low` (liquidity already taken),
  `sweep_with`, `sweep_against`, `smt_with`, `smt_against`, `prev_day_with` and `prev_day_against` (yesterday's
  low or high already taken, seen from the trade), `news_today` (scheduled high-impact news; speeches that can be
  added on the day itself do not count).

Moves, gap and trend are measured in the trade's direction. The thirds are taken from the trades the rule is
learned from, separately for ES and NQ. The strategy's own grade and the weekday are left out: the grade already
mixes several of these facts, and no trading idea stands behind the weekday.

## How a rule is chosen

Every rule of one or two conditions is tried (about 1,000). A rule can be chosen if, in the learning trades:

- it skips at least 60 trades, and at most half of them;
- the skipped trades did worse than the others by at least 2 standard errors (whole trading days as the unit);
- they did worse in at least two thirds of the learning periods (calendar years; two halves when only 12 months
  are used);
- if it has two conditions, it beats each of them alone by at least 0.5 standard errors.

The strongest one is taken.

## Test 1 and 2: does adapting work?

Before each of the test years 2024, 2025 and 2026, one rule is learned from earlier trades only and applied to
that year. If no rule qualifies, all trades are kept. This is done twice:

1. learning from all earlier trades;
2. learning only from the last 365 days before the test year, because the newest market may matter most.

Measured: average R of the kept trades minus average R of all trades, test years joined. Luck check: 10,000 shuffles
of the test years' results. Whole days are swapped, only within the same year and between days with the same trades
(for example one ES and one NQ), so good and bad years stay in place. p = share of shuffles in which the same
kept trades do at least as well (one-sided).

## Test 3: the best rules in all the data

The same choice on all trades, up to three rules, one after another. Luck check: the results are shuffled in the
same way in 1,000 shuffles, and each time the best of all rules is taken. p = share of shuffles whose best rule
is at least as strong. This corrects for the number of rules tried.

## Readings, fixed now

- All three tests are corrected together: p x 3 < 0.05 is needed.
- Test 1 or 2 passes: "adapting this way helped by more than luck explains", and the rule learned the same way from
  the newest trades is **worth testing**.
- Test 3: a rule that passes is **worth testing**; the others are "not better than luck".
- Nothing passes: "no statistically significant improvement was found". This does not mean that no such rule
  exists; the table below shows what the search can and cannot see.
- A rule is never called proven or supported. It first has to pass one test, written down in advance, on trades nobody
  has used: after 2026-11-06, or years before this data. The trader also looks at it on charts.
- The report also shows how each yearly rule did in the later years, without a label.
- Nothing in the strategy changes because of this search, and the settings are not changed after seeing the result.

## Known before this was written

The five-year results by variant, year and index, the rule-by-rule table, the walk-forward and the first part of the
strategy review (rules and exits): no statistically significant edge or difference was found in any of them. Some of
the facts had been looked at in part: results of ES and NQ separately (NQ slightly positive, ES negative), a rough
look at volatility by quarter (no clean link), the planned reward to risk through the walk-forward's limits, high
liquidity taken and SMT through the rules that use them, and news days in the tables `main.py` prints for short
runs. The other facts had not been compared with results, and the ML filter's result was still sealed.

## Check on invented trades (done before this was tagged)

`python tools/rule_finder.py check`: 1,000 invented sets of 1,789 trades with no link between facts and results, then 100
for each planted weakness. "One" is a single bad condition in all years, "two" a pair of conditions, "changing" one bad
condition until the end of 2024 and a different one since. The size is how much worse the planted trades are, in R.

| Planted | Sets | Reports anything | Test 1: all earlier trades | Test 2: last 365 days | Test 3: all data |
|---|---|---|---|---|---|
| nothing | 1,000 | 4.2% | 1.6% | 1.4% | 1.6% |
| one, 0.3R | 100 | 56% | 39% | 12% | 45% |
| one, 0.5R | 100 | 100% | 95% | 61% | 100% |
| two, 0.5R | 100 | 38% | 22% | 6% | 30% |
| two, 0.8R | 100 | 97% | 79% | 26% | 96% |
| changing, 0.3R | 100 | 18% | 4% | 6% | 11% |
| changing, 0.5R | 100 | 74% | 29% | 42% | 59% |

With nothing planted, something is reported in 4.2% of the sets (95% interval about 3.0% to 5.6%; the aim is at most 5%).
A single weakness of 0.5R is nearly always reported; one of 0.3R only about half the time, and a small one that changes
over the years is usually missed. Learning from the last 365 days does better than learning from all earlier trades
only where the weakness changed. The table counts any report, not whether the reported rule is the planted one.

The number of rules learned per year (one, not three) was chosen on other invented trades, before this check: with
three, the weaker extra rules added noise, and planted weaknesses were confirmed less often.
