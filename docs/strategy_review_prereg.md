# Strategy review: rules written before the first run

Written and committed before the review was run on saved trades. The git tag `strategy-review-prereg`
marks this text and the code that decides; `tools/strategy_review.py run` refuses if any of these differs
from the tag: this document, `tools/strategy_review.py`, `review/stats.py`, `review/findings.py`,
`review/conditions.py`. The wording of the report (`review/report.py`) and the rule descriptions
(`review/cards.py`) may still be improved: they hold no thresholds and decide nothing.

## Question

Which parts of the strategy hold up, which look weak, what changed in the last 12 months, and which single
thing should be tested next? Code finds and judges. A language model may later explain the result, but it
cannot change a label or suggest anything except the test chosen here.

## Data

Saved out-of-sample trades of the frozen rules, entries 2022-03-14 to 2026-11-06, ES and NQ together. The
development month (2026-09-29 to 2026-10-30) is left out. R includes slippage, not commission.

## What is compared (30 findings, fixed list)

- **Rules (17).** Exp (Fixed SL) with every rule on, against the same variant with one Layer 2 rule off
  (`tools/rule_ablation.py`).
- **Ways to exit (3).** Single TP1, Vol-Scaled and Grade A/A+ Only (trailing stop), each against Exp (Fixed SL).
- **Market conditions (10).** Pure (Layer 1) trades split in two groups by one fact known at entry:

| Condition | Split |
|---|---|
| index | NQ / ES |
| direction | long / short |
| model | SMT reversal / continuation |
| trend | trade with / against the last 20 sessions |
| volatility | typical first-hour range, high / low |
| distance to the highest price in the data | near / far |
| overnight gap | in the trade's direction / against it |
| liquidity already taken | HIGH / not HIGH |
| entry time | before 10:05 / from 10:05 New York time |
| planned reward to risk | high / low |

Volatility, distance and planned reward to risk are cut at the median of the same index's trades on
**earlier days** (at least 60 of them), so no trade helps to choose its own group. Trades without a known
fact or median are left out. The facts are those of `tools/ml_filter.py`, read from bars before the entry
bar. The same splits of Exp (Fixed SL), with the same cut points, are printed as a check without a label.

Each finding also has a **change over time**: the difference since 2025-11-07 (the last 12 months of the
data) minus the difference before.

**Order of the runs.** Rules and exits first. The conditions use the same facts as the pre-registered ML
filter, whose result has not been opened yet, so they run only after it is opened.

## How a difference is measured

Difference of average R between the two groups, first minus second. The unit is the **whole trading day**
(ES and NQ move together): each day's influence on the difference is added up before the standard error is
computed, so trades that are the same in both versions cancel out. Intervals are 95%, p-values two-sided
(normal approximation).

## Labels

- **too few trades**: fewer than 60 trades to compare. For a condition: the smaller group. For a rule or an
  exit: trades that exist, or end differently, in only one of the two versions. For a change over time: the
  smaller of the two periods.
- **supported**: p x 60 < 0.05, and the difference has the same direction as the whole period in at least 4
  of the 5 calendar years. For a change over time the year condition does not apply. 60 = 30 findings + 30
  changes, counted in full from the first run, so a label cannot change when the conditions are added.
- **worth testing**: p < 0.05, but not supported.
- **no clear effect**: the rest. This does not mean there is none; the report prints the smallest effect the
  data could have shown.

With 30 findings and no real effect, one or two would still look interesting by luck (30 x 5% = 1.5); the
report says so every time.

## The next test

Chosen by code: the strongest label first, then the most trades to compare; findings on the whole period
come before changes over time. The report states how many years of new data a one-sided 5% test would need for
an 80% chance to confirm it, if the true effect is as large as measured. That is a lower bound, because an
effect picked from a list is usually overestimated.

The review never says that a rule should be switched off, and nothing in the strategy changes because of
it. Everything found here stays an idea until it passes one test, written down in advance, on trades nobody
has looked at (after 2026-11-06, or years before the data used here).

## Known before this was written

- Every variant's five-year result, by year and by index: no statistically significant edge was found. Average R:
  Exp (Fixed SL) -0.049, Single TP1 -0.029, Vol-Scaled -0.065, Grade A/A+ Only -0.070, Pure +0.006.
- The rule-by-rule table of total R by year. No rule was statistically significant. The best-looking one was the TP1
  distance rule (+8.4R, 4 of 5 years, 44 removed trades averaging -0.25R), which has too few trades for a
  label here. The most negative was the Grade A requirement (-32.7R; the removed trades averaged +0.11R).
- The walk-forward result: no statistically significant difference from the frozen numbers was found.

So the rules and exits part is a stricter reading of data already seen, not a new test. The labels, the
intervals and the changes over time were not known. Expected result: few or no "supported" findings.

## Check on invented trades (done before this was tagged)

`python tools/strategy_review.py check`: 1,000 invented reviews of the same size with no real effect
anywhere, then 100 for each planted effect.

- At least one false "supported" in 3.7% of the reviews (limit set in advance: 5%).
- "Worth testing" by luck: 1.3 findings per review.

| Planted effect | Rule that removes 230 better trades: supported / worth testing | Condition, two halves: supported / worth testing |
|---|---|---|
| 0.2R per trade | 2% / 34% | 25% / 52% |
| 0.3R | 17% / 55% | 76% / 24% |
| 0.4R | 45% / 47% | 100% / 0% |
| 0.6R | 97% / 3% | 100% / 0% |

The first version corrected each family of 30 separately and gave 6% on 400 invented reviews, above the
limit, so the correction was widened to all 60 tests before any saved trade was used.
