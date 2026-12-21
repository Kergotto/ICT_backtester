# ML filter: pre-registration

Written and committed before any result of this test exists. The git tag `ml-prereg` marks this
text and the code that runs it; `tools/ml_filter.py run` refuses to start if either differs from
the tag. Nothing below is changed after the run. A new idea becomes a new, separately
registered test on data it has not seen.

## Pass / fail rule (one line)

**PASS only if the Pure trades the logistic filter keeps in the untouched test period
(2024-10-01 to 2026-11-06) beat 10,000 random filters of the same size at p < 0.05 and
average more than 0R.**

Everything else in this document is reported, but only this line decides pass or fail.

## Question

Can facts known at the moment of entry tell good trades from bad ones? The 5-year test of the
frozen rules found no statistically significant edge on average. This test asks whether a
subset of the trades, chosen in advance by a model, has one.

## Data

- Trades: the saved out-of-sample trades of the frozen rules (`v1.3-frozen`, identical trade for
  trade to `v1.1-frozen`), 2022-03-14 to 2026-11-06. The development month (entries
  2026-09-29 to 2026-10-30) is left out completely.
- Primary set: **Pure** (Layer 1, mechanical rules, 1,789 trades), the largest sample.
  Secondary set: **Exp (Fixed SL)** (Layers 1 and 2, 539 trades).
- Split by time, never shuffled:
  - train: entries 2022-03-14 to 2024-09-30;
  - test: entries 2024-10-01 to 2026-11-06, used once.
- Label: a trade is a win if its R is above 0 (R as the engine computes it: slippage in,
  commission out).

## Features (all known at entry)

From the trade's own plan, as the strategy logged it at entry:

- index (NQ = 1, ES = 0), direction (long = 1)
- grade (B = 0, A = 1, A/A+ = 2, A+ = 3) and the grader's score
- target tier and planned R:R of the final target
- setup type: SMT reversal, 1m counter-BOS only, 5m FVG retrace, 5m EQ retrace, other
- liquidity already taken before entry (LOW = 0, MEDIUM = 1, HIGH = 2)
- liquidity swept in the trade's favour (sell-side for a long, buy-side for a short) and against it
- SMT in the trade's direction, SMT against it
- fair value gaps in the trade's direction and against it (counts)
- number of partial targets in the plan

From 1-minute bars strictly before the entry bar (the entry bar itself is not used):

- typical first-hour range: median 09:30-10:30 range of the previous 60 sessions; used as the
  unit for the values below, and itself as a volatility level in basis points of price
- stop size in typical ranges
- move from the 09:30 open to the last close before entry, in the trade's direction
- range traded since 09:30
- overnight gap: 09:30 open minus the previous session's close, in the trade's direction
- 20-session trend: previous session close minus the close 20 sessions earlier, in the trade's
  direction
- distance below the highest high since the data start (November 2021)
- minutes from 09:30 to entry
- weekday (Monday to Friday)

Ratios use the typical first-hour range so that values mean the same in 2022 and in 2026.

## Models

1. **Logistic regression** (primary): L2 penalty, standardised features. The penalty
   strength C is chosen from {0.01, 0.03, 0.1, 0.3, 1.0}.
2. **Gradient boosting** (comparison only): scikit-learn `HistGradientBoostingClassifier`,
   depth 3, learning rate 0.05, at least 40 trades per leaf, random state 42. The number of
   trees is chosen from {50, 100, 200}.

Each setting is chosen inside the training period only, by time-ordered cross-validation:
the training trades, in time order, are cut into 6 equal blocks, and for k = 1 to 5 the
model is fitted on blocks 1 to k and scored on block k+1. Lowest mean log loss wins; ties go
to the simpler setting (smaller C, fewer trees).

## Decision rule

The final model is fitted on the whole training period. A trade is taken if its predicted
probability of a win is at least the **median prediction over the training trades**. This
threshold is fixed on the training period and never moved.

## Test (run once)

On the test period, for each set (Pure, Exp) and each model:

- every test trade vs the trades the filter keeps vs the ones it skips: count and average R
  with a 95% confidence interval;
- **random filters**: 10,000 random subsets of the test trades with the same number of trades
  as the filter keeps (seed 42). p = (1 + random subsets with an average R at least as high)
  / 10,001;
- test AUC (how well the predicted probability ranks wins above losses; 0.5 = no skill);
- Holm correction over the 4 tests (2 sets x 2 models), reported next to the raw p-values;
- the logistic model's coefficients (which facts pushed the probability up or down).

## Limits, stated before the run

- About 1,000 training trades and, so far, no edge on average: the honest expectation is "no
  reliable filter". That is a valid result.
- The test years are not perfectly fresh. The yearly results of the 5-year run (good 2026 for
  the experience layer, bad 2023) were seen before this design. The features were listed
  on 2026-12-19 (`docs/project_plan.md` section 9.2), before any ML result, but after those
  yearly results. The only fully clean check is data after 2026-11-07. If it is bought, the
  frozen model runs on it once, as an additional check.
- R excludes commission, as in the 5-year test.
