# Walk-forward test: pre-registration

Written and committed before the full run. The git tag `walk-forward-prereg` marks this text and
the code that runs it; `tools/walk_forward.py` refuses to do the full run or print the report if
any of these files differs from the tag: this document, `tools/walk_forward.py`,
`tools/oos_run.py`, `tools/oos_random_test.py`, `tools/oos_stats.py`. Nothing below is changed
after the run. The design was agreed with the thesis supervisor on 2026-12-22; the paired
comparison (below) was added at the supervisor's request, also before the run.

## How the result is read (fixed in advance)

For each of the two variants, on the joined test years 2024, 2025 and 2026:

1. **Better than random entries** only if the average R is above 0 and the Holm-adjusted p-value
   against matched random entries is below 0.05. Otherwise: "no statistically significant edge
   was found".
2. **Re-choosing the numbers helps** only if the whole 95% interval of the paired difference
   (walk-forward minus frozen numbers) is above 0. If the whole interval is below 0, it hurts.
   Otherwise: "no statistically significant difference was found".

## Question

If three numbers of the strategy had been re-chosen once a year using only the years before,
would the next, unseen year have done better than with the frozen numbers, and better than
matched random entries?

## What is tuned

Numbers only, never logic. The rules are frozen at tag `v1.3-frozen`, and every run checks that
the rule code matches it. Three values each; the middle one is the frozen value.

| Number | Values | Meaning |
|---|---|---|
| `min_rr` | 1.40 / 1.65 / 1.90 | lowest planned reward-to-risk of the final target |
| `max_rr` | 3.00 / 3.85 / 4.50 | highest planned reward-to-risk of the final target |
| `min_tp1_rr` | 0.60 / 0.80 / 1.00 | lowest R of the first partial target (Layer 2 only) |

These are existing numeric settings of the trade plan. They were not chosen from the
rule-by-rule table of the 5-year run. They do not change the entry signal, but a setup with no
target inside the allowed range is skipped, so they affect the choice of trades as well as the
exits. No large effect is expected from them.

## Variants

- **Pure** (Layer 1, mechanical rules): 9 sets; it does not use `min_tp1_rr`.
- **Exp (Fixed SL)** (Layers 1 and 2): 27 sets. Layer 2 never accepts a final target below 1.65R,
  so `min_rr` 1.40 is expected to act like 1.65 there; the report lists sets with identical trades.

Each variant is tuned on its own.

## Windows

Anchored at the start of the data. The development month (entries 2026-09-29 to 2026-10-30) is
left out of every window.

| Numbers chosen on | Tested on |
|---|---|
| 2022-03-14 to 2023-12-31 | 2024 |
| 2022-03-14 to 2024-12-31 | 2025 |
| 2022-03-14 to 2025-12-31 | 2026-01-01 to 2026-11-06 |

Anchored rather than rolling, because Exp (Fixed SL) has only about 75 to 140 trades a year.

## Choice rule

The set with the highest average R on the training window, among sets with at least 60 trades.
A tie goes to the set closest to the frozen one (fewest grid steps), then to grid order. If no
set has 60 trades, the frozen set is used. No manual step.

## What is reported (test years only)

Trades of the three test years are joined, ES and NQ together, per variant:

- number of trades, average and total R; 95% interval of the average R (normal approximation
  and percentile bootstrap, 10,000 resamples, seed 42);
- the same for the frozen numbers on the same years;
- **paired difference, walk-forward minus frozen.** A pair is everything both versions did on
  the same index and the same New York trading day (each version takes at most one trade per
  index per day). A day traded by only one version stays in as a pair with one empty side, so
  skipped setups count. The pairs are resampled with replacement 10,000 times (seed 42); each
  time the difference of the two average R values is computed; the 2.5th and 97.5th percentiles
  are the 95% interval. Years in which the chosen set is the frozen set add identical pairs,
  which is correct: there the choice made no difference.
  As a robustness check only, the same with whole trading days (ES and NQ together) as the
  unit. The number of identical, changed and one-sided pairs is reported too;
- matched random entries, with the method of the 5-year test (10,000 runs, seed 42): same index,
  number of trades, stops and targets in points; random day of the test years, random minute of
  the entry window, random direction. One-sided p;
- Holm correction over 8 tests: the 6 ES+NQ tests already done in the 5-year run plus these 2;
- smallest effect the test can detect with 80% power, at alpha 0.05 and at 0.05 / 8;
- how often the chosen set changed between windows. If it jumps around, the numbers are noise.

Training results are used only to choose. They are saved with the run for checking, but are not
printed by the report and are not presented as a result.

## Holdout

The numbers chosen on all of 2022 to 2026 are the ones for a possible single run on data after
2026-11-07. That would be an additional check, not the main result.

## What was already known when this was written

- The results of the frozen numbers for every year, including the three test years, from the
  5-year run (no statistically significant edge). So the test years are unseen for the choice
  rule, but not for the author of the design.
- A technical check with the frozen set only: it reproduces the 5-year run trade for trade
  (Pure 1,789 trades, Exp (Fixed SL) 539).
- No other parameter set has been run.

R counts slippage but not commission, as in the 5-year test.
