# Walk-forward tables with commission and whole days

What `tools/walk_forward_tables.py` calculates, written down before the full tool was run. It
reads the saved trades of the pre-registered walk-forward test (tag `walk-forward-prereg`) and
runs no backtest. The chosen numbers, the rules and the registered readings do not change. The
tables were asked for by the supervisor on 2026-12-24, after the registered result was known.

## What differs from the registered report

1. **Commission is inside R**, for the strategy and for the random entries. Commission of a trade
   in R = commission in dollars / dollars at risk at the first stop. A random entry has the stop
   distance and the size of the real trade it replaces, so it pays the same share of R. The
   difference between the two, and so the p-value, cannot change because of this.
2. **The unit is the whole trading day**, ES and NQ together, for every interval. 10,000 resamples
   of days, seed 42, 2.5th and 97.5th percentiles.
3. **The smallest detectable effect** uses the error of the average calculated from whole days, at
   alpha 0.05 and 0.05 / 8, one-sided, power 80%.
4. **An extra random test with shared days.** The registered test draws the ES day and the NQ day
   independently. Pure often trades both on one day, so its random spread may be too narrow. In
   the extra test each real trading day is replaced by one random day of the test years, no day
   twice in a run; an ES and an NQ trade of the same real day stay on the same random day, and one
   coin flips both directions, so trades that went the same way still do. The minute stays random
   for each trade. 10,000 runs, seed 42, one-sided p.

## What is shown

- Main table: walk-forward and frozen numbers, test years 2024 to 2026 joined, ES and NQ together:
  trades, days, average and total R, interval, average of the random entries, registered p and its
  Holm value, p with shared days, smallest detectable effect, daily Sharpe, largest drawdown.
- Paired difference walk-forward minus frozen, whole days as pairs.
- The same average and interval by year and by index, with the average of random entries on days of
  the same year (2,000 runs, independent days, average only, no p-value).
- The chosen set in every window, whether it sits at the edge of the grid, and the set the same
  rule would have picked with commission inside R. That last one is information only: nothing is
  chosen again.

- Added after the first full run (wording only, no other number changes): the largest drawdown is given in dollars, as a
  share of two accounts added together (one per index, as in the 5-year table) and as a share of one account.

- Added after the results were known: `tools/walk_forward_chart.py` draws the saved shared-day random runs as a histogram with
  the strategy's average as a line. It is a picture of the shared-day check, so the share of runs at least as good as the
  strategy is that p-value and not the registered one. Bars are 0.01R wide and the strategy's average is an edge between bars.

- Added on 2026-12-29, after the results were known: `tools/shared_day_test.py` repeats the shared-day test for the six
  versions of the 5-year run (ES and NQ together, 2022 to 2026 without the calibration month, 10,000 runs, seed 42), because
  the supervisor asked for updated p-values with Holm's correction. Holm is applied to the same eight tests as before (six
  5-year tests and two walk-forward tests), once with the registered and once with the shared-day p-values. The numbers were
  first calculated with a script the same day; the tool uses the same seeds and must give the same numbers. The two versions
  with a moving stop are compared with random trades whose stop never moves, as in the registered test.

## How it is read (fixed in advance)

- The registered p-value and the registered readings stay the result. The shared-day p-value is a
  check outside the registered plan and is always shown beside the registered one, whatever it is.
- By year and by index: description only. No p-value is given and no year or index is picked out.

## Limitations to state with the tables

- `min_rr` 1.90 and `max_rr` 4.50 are at the edge of the grid. The grid is not widened after the
  result was seen.
- The training windows overlap (each contains the one before), so a stable choice is weak evidence.
- The test years 2024 to 2026 were already part of the 5-year test of the frozen numbers.

## Already known when this was written

Average R with commission, the whole-day intervals, the paired difference and the smallest
detectable effect were calculated once with a script on 2026-12-24 (Pure +0.015R [-0.103, +0.134],
0.150R; Exp (Fixed SL) +0.025R [-0.132, +0.188], 0.202R). Results by year and index were known
without commission. Not known: the shared-day test, the random averages by year and index, and the
choice with commission inside R.
