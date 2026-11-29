# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

An event-driven, zero-lookahead backtesting engine that translates discretionary ICT (Inner Circle Trader) price-action concepts into deterministic, stateless Python, tested on 1-minute back-adjusted Databento data for CME ES and NQ futures. It is a Computer Science bachelor's thesis project (AGPL-3.0, © 2026 Kyrylo Homberh) and a public open-source research tool — explicitly **not** a live trading bot and not an AI that guesses trades from screenshots.

The central empirical question is whether formal ICT setups show a statistical edge over random entries at identical risk. `main.py` answers it by running the strategy against Buy-and-Hold and seeded Random Entry baselines over identical bars with real commissions and slippage.

`Readme.md` holds the authoritative 5-stage academic roadmap. Stages 1–2 (engine, primitives, metrics, baselines, trader-experience layer, audit log) are complete. Stages 3–5 (parameterization into config files, walk-forward optimization, ML optimizer, LLM explanation layer, association rule mining) are open.

## Commands

Windows project with a local venv. Call the venv interpreter directly:

```bash
.venv/Scripts/python.exe main.py                                    # full suite: ablation table + audit log
.venv/Scripts/python.exe -m pytest tests/ -q                        # unit suite (38 tests, ~1s)
.venv/Scripts/python.exe -m pytest tests/test_smt.py -q             # one module
.venv/Scripts/python.exe -m pytest tests/test_smt.py::test_bullish_smt -q  # one test
```

Console output contains emoji. On Windows, prefix with `PYTHONIOENCODING=utf-8 PYTHONUTF8=1` when redirecting or piping, or the run dies with `UnicodeEncodeError`.

### Regression verification — run after ANY logic edit

```bash
.venv/Scripts/python.exe tests/verify_baseline.py --use-cache --focus-only  # day-to-day gate
.venv/Scripts/python.exe tests/verify_baseline.py --use-cache               # full snapshot diff
```

`--use-cache` reuses the on-disk domain cache (~8s); omit it to force a cold rebuild.

`--focus-only` is the gate to use while Non-Focus dates are still being audited. It matches trades by NY entry **date** rather than array index, so adding or removing a non-focus trade cannot cascade index-mismatch diffs into it. It splits diffs into **critical** (trades + `focus_window_summaries`) and **drift** (rejected-setup diagnostic prose, which is reported but does not fail the gate), and fails loudly as `FOCUS GATE VACUOUS` rather than falsely passing if it ends up comparing nothing.

**Do not run `--record` unless explicitly asked.** The golden snapshot (`tests/golden_baseline_snapshot.json`) reports ~2503 diffs *by design*: it predates the intentional removal of the broken Oct 05 / Oct 07 non-focus trades, which shifted trade array indices and cascaded diffs across every variant. It is re-recorded only once the remaining Non-Focus dates are audited.

### Audit workflow knobs in `main.py`

`BACKTEST_START_DATE` / `BACKTEST_END_DATE` bound the run. `AUDIT_MODE` selects which per-trade audit log prints: `"FOCUS"` (the 9 locked dates), `"NON_FOCUS"` (dates under review, including their `NO TRADE` + `Why Not Taken` diagnostics), or `"ALL"`. `RUN_ABLATION_COMPARISON` toggles the side-by-side layer variants.

## Non-negotiable invariants

Violating any of these invalidates the project's results. They are harder than style rules.

**1. Strict zero lookahead.** No future bars, no unclosed HTF candles, no post-entry knowledge. The boundary is `BarContext` in `engine/event_bus.py`: the engine precomputes all domain primitives up front, then hands the strategy a closed-candle-only snapshot per 1-minute bar. Strategy code must read market state exclusively from `ctx`, never from the source DataFrames.

**2. Zero regression on the 9 locked Focus Dates.** Every entry, exit, SL, TP, partial, trailing step, PnL and tracked SMT on these dates is verified 1-to-1 against TradingView Replay and a real trading journal:

```
2026-10-01  2026-10-02  2026-10-06  2026-10-08  2026-10-13
2026-10-14  2026-10-16  2026-10-21  2026-10-26
```

No fix for any other date may alter them. `2026-10-16` is a verified NO TRADE on both indices. Confirm with `--focus-only` after every logic edit.

**3. No curve-fitting.** Never hardcode a date, timestamp, or one-off patch to suppress a bad trade. Every new filter must be a principled, generalizable market-structure rule, justified against chart evidence.

### Load-bearing constants (verified; do not "simplify")

- `engine/event_bus.py` — `tp_only_confirm_lag = pd.Timedelta(minutes=tf_min * 3 - 1)` (44m for 15m, never 29m); 15m pullback-bounce pools inspect `k+1`/`k+2`, so this lag is what keeps them leak-free.
- `engine/event_bus.py` — the 15m SSL bounce guard `(c_15[k_15] < o_15[k_15] or l_15[k_15] < o_15[k_15 - 1])` prevents phantom SSL pools on rising green bars. The BSL bounce detector is deliberately *not* symmetric.
- `engine/event_bus.py` — `is_valid_eq_hl` requires `p.touches >= 2` **and** an opposing swing between creation and last touch; this is what separates a genuine `EQUAL_HL_15MIN` from a plain `15MIN_POOL`.
- `strategies/experience.py` — `prio >= 3` targets are capped at `Grade B`, which is what lets `Grade A/A+ Only` log full Grade B rejection reasons while `Allow Grade B` still trades them.
- `strategies/trailing_stops.py` — `min_cluster_swings = 1 if already_trailed_after_tp1 else 2`. The pre-TP1 requirement of 2 swept swings prevents premature single-pivot trails; the post-TP1 relaxation to 1 (plus `prior_swing_start = pos.entry_time` on SHORT) preserves verified trail parity.
- `main.py` / `strategies/experience.py` — cross-index arbitration runs at `tie_window_minutes=0`: the strictly earlier entry wins, and the leader score only breaks exact same-bar ties.
- `strategies/experience.py` — `check_dual_index_5m_alignment()`: a Model 1 (5m continuation) entry needs BOTH ES and NQ 5m aligned with the trade. Exempt: `SMT_REVERSAL_MODEL`, and a directional SMT that (1) formed at/after the 5m desync (`ctx.trend_5m_desync_since`, computed in the engine from closed 5m bars) and (2) was confirmed by an MSS on the traded index (`confirmation_asset` on SMT events). SMTs that predate the desync (e.g. pre-market 1h/4h) only strengthen bias; they never unlock an entry. It runs last in the filter chain on purpose so earlier, audited rejection reasons keep their wording. Toggle: `ExperienceConfig.enable_dual_index_5m_alignment`.
- `strategies/experience.py` — homerun path (closest Priority-1 target ≥ 3R): TP2 must be ≥ 0.44R beyond TP1 (user-set so Oct 9's 15m highs 7845.25 / 7847.75 both qualify).
- `strategies/experience.py` — single-TP path: when no HTF / opening-range partial exists, unbroken 15m pools become partials (TP1 ≥ `min_tp1_rr`, TP2 ≥ TP1 + 0.44R, each ≥ 0.50R short of FullTP). HTF partials always outrank 15m liquidity.
- `strategies/experience.py` — `evaluate_no_retrace_smt_quality()`: a `1M_COUNTER_BOS_ONLY` entry (no proper retracement) is an exception and is capped at Grade B unless an intraday SMT (formed today ≥ 09:30) raided session / 1h / 4h liquidity or a 15m level formed before 09:30. It annotates only setups not already graded B, so audited Grade B wording is untouched. The liquidity tier comes from `_annotate_smt_swept_liquidity()` in the engine (`swept_liq_tier` / `swept_liq_time`, looked up on the *sweeping* index). Toggle: `enable_no_retrace_smt_quality`.
- `domain/fvg.py` — `find_fvg_continuation_break()`: an FVG is spent once a candle of its own timeframe closes beyond a swing (canonical 2-candle) formed at/after the FVG's creation candle. Only candles closed strictly before the current bar count, because the trigger bar's own break is the entry confirmation, not a prior continuation. Toggle: `enable_fvg_continuation_invalidation` (off in `pure_strategy()`, which keeps Pure-variant Focus labels intact).
- `engine/event_bus.py` — a HTF pool at a price whose earlier pool was already taken before the new swing formed is kept, as **target-only** and non-exhaustion (`revived_after_taken`). It must never feed sweep/exhaustion accounting or suppress later candidates, or Focus "Liq Exhaustion" lines change. `_drop_redundant_revived_pools()` removes a revived pool when an untaken pool from the same candle already covers that level (keeps the Oct 16 NQ diagnostic at 30085.75).
- `engine/event_bus.py` — the 15m bounce detectors accept an equal high/low on the next candle (double top/bottom).
- `strategies/trailing_stops.py` — last-leg anchor: while the SL is still on the losing side of entry, if the last pullback leg raided ≥ `LAST_LEG_MIN_SWEPT_SWINGS` (2) *resting* swings (formed between the origin extreme and the interim peak/trough, i.e. before the pullback began), the SL goes just beyond the last leg instead of the origin extreme. It is not distance-based: Oct 02 NQ 10:16 (staircase pullback, no resting lows → origin low) vs Oct 09 ES 10:34 (10:33 raided the 10:20–10:22 shelf → under 7837.75). It never locks profit by itself, so Oct 13's verified BE trail is untouched.

## Architecture

Four decoupled layers. Strategy logic never touches broker simulation.

**`core/`** — data. `data_loader.py` ingests Databento GLBX MDP3 1-minute CSVs and applies TradingView-style continuous back-adjustment across contract rollovers using the simultaneous 1m close difference between the new and old front contract, caching to `*_badj.parquet`. `timeframes.py` resamples with `closed='left'`.

**`domain/`** — stateless ICT primitives, each separately unit-tested: 2-candle swings (with explicit doji resolution), CHoCH/BOS structure requiring a 1-tick close beyond the level, liquidity pools with an FSM lifecycle plus a weekend-gap engine, FVGs tracking Consequent Encroachment through `Active → Partially_Mitigated → Filled → Inverted`, single-leg equilibrium (0/0.5/1), multi-swing Fibonacci with the OTE band (0.62/0.705/0.79), and cross-index ES↔NQ SMT divergence (`smt.py`, the largest module) with a `PENDING → CONFIRMED → RESPECTED | INVALIDATED` lifecycle and an explicit timeframe-hierarchy table.

**`engine/`** — simulation. `event_bus.py` is the core: it precomputes primitives across 1m/5m/15m/1h/4h, then walks bar-by-bar emitting `BarContext`. `broker.py` models 1-tick slippage and $2/contract commission with intrabar SL and multi-tier partial TP fills. `portfolio.py` holds CME specs for ES/NQ plus the micro contracts MES/MNQ, used for dynamic fallback sizing that keeps dollar risk inside limits on volatile setups.

**`strategies/`** — see below.

### The strategy is 3 toggleable layers

The split exists so `main.py` can ablate them side by side on identical bars:

1. **`ict_multi_tf.py` (Layer 1, mechanical)** — objective entry model only. Trades the `09:40–10:30` NY window. *Model 1*: 5m trend continuation into a pullback (5m FVG, dealing-range EQ, Fib OTE, or 1m counter-BOS). *Model 2*: counter-5m intraday post-open SMT reversal (`SMT_REVERSAL_MODEL`). Plus base structural SL, base DOL target, base risk sizing.
2. **`experience.py` (Layer 2, discretionary)** — hardcoded veteran-trader judgment, every component behind its own `ExperienceConfig` flag. A points-based grader (`B` / `A` / `A/A+` / `A+`) scores target tier, retracement quality, SMT-or-sweep catalyst, HTF alignment and pre-entry liquidity exhaustion (`LOW`/`MEDIUM`/`HIGH`). Also ATH + dual-index HTF-bullish regime rules, exhaustion-leg and anti-chasing filters, the counter-trend distant-target filter, the leader-vs-laggard gate, cross-index exclusivity (max 1 trade/day across ES+NQ combined), discretionary partial TPs, and whole-contract lot quantization. `ExperienceConfig.full()` is the golden baseline; `ExperienceConfig.pure_strategy()` disables everything so Layer 1 can be measured alone.
3. **`trailing_stops.py` (Layer 3, optional)** — pluggable post-entry SL management via `BaseTrailingStopManager`. `ICTStructuralTrailingStop` trails on 1m structural pullbacks, IFVG reclaims and liquidity-cluster sweeps. Pass `enable_trailing_sl=False` or `trailing_stop_manager=None` for pure set-and-forget with zero effect on entry or experience logic.

### Cross-index arbitration is two-pass

`_run_cross_index_pair()` in `main.py` exists to avoid ES-first bias. **Pass 1** runs ES and NQ independently to discover signals. `ICTExperienceLayer.resolve_cross_index_winners()` then decides which index owns each contested day (earlier bar wins; the leader-vs-consolidator score only breaks exact same-bar ties). **Pass 2** re-runs both with the winners locked. Since pass 1 is never influenced by its own outcome, this stays zero-lookahead; the in-RAM domain cache makes the second pass near-instant.

### Domain caching

`engine/event_bus.py` keys its disk cache (`data/cache/`) on a SHA-256 of **the engine/domain source code** plus parquet stat and DataFrame fingerprints. Editing `domain/` or `engine/` therefore invalidates the cache automatically — no manual clearing needed, but expect the next run to be cold (~16–20s for one month, vs ~0.3s warm). `BacktestEngine(bypass_cache=True)` forces a cold run.

## Known gotchas

- **`win_rate` is structurally deflated.** `calculate_metrics()` buckets W/BE/L purely on `exit_reason == "BE_TRAILED_SL"` regardless of PnL, and excludes those trades from `win_trades` while keeping them in the denominator — yet `profit_factor` and `avg_r_multiple` use real PnL. A trailed exit that banked +1.46R is reported as "BE", not a win. Hence a 28.6% `WIN %` can sit beside PF 3.71 and +0.88R. All internally consistent, but never read `WIN %` as profitability.
- **Two divergent copies of the grading logic.** The module-level `grade_setup()` in `strategies/experience.py` lacks the `prio >= 3 → "B"` cap that the live `ICTExperienceLayer.grade_setup()` has. It is imported by `strategies/ict_multi_tf.py` but never called. Prefer deleting it over maintaining a second source of truth; do not add callers.
- **Market data is gitignored.** `*.csv` and `*.parquet` are excluded, so `data/` is empty on a fresh clone. With `USE_DATABENTO_5Y = True` and no parquet present the run fails; with it `False`, `main.py` generates seeded synthetic ES/NQ data instead. Synthetic runs are for smoke-testing plumbing only — never for results.
- **`requirements.txt` is UTF-16 encoded.** `pip install -r` handles it, but text tooling may garble it; read it with an explicit encoding.
- **`core/download_sample.py` has a hardcoded absolute output path** and only fetches 7 days of yfinance 1-minute data. It is a sampling utility, unrelated to the Databento pipeline that real runs use.
