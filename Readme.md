# Programmatic Backtesting System for Trading Strategies on Financial Time Series with Adaptive Parameter Tuning and LLM-Based Result Explanations

An event-driven, high-precision backtesting framework designed specifically for NQ and ES futures. This project translates highly subjective Inner Circle Trader (ICT) concepts—such as Market Structure Shifts, Liquidity Pools, Fair Value Gaps, Single-Leg Equilibrium, and Multi-Swing Fibonacci Retracements—into strict, stateless algorithmic logic.

Built entirely in Python, the engine processes historical data to execute structural analysis and bridge the gap between discretionary price action concepts and rigorous quantitative verification via a **Hybrid Quant Architecture** (combining deterministic logic, Machine Learning, and LLM translation).

### Core Design Principles

- **Closed Candles Only, Against Lookahead Bias:** The deadliest sin in quantitative finance is peeking into the future. The engine is designed to avoid it: the strategy makes its decisions on closed candles only. A test that hides all later prices still found seven places in the frozen version where the preparation of price levels and SMT divergences depends on later prices. Their effect was measured with a corrected copy: over five years the average result per trade changed by at most 0.037R in any strategy version, and the conclusions stayed the same. The frozen version is kept unchanged so that its results can be reproduced.
- **Trader's Experience Encapsulation:** The system explicitly hardcodes "veteran trader" experience into the execution logic. By injecting human context—such as blocking counter-trend shorts into All-Time Highs or forbidding continuation trades after exhausted 200+ point expansion legs—the engine avoids the common pitfall of executing mathematically valid but contextually poor setups.
- **Modular Architecture:** Strategy logic is decoupled from broker simulation. Modifications to how a swing point or Fibonacci level is calculated do not require re-engineering the core portfolio or execution manager.
- **Accuracy Over Speed:** The primary objective is absolute mathematical precision and visual chart alignment over raw execution speed.

### Run Logs

Every run of `main.py` writes a log file to `logs/` (it stays on your computer, git ignores it): the settings and code version used, the data loaded, the result of every strategy version, warnings and errors. The path is shown when the run ends. The longer scripts `tools/rule_ablation.py`, `tools/walk_forward_tables.py`, `tools/shared_day_test.py` and `tools/mentor.py` log their start, end and errors in the same way.

### Trade Charts

`tools/trade_chart.py` draws a saved trade on its candles: entry, stop and every move of the stop, targets, partial exits and the exit.

```
python tools/trade_chart.py --variant grade_a_only --date 2026-10-08 --lang en
```

It needs the trades saved by `tools/oos_run.py` and the same price data. Each fill is compared with the candles first, and a trade that does not fit them is not drawn. A month (`--date 2026-10`) draws every trade of that month. Add `--structure` to see the market structure known at the entry instead: 5-minute swings and fair value gaps, the highs and lows of the Asian and London sessions, and the 1-minute break that triggered the entry (`tools/structure_chart.py`). The pictures go to `data/oos/charts/`.

---

### Development Roadmap (Academic Schedule)

This project follows an 8-month academic development lifecycle aligned with bachelor's thesis requirements.

#### Stage 1: Simulation Engine & Core Primitives (Months 1–2)
- [x] Implement historical data loading and timeframe resampling engines.
- [x] Translate subjective swings and market structure into stateless Python functions.
- [x] Implement spatial indexing mechanism for liquidity pool tracking and Finite State Machines for pool lifecycles.
- [x] Build Fair Value Gap (FVG) and SMT Divergence engines.
- [x] Implement Single-Leg Equilibrium (0 - 0.5 - 1) and Multi-Swing Fibonacci Retracement & OTE (0.62 - 0.705 - 0.79) tracking.
- [x] Output domain markers visually using Plotly to verify visual chart alignment.
- [x] Build localized `broker.py` and `portfolio.py` execution modules with step-by-step event loops preventing look-ahead bias.

#### Stage 2: Performance Metrics & Baseline Models (Months 3–4)
- [x] Integrate quantitative performance metrics (Total return, Sharpe ratio, Maximum drawdown, Win rate, Profit factor).
- [x] Implement baseline benchmark strategies: Random Entries (with identical risk parameters) and Buy-and-Hold.
- [x] Run comparative backtests to evaluate whether formal ICT setups exhibit statistical advantage over random entries.
- [x] **Trader's Experience Implementation:** Hardcode qualitative market wisdom (e.g., dynamic Draw-On-Liquidity targeting, 1m structural/IFVG trailing stops, and setup grading from B to A+) directly into the trade management system.
- [x] Generate an Automated Trade Audit Log with precise execution timestamps, multi-tier partial take-profits, and exact PnL dollar figures.
- [x] Implement dynamic Micro-contract (MES/MNQ) fallback sizing to enforce strict dollar-risk limits ($800–$1,100) on highly volatile setups.

#### Stage 3: Machine Learning Optimization & Adaptivity (Month 5)
- [x] Move the run settings (dates, costs, risk, entry window, rule switches, strategy versions) into a validated configuration file.
- [x] Implement Walk-Forward optimization (In-Sample / Out-of-Sample windows) for adaptive parameter tuning.
- [ ] **Machine Learning Optimization:** Feed historical execution data through an ML optimizer to analyze thousands of executed trades. Bounded by the engine's deterministic experience guardrails, the ML model will identify valid statistical edges and hidden correlations (e.g., time-of-day, volatility, stop-loss widths) without curve-fitting.

#### Stage 4: LLM-Based Analytics & Translation (Month 6)
- [x] **LLM Translation Agent:** Integrate a structured LLM explanation module to act as a bridge between the complex quantitative output and human readability.
- [x] Explain backtest results and the measured effect of each strategy rule in plain English. The verdict on every rule comes from code, by a criterion fixed in advance; the language model only explains it and gives no trading advice.

#### Stage 5: Advanced Pattern Mining & Finalization (Months 7–8)
- [ ] (Optional) Apply Association Rule Mining to extract multi-factor pattern combinations.
- [ ] Finalize thesis documentation, performance reports, and defense presentation.

## License

Copyright (C) 2026 Kyrylo Homberh

This project is licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0-only)** — see the [LICENSE](LICENSE) file for the full terms.

In plain English:
- You are free to study, run, and modify this code for personal or open-source use.
- If you distribute a modified version—or run it as part of a hosted web app or network service—you must keep this copyright notice and make your full modified source code available under the same AGPL-3.0 license.
- For commercial licensing inquiries outside the terms of AGPL-3.0, feel free to reach out directly.

### Contributions
Bug reports, edge-case findings, and feature ideas via GitHub Issues are always welcome. At this stage, outside Pull Requests are not being merged into the main repository while the core architecture is actively developed.

## Disclaimer

This repository is an educational software engineering and historical market-research project. It is **not** financial advice and **not** an automated live trading bot. Historical backtest results do not guarantee future performance.