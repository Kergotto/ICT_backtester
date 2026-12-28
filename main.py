# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only

import argparse
import time
from pathlib import Path
from typing import Dict, Optional, Tuple, List, Any
import numpy as np
import pandas as pd

from core.data_loader import load_historical_data, load_databento_pair
from engine.event_bus import BacktestResult
from strategies.experience import ICTExperienceLayer
from strategies.ict_multi_tf import ICTMultiTimeframeStrategy
from strategies.news_calendar import print_news_effect_report
from run_config import (
    RunConfig,
    build_baselines,
    build_engine,
    build_strategy,
    drop_bad_ticks,
    load_config,
)
from run_log import file_fingerprint, log, run_log

# ==============================================================================
# 📅 RUN SETTINGS: loaded from config/default.toml (see run_config.py)
# ==============================================================================
# Every setting (dates, audit mode, calendar switches, Layer 2 switches, strategy variants,
# costs, baselines) lives in the config file. Run another file with:
#     .venv/Scripts/python.exe main.py --config config/my_run.toml
# The module-level names below are kept so scripts can still override them, e.g.
#     import main; main.BACKTEST_END_DATE = "2026-10-30 17:00:00"; main.main()
CONFIG: RunConfig
USE_DATABENTO_5Y: bool
BACKTEST_START_DATE: Optional[str]
BACKTEST_END_DATE: Optional[str]
RUN_ABLATION_COMPARISON: bool
PRINT_NEWS_TRACKING: bool
AUDIT_MODE: str  # "FOCUS" (9 focus dates), "NON_FOCUS" (audited non-focus dates) or "ALL"
FOCUS_AUDIT_DATES: Optional[List[str]]  # verified 1-to-1 against the TradingView journal
NON_FOCUS_AUDIT_DATES: List[str]


def apply_config(cfg: RunConfig) -> None:
    """Make `cfg` the active configuration (sets the module-level run settings)."""
    global CONFIG, USE_DATABENTO_5Y, BACKTEST_START_DATE, BACKTEST_END_DATE
    global RUN_ABLATION_COMPARISON, PRINT_NEWS_TRACKING, AUDIT_MODE, FOCUS_AUDIT_DATES, NON_FOCUS_AUDIT_DATES
    CONFIG = cfg
    USE_DATABENTO_5Y = cfg.use_databento_5y
    BACKTEST_START_DATE = cfg.start_date
    BACKTEST_END_DATE = cfg.end_date
    RUN_ABLATION_COMPARISON = cfg.run_ablation_comparison
    PRINT_NEWS_TRACKING = cfg.print_news_tracking
    AUDIT_MODE = cfg.audit_mode
    FOCUS_AUDIT_DATES = list(cfg.focus_dates)
    NON_FOCUS_AUDIT_DATES = list(cfg.non_focus_dates)


apply_config(load_config())

def generate_synthetic_pair_data(
    es_path: Path, nq_path: Path, num_bars: int = 1500
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    np.random.seed(42)
    idx = pd.date_range("2025-01-02 08:00:00", periods=num_bars, freq="1min", tz="America/New_York")

    es_trend = np.sin(np.linspace(0, 12 * np.pi, num_bars)) * 15.0
    es_noise = np.random.normal(0, 0.75, num_bars).cumsum()
    es_close = np.round((5000.0 + es_trend + es_noise) * 4) / 4
    es_open = np.roll(es_close, 1)
    es_open[0] = es_close[0]
    es_high = np.maximum(es_open, es_close) + np.round(np.abs(np.random.normal(0, 1.0, num_bars)) * 4) / 4
    es_low = np.minimum(es_open, es_close) - np.round(np.abs(np.random.normal(0, 1.0, num_bars)) * 4) / 4
    es_vol = np.random.randint(100, 5000, size=num_bars).astype(float)

    df_es = pd.DataFrame(
        {"open": es_open, "high": es_high, "low": es_low, "close": es_close, "volume": es_vol},
        index=idx,
    )
    df_es.index.name = "datetime"

    nq_trend = np.sin(np.linspace(0, 12 * np.pi, num_bars)) * 60.0
    nq_noise = np.random.normal(0, 2.5, num_bars).cumsum()
    nq_close = np.round((18000.0 + nq_trend + nq_noise) * 4) / 4
    nq_open = np.roll(nq_close, 1)
    nq_open[0] = nq_close[0]
    nq_high = np.maximum(nq_open, nq_close) + np.round(np.abs(np.random.normal(0, 3.0, num_bars)) * 4) / 4
    nq_low = np.minimum(nq_open, nq_close) - np.round(np.abs(np.random.normal(0, 3.0, num_bars)) * 4) / 4
    nq_vol = np.random.randint(100, 5000, size=num_bars).astype(float)

    df_nq = pd.DataFrame(
        {"open": nq_open, "high": nq_high, "low": nq_low, "close": nq_close, "volume": nq_vol},
        index=idx,
    )
    df_nq.index.name = "datetime"

    es_path.parent.mkdir(parents=True, exist_ok=True)
    df_es.to_csv(es_path)
    df_nq.to_csv(nq_path)
    return df_es, df_nq


class _KeepMissing(dict):
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


def variant_legend(cfg: RunConfig, names: List[str]) -> List[Tuple[str, str]]:
    """(row name, one-line description) for each distinct row name, in table order."""
    rnd = cfg.random_entry
    known: Dict[str, str] = {
        "BuyAndHoldBaseline": (
            f"Buys {cfg.buy_and_hold['quantity']} contract on the first bar and holds it to the end."
        ),
        "RandomEntryBaseline": (
            f"Random entries ({float(rnd['entry_probability']):.0%} chance per bar, seed {rnd['seed']}), "
            f"SL = the symbol's default SL, TP = {rnd['tp_multiple']} x SL."
        ),
    }
    for v in cfg.variants.values():
        settings = _KeepMissing({**cfg.strategy, **v.strategy_overrides})
        known[v.name] = v.description.format_map(settings) if v.description else "(no description)"
    legend: List[Tuple[str, str]] = []
    for name in names:
        if name in known and all(name != n for n, _ in legend):
            legend.append((name, known[name]))
    return legend


def _print_results_table(symbol: str, results: List[BacktestResult]) -> None:
    """One results table per symbol, so the ES and NQ rows never run together."""
    print("=" * 114)
    print(f"{symbol} RESULTS")
    print("-" * 114)
    print(
        f"{'STRATEGY NAME':<34} | {'SYM':<3} | {'TRADES':>6} | {'W/BE/L':>7} | {'WIN %':>6} | "
        f"{'NET PnL ($)':>12} | {'PF':>5} | {'SHARPE':>6} | {'MAX DD %':>8} | {'AVG R':>6}"
    )
    print("-" * 114)
    for r in results:
        pf_str = f"{r.profit_factor:.2f}" if r.profit_factor != float("inf") else "INF"
        w_be_l = f"{r.win_count}/{r.be_count}/{r.loss_count}"
        print(
            f"{r.strategy_name:<34} | {r.symbol:<3} | {r.total_trades:>6} | {w_be_l:>7} | "
            f"{r.win_rate:>5.1f}% | {r.net_profit:>+12.2f} | {pf_str:>5} | "
            f"{r.sharpe_ratio:>6.2f} | {r.max_drawdown_pct:>7.2f}% | {r.avg_r_multiple:>+5.2f}R"
        )
    print("=" * 114)
    print()


def _print_variant_legend(cfg: RunConfig, names: List[str]) -> None:
    print("WHAT EACH ROW IS:")
    for name, desc in variant_legend(cfg, names):
        print(f"  {name:<34} {desc}")
    print("=" * 114)


def _print_tradingview_audit_log(
    result: BacktestResult,
    strategy_obj: ICTMultiTimeframeStrategy,
    focus_dates: Optional[List[str]] = None,
    audit_mode: str = "FOCUS",
    extra_dates: Optional[List[str]] = None,
) -> None:
    trades_by_date: Dict[str, List[Any]] = {}
    for t in result.trades:
        d_str = t.entry_time.strftime("%Y-%m-%d")
        trades_by_date.setdefault(d_str, []).append(t)

    mode = audit_mode.upper().strip()
    if mode == "NON_FOCUS" and focus_dates:
        focus_set = set(focus_dates)
        candidate_dates = set(trades_by_date.keys()) | set(extra_dates or [])
        dates_to_show = sorted(d for d in candidate_dates if d not in focus_set)
        non_focus_count = sum(len(trades_by_date.get(d, [])) for d in dates_to_show)
        header_sub = (
            f"Total Trades in Sample: {len(result.trades)} | "
            f"Non-Focus Dates Shown ({len(dates_to_show)} dates, {non_focus_count} executed on {result.symbol})"
        )
    elif mode == "FOCUS" and focus_dates:
        dates_to_show = focus_dates
        focus_trade_count = sum(len(trades_by_date.get(d, [])) for d in focus_dates)
        header_sub = (
            f"Total Trades in Sample: {len(result.trades)} | "
            f"Executed Trades on Focus Dates {focus_dates}: {focus_trade_count}"
        )
    else:
        dates_to_show = sorted(trades_by_date.keys())
        header_sub = f"Showing All {len(result.trades)} Executed Trades:"

    print("\n" + "#" * 105)
    print(f"📋 TRADINGVIEW TRADE-BY-TRADE AUDIT LOG — {result.symbol} ({result.strategy_name})")
    print("#" * 105)
    print(header_sub)

    trade_counter = 0
    point_val = 50.0 if result.symbol.upper() == "ES" else 20.0

    for d_str in dates_to_show:
        day_trades = trades_by_date.get(d_str, [])
        if day_trades:
            for t in day_trades:
                trade_counter += 1
                meta = t.metadata or {}
                outcome_label = meta.get(
                    "outcome",
                    "BE" if t.exit_reason == "BE_TRAILED_SL" else ("WIN" if t.net_pnl > 0 else "LOSS"),
                )
                if outcome_label == "WIN":
                    icon = "✅"
                elif outcome_label == "BE":
                    icon = "🟡"
                else:
                    icon = "❌"

                grade = meta.get("grade", "N/A")
                score = meta.get("score", "N/A")
                target_type = meta.get("target_type", "FIXED_RR")
                target_tier = meta.get("target_tier", "N/A")
                planned_rr = meta.get("planned_rr", t.r_multiple)
                partial_targets = meta.get("partial_targets", [])
                mgmt_summary = meta.get("management_summary", "")
                ret_type = meta.get("retracement_type", "N/A")
                ret_det = meta.get("retracement_detail", "N/A")
                trigger_det = meta.get("entry_trigger_detail", "N/A")
                sl_anchor_det = meta.get("sl_anchor_detail", "")
                liq_lvl = meta.get("liquidity_already_taken", "LOW")
                taken_pools = meta.get("session_taken_pools", [])
                htf = meta.get("htf_trends", {})
                swept_det = meta.get("swept_pools_detail", [])
                smt_det = meta.get("smt_detail", [])
                pros = meta.get("pros", [])
                cons = meta.get("cons", [])

                taken_pools_str = ", ".join(taken_pools) if taken_pools else "None taken since 09:30 NY open"
                sl_anchor_tag = f" ({sl_anchor_det})" if sl_anchor_det else ""

                risk_pts = abs(t.entry_price - t.stop_loss)
                dollar_risk = risk_pts * point_val * float(t.quantity)
                risk_pct = (dollar_risk / result.initial_capital) * 100.0
                qty_label = meta.get("display_qty", f"{t.quantity} {t.symbol}")

                if partial_targets:
                    pt_parts = []
                    used_w = 0.0
                    for pt in partial_targets:
                        w_pct = int(round(pt["weight"] * 100))
                        used_w += pt["weight"]
                        pt_parts.append(
                            f"{pt['label']} ({w_pct}%): {pt['price']:.2f} ({pt['rr']:.2f}R, {pt['target_type']})"
                        )
                    rem_pct = max(0, int(round((1.0 - used_w) * 100)))
                    pt_parts.append(f"FullTP ({rem_pct}%): {t.take_profit:.2f} ({planned_rr:.2f}R, {target_type})")
                    target_line_str = f"    • Targets (DOL)   : {' | '.join(pt_parts)}\n"
                else:
                    target_line_str = f"    • Target (DOL)    : {target_type} (Tier {target_tier})\n"

                mgmt_line = f"    • Position Mgmt   : {mgmt_summary}\n" if mgmt_summary else ""

                print(
                    f"\n  {icon} [{d_str} — Trade #{trade_counter}] {t.symbol} {t.direction} | "
                    f"Result: {outcome_label} | Grade: {grade} (Score: {score}/10)\n"
                    f"    • Entry Time (NY) : {t.entry_time.strftime('%Y-%m-%d %H:%M')}  --> Check this 1m bar on TradingView\n"
                    f"    • Exit Time (NY)  : {t.exit_time.strftime('%Y-%m-%d %H:%M')}  ({t.exit_reason})\n"
                    f"    • Prices          : Entry = {t.entry_price:.2f} | SL = {t.stop_loss:.2f}{sl_anchor_tag} | "
                    f"TP = {t.take_profit:.2f} | Exit = {t.exit_price:.2f}\n"
                    f"    • Risk / Reward   : Risk = ${dollar_risk:.2f} ({risk_pct:.2f}% | {risk_pts:.2f} pts) | "
                    f"Planned FullTP RR = {planned_rr:.2f}R | Realized = {t.r_multiple:+.2f}R | "
                    f"Net PnL = ${t.net_pnl:+.2f} (Qty: {qty_label})\n"
                    f"{target_line_str}"
                    f"{mgmt_line}"
                    f"    • 1m Entry Trigger: {trigger_det}\n"
                    f"    • Retracement     : {ret_type} -> {ret_det}\n"
                    f"    • Market Context  : 4H={htf.get('4h')}, 1H={htf.get('1h')}, "
                    f"15m={htf.get('15min')}, 5m={htf.get('5min')}, 1m={htf.get('1min')} (Locked at Entry)\n"
                    f"    • Liq Exhaustion  : {liq_lvl} ({taken_pools_str})"
                )
                if swept_det:
                    print(f"    • Swept Liquidity : {'; '.join(swept_det)}")
                if smt_det:
                    print(f"    • Active SMT      : {'; '.join(smt_det)}")
                if pros:
                    print(f"    • Pros (+)        : {'; '.join(pros)}")
                if cons:
                    print(f"    • Cons (-)        : {'; '.join(cons)}")
        else:
            win_sum = strategy_obj.daily_window_summary.get(d_str, {})
            diags = strategy_obj.daily_diagnostics.get(d_str, [])
            htf = win_sum.get("htf_trends", {})
            ctx_time = win_sum.get("context_time", "09:55")
            liq_lvl = win_sum.get("liquidity_already_taken", "N/A")
            taken_pools = win_sum.get("session_taken_pools", [])
            smts = win_sum.get("smt_descriptions", [])
            taken_pools_str = ", ".join(taken_pools) if taken_pools else "None taken since 09:30 NY open"

            print(
                f"\n  ⚪ [{d_str} — NO TRADE EXECUTED ON {result.symbol}] Diagnostic Breakdown (09:40 - 10:30 NY):\n"
                f"    • Window Context  : 4H={htf.get('4h', 'N/A')}, 1H={htf.get('1h', 'N/A')}, "
                f"15m={htf.get('15min', 'N/A')}, 5m={htf.get('5min', 'N/A')} (Locked at {ctx_time})\n"
                f"    • Liq Exhaustion  : {liq_lvl} ({taken_pools_str})\n"
                f"    • Active SMTs     : {'; '.join(smts) if smts else 'None confirmed during window'}"
            )
            if diags:
                print("    • Why Not Taken   :")
                for reason in diags[:20]:
                    print(f"        - {reason}")
            else:
                print("    • Why Not Taken   : No 1m BOS/CHoCH occurred in a valid direction during 09:40 - 10:30.")
    print("#" * 105 + "\n")


def _log_settings(cfg: RunConfig) -> None:
    log.info("Settings: %s (fingerprint %s)", cfg.path, file_fingerprint(cfg.path))
    log.info("Period asked for: %s -> %s | Databento data: %s | all variants: %s",
             BACKTEST_START_DATE, BACKTEST_END_DATE, USE_DATABENTO_5Y, RUN_ABLATION_COMPARISON)
    for title, table in (("Engine", cfg.engine), ("Strategy", cfg.strategy),
                         ("Trader's rules", cfg.experience), ("Calendar", cfg.calendar)):
        log.info("%s: %s", title, ", ".join(f"{k}={v}" for k, v in table.items()))


def _log_data(symbol: str, df: pd.DataFrame, dropped: int) -> None:
    log.info("Data %s: %s -> %s, %d bars", symbol, df.index[0], df.index[-1], len(df))
    if dropped:
        log.warning("Data %s: %d bar(s) dropped as bad ticks", symbol, dropped)


def _log_results(started: float, *results: BacktestResult) -> None:
    for r in results:
        log.info("Result %s %s: %d trades, net %+.2f $, average %+.2fR",
                 r.symbol, r.strategy_name, r.total_trades, r.net_profit, r.avg_r_multiple)
    log.info("  took %.1f s", time.perf_counter() - started)


def run_cross_index_pair(
    cfg: RunConfig,
    engines: Dict[str, Any],
    df_es_1m: pd.DataFrame,
    df_nq_1m: pd.DataFrame,
    variant_key: str,
) -> Tuple[BacktestResult, ICTMultiTimeframeStrategy, BacktestResult, ICTMultiTimeframeStrategy]:
    """Run one variant on ES and NQ with cross-index arbitration (max 1 trade a day across both)."""
    # Pass 1: Independent discovery (no ES-first bias)
    s_es_p1 = build_strategy(cfg, variant_key, "ES")
    r_es_p1 = engines["ES"].run(df_es_1m, strategy=s_es_p1, df_secondary=df_nq_1m, precompute_domain=True)

    s_nq_p1 = build_strategy(cfg, variant_key, "NQ")
    r_nq_p1 = engines["NQ"].run(df_nq_1m, strategy=s_nq_p1, df_secondary=df_es_1m, precompute_domain=True)

    # Arbitrate dates where both ES and NQ triggered (time lead -> leader vs. consolidator)
    blocked_for_es, blocked_for_nq = ICTExperienceLayer.resolve_cross_index_winners(
        r_es_p1, r_nq_p1, df_es_1m, df_nq_1m, tie_window_minutes=0
    )

    # Pass 2: Locked portfolio run (instant — domain already cached in RAM)
    s_es = build_strategy(cfg, variant_key, "ES", shared_daily_trade_dates=blocked_for_es)
    r_es = engines["ES"].run(df_es_1m, strategy=s_es, df_secondary=df_nq_1m, precompute_domain=True)

    s_nq = build_strategy(cfg, variant_key, "NQ", shared_daily_trade_dates=blocked_for_nq)
    r_nq = engines["NQ"].run(df_nq_1m, strategy=s_nq, df_secondary=df_es_1m, precompute_domain=True)
    return r_es, s_es, r_nq, s_nq


def run_backtest_suite(es_path: Path, nq_path: Path) -> None:
    print("1. Loading 1-minute historical data (ES & NQ)...")
    if USE_DATABENTO_5Y:
        df_es_1m, df_nq_1m = load_databento_pair(
            data_dir=es_path.parent,
            start_date=BACKTEST_START_DATE,
            end_date=BACKTEST_END_DATE,
        )
    else:
        df_es_1m = load_historical_data(es_path, start_date=BACKTEST_START_DATE, end_date=BACKTEST_END_DATE)
        df_nq_1m = load_historical_data(nq_path, start_date=BACKTEST_START_DATE, end_date=BACKTEST_END_DATE)

    loaded_es, loaded_nq = len(df_es_1m), len(df_nq_1m)
    df_es_1m = drop_bad_ticks(CONFIG, "ES", df_es_1m)
    df_nq_1m = drop_bad_ticks(CONFIG, "NQ", df_nq_1m)
    _log_data("ES", df_es_1m, loaded_es - len(df_es_1m))
    _log_data("NQ", df_nq_1m, loaded_nq - len(df_nq_1m))

    print(
        f"   ES Range: {df_es_1m.index[0]} -> {df_es_1m.index[-1]} ({len(df_es_1m)} bars)\n"
        f"   NQ Range: {df_nq_1m.index[0]} -> {df_nq_1m.index[-1]} ({len(df_nq_1m)} bars)"
    )

    engines = {sym: build_engine(CONFIG, sym) for sym in ("ES", "NQ")}

    def _run_cross_index_pair(
        variant_key: str,
    ) -> Tuple[BacktestResult, ICTMultiTimeframeStrategy, BacktestResult, ICTMultiTimeframeStrategy]:
        started = time.perf_counter()
        out = run_cross_index_pair(CONFIG, engines, df_es_1m, df_nq_1m, variant_key)
        _log_results(started, out[0], out[2])
        return out

    es_results: List[BacktestResult] = []
    nq_results: List[BacktestResult] = []

    for sym, df_prim, bucket in (
        ("ES", df_es_1m, es_results),
        ("NQ", df_nq_1m, nq_results),
    ):
        print(f"\n2. Running Baselines for {sym}...")
        for baseline in build_baselines(CONFIG, sym):
            started = time.perf_counter()
            bucket.append(engines[sym].run(df_prim, strategy=baseline, precompute_domain=False))
            _log_results(started, bucket[-1])

    if RUN_ABLATION_COMPARISON:
        for sym, df_prim, df_sec, bucket in (
            ("ES", df_es_1m, df_nq_1m, es_results),
            ("NQ", df_nq_1m, df_es_1m, nq_results),
        ):
            started = time.perf_counter()
            ict_pure = build_strategy(CONFIG, "pure", sym)
            bucket.append(engines[sym].run(df_prim, strategy=ict_pure, df_secondary=df_sec, precompute_domain=True))
            _log_results(started, bucket[-1])

        r_es_ef, _, r_nq_ef, _ = _run_cross_index_pair("exp_fixed_sl")
        es_results.append(r_es_ef)
        nq_results.append(r_nq_ef)

        r_es_st, _, r_nq_st, _ = _run_cross_index_pair("exp_single_tp")
        es_results.append(r_es_st)
        nq_results.append(r_nq_st)

        r_es_vs, _, r_nq_vs, _ = _run_cross_index_pair("exp_vol_scaled")
        es_results.append(r_es_vs)
        nq_results.append(r_nq_vs)

    r_es_b, _, r_nq_b, _ = _run_cross_index_pair("allow_grade_b")
    es_results.append(r_es_b)
    nq_results.append(r_nq_b)

    r_es_a, strat_es_a, r_nq_a, strat_nq_a = _run_cross_index_pair("grade_a_only")
    es_results.append(r_es_a)
    nq_results.append(r_nq_a)

    pair_trade_dates = sorted(
        {t.entry_time.strftime("%Y-%m-%d") for t in r_es_a.trades}
        | {t.entry_time.strftime("%Y-%m-%d") for t in r_nq_a.trades}
        | set(NON_FOCUS_AUDIT_DATES)
    )
    _print_tradingview_audit_log(
        r_es_a, strat_es_a, focus_dates=FOCUS_AUDIT_DATES, audit_mode=AUDIT_MODE, extra_dates=pair_trade_dates
    )
    _print_tradingview_audit_log(
        r_nq_a, strat_nq_a, focus_dates=FOCUS_AUDIT_DATES, audit_mode=AUDIT_MODE, extra_dates=pair_trade_dates
    )

    all_results: List[BacktestResult] = es_results + nq_results

    for sym, results in (("ES", es_results), ("NQ", nq_results)):
        _print_results_table(sym, results)
    _print_variant_legend(CONFIG, [r.strategy_name for r in all_results])

    if PRINT_NEWS_TRACKING:
        print_news_effect_report([r for r in all_results if r.strategy_name.startswith("ICT_")])


def main(config_path: Optional[str] = None) -> None:
    if config_path is not None:
        apply_config(load_config(config_path))
    print(f"Config: {CONFIG.path}")
    _log_settings(CONFIG)
    data_dir = Path("data")
    es_data_path = data_dir / "es_1m_sample.csv"
    nq_data_path = data_dir / "nq_1m_sample.csv"

    if not USE_DATABENTO_5Y and (not es_data_path.exists() or not nq_data_path.exists()):
        generate_synthetic_pair_data(es_data_path, nq_data_path, num_bars=1500)
        log.warning("No price files found: made-up prices were generated, the results mean nothing")

    run_backtest_suite(es_data_path, nq_data_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the ICT backtest suite.")
    parser.add_argument(
        "--config",
        default=None,
        help="TOML settings file (default: config/default.toml, the golden baseline)",
    )
    args = parser.parse_args()
    with run_log("main"):
        main(args.config)