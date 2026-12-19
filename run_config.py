# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""
Backtest configuration: loads a TOML file (default `config/default.toml`, the golden baseline),
validates it, and builds the engines, baselines and strategy variants from it.

main.py and tests/verify_baseline.py both use these builders, so the regression gate exercises
the same settings main.py runs. Unknown keys raise ConfigError (a typo must never be silently
ignored), and so do news categories that cannot be blocked.
"""

from __future__ import annotations

import inspect
import tomllib
from dataclasses import dataclass, fields, replace
from datetime import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import pandas as pd

from engine.event_bus import BacktestEngine
from strategies.base import BaseStrategy, BuyAndHoldStrategy, RandomEntryStrategy
from strategies.experience import ExperienceConfig
from strategies.ict_multi_tf import ICTMultiTimeframeStrategy
from strategies.news_calendar import BLOCKABLE_NEWS_CATEGORIES

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "default.toml"

AUDIT_MODES = ("FOCUS", "NON_FOCUS", "ALL")
EXPERIENCE_BASES = ("full", "pure")
SYMBOLS = ("ES", "NQ")

# ExperienceConfig fields set from [calendar] rather than [experience].
_CALENDAR_TO_EXPERIENCE = {
    "fomc_day_filter": "enable_fomc_day_filter",
    "bank_holiday_filter": "enable_bank_holiday_filter",
    "blocked_news_categories": "blocked_news_categories",
}
_EXPERIENCE_FIELDS = {f.name for f in fields(ExperienceConfig)}
_EXPERIENCE_SWITCHES = _EXPERIENCE_FIELDS - set(_CALENDAR_TO_EXPERIENCE.values())

# ICTMultiTimeframeStrategy arguments the config may set. The rest are wired by the builders
# (stop_loss_points from [symbols], shared_daily_trade_dates by the cross-index runner).
_STRATEGY_WIRED = {
    "self", "stop_loss_points", "vol_reference_range", "shared_daily_trade_dates", "experience_config",
    "trailing_stop_manager",
}
_STRATEGY_KEYS = set(inspect.signature(ICTMultiTimeframeStrategy.__init__).parameters) - _STRATEGY_WIRED
_VARIANT_OWN_KEYS = {"name", "description", "experience", "experience_overrides"}

_ENGINE_KEYS = {"initial_capital", "commission_per_contract", "slippage_ticks", "swing_confirmation_bars"}
_SYMBOL_KEYS = {"default_sl_points", "bad_tick_range"}
_SYMBOL_OPTIONAL_KEYS = {"first_hour_reference_range"}
_RUN_KEYS = {"use_databento_5y", "start_date", "end_date", "run_ablation_comparison", "print_news_tracking"}
_AUDIT_KEYS = {"mode", "focus_dates", "non_focus_dates"}
_TOP_KEYS = {"run", "audit", "engine", "symbols", "calendar", "experience", "strategy", "variants", "baselines"}
_BUY_HOLD_KEYS = {"quantity"}
_RANDOM_KEYS = {"tp_multiple", "entry_probability", "quantity", "seed"}

# Variants main.py and the golden snapshot expect, in run order.
VARIANT_KEYS = ("pure", "exp_fixed_sl", "exp_single_tp", "exp_vol_scaled", "allow_grade_b", "grade_a_only")


class ConfigError(ValueError):
    """The configuration file is invalid."""


@dataclass(frozen=True)
class SymbolSettings:
    default_sl_points: float
    bad_tick_range: float
    # Typical NY first-hour range (points) of the month the strategy's point values were tuned
    # in; the reference for volatility scaling (variants with vol_scaling_days). None = not set.
    first_hour_reference_range: Optional[float] = None


@dataclass(frozen=True)
class Variant:
    key: str
    name: str
    experience: str
    strategy_overrides: Mapping[str, Any]
    experience_overrides: Mapping[str, Any]
    description: str = ""


@dataclass(frozen=True)
class RunConfig:
    path: Path
    use_databento_5y: bool
    start_date: Optional[str]
    end_date: Optional[str]
    run_ablation_comparison: bool
    print_news_tracking: bool
    audit_mode: str
    focus_dates: Tuple[str, ...]
    non_focus_dates: Tuple[str, ...]
    engine: Mapping[str, Any]
    symbols: Mapping[str, SymbolSettings]
    calendar: Mapping[str, Any]
    experience: Mapping[str, Any]
    strategy: Mapping[str, Any]
    variants: Mapping[str, Variant]
    buy_and_hold: Mapping[str, Any]
    random_entry: Mapping[str, Any]


# ------------------------------------------------------------------------------------------------
# Loading and validation
# ------------------------------------------------------------------------------------------------
def _check_keys(table: Mapping[str, Any], allowed: Iterable[str], where: str, required: bool = False) -> None:
    allowed = set(allowed)
    unknown = sorted(set(table) - allowed)
    if unknown:
        raise ConfigError(f"[{where}] unknown key(s): {', '.join(unknown)}. Allowed: {', '.join(sorted(allowed))}")
    if required:
        missing = sorted(allowed - set(table))
        if missing:
            raise ConfigError(f"[{where}] missing key(s): {', '.join(missing)}")


def _table(data: Mapping[str, Any], key: str, where: str = "") -> Dict[str, Any]:
    value = data.get(key, {})
    if not isinstance(value, dict):
        raise ConfigError(f"[{where or key}] must be a table")
    return dict(value)


def _check_experience_switches(table: Mapping[str, Any], where: str) -> None:
    _check_keys(table, _EXPERIENCE_SWITCHES, where)
    for k, v in table.items():
        if not isinstance(v, bool):
            raise ConfigError(f"[{where}] {k} must be true or false")


def _check_calendar(table: Mapping[str, Any], where: str) -> Dict[str, Any]:
    _check_keys(table, _CALENDAR_TO_EXPERIENCE, where)
    out: Dict[str, Any] = {}
    for k, v in table.items():
        if k == "blocked_news_categories":
            cats = tuple(str(c) for c in v)
            bad = [c for c in cats if c not in BLOCKABLE_NEWS_CATEGORIES]
            if bad:
                raise ConfigError(
                    f"[{where}] blocked_news_categories: {', '.join(bad)} cannot be blocked. "
                    f"Choose from: {', '.join(BLOCKABLE_NEWS_CATEGORIES)}"
                )
            out[_CALENDAR_TO_EXPERIENCE[k]] = cats
        else:
            if not isinstance(v, bool):
                raise ConfigError(f"[{where}] {k} must be true or false")
            out[_CALENDAR_TO_EXPERIENCE[k]] = v
    return out


def _check_strategy(table: Mapping[str, Any], where: str) -> None:
    _check_keys(table, _STRATEGY_KEYS, where)
    if "single_tp_min_rr" in table:
        v = table["single_tp_min_rr"]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0:
            raise ConfigError(f"[{where}] single_tp_min_rr must be a positive number of R")
    if "vol_scaling_days" in table:
        v = table["vol_scaling_days"]
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise ConfigError(f"[{where}] vol_scaling_days must be a whole number of sessions (>= 1)")
    for k in ("entry_start_time", "entry_end_time"):
        if k in table and not isinstance(table[k], time):
            raise ConfigError(f"[{where}] {k} must be a TOML time such as 09:40:00 (no quotes)")


def load_config(path: Optional[Path | str] = None) -> RunConfig:
    """Load and validate a backtest configuration (default: config/default.toml)."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not cfg_path.is_absolute() and not cfg_path.exists():
        cfg_path = PROJECT_ROOT / cfg_path
    try:
        with cfg_path.open("rb") as fh:
            data = tomllib.load(fh)
    except FileNotFoundError as exc:
        raise ConfigError(f"Config file not found: {cfg_path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{cfg_path}: invalid TOML: {exc}") from exc

    _check_keys(data, _TOP_KEYS, "top level")

    run = _table(data, "run")
    _check_keys(run, _RUN_KEYS, "run", required=True)

    audit = _table(data, "audit")
    _check_keys(audit, _AUDIT_KEYS, "audit", required=True)
    audit_mode = str(audit["mode"]).upper()
    if audit_mode not in AUDIT_MODES:
        raise ConfigError(f"[audit] mode must be one of {', '.join(AUDIT_MODES)}")

    engine = _table(data, "engine")
    _check_keys(engine, _ENGINE_KEYS, "engine", required=True)

    symbols_raw = _table(data, "symbols")
    _check_keys(symbols_raw, SYMBOLS, "symbols", required=True)
    symbols: Dict[str, SymbolSettings] = {}
    for sym in SYMBOLS:
        tbl = _table(symbols_raw, sym, f"symbols.{sym}")
        _check_keys(tbl, _SYMBOL_KEYS | _SYMBOL_OPTIONAL_KEYS, f"symbols.{sym}")
        missing_sym = sorted(_SYMBOL_KEYS - set(tbl))
        if missing_sym:
            raise ConfigError(f"[symbols.{sym}] missing key(s): {', '.join(missing_sym)}")
        ref = tbl.get("first_hour_reference_range")
        if ref is not None and (isinstance(ref, bool) or not isinstance(ref, (int, float)) or ref <= 0):
            raise ConfigError(f"[symbols.{sym}] first_hour_reference_range must be a positive number")
        symbols[sym] = SymbolSettings(
            float(tbl["default_sl_points"]), float(tbl["bad_tick_range"]), None if ref is None else float(ref)
        )

    calendar = _check_calendar(_table(data, "calendar"), "calendar")

    experience = _table(data, "experience")
    _check_experience_switches(experience, "experience")

    strategy = _table(data, "strategy")
    _check_strategy(strategy, "strategy")

    variants_raw = _table(data, "variants")
    missing = [k for k in VARIANT_KEYS if k not in variants_raw]
    if missing:
        raise ConfigError(f"[variants] missing variant(s): {', '.join(missing)}")
    _check_keys(variants_raw, VARIANT_KEYS, "variants")
    variants: Dict[str, Variant] = {}
    for key in VARIANT_KEYS:
        where = f"variants.{key}"
        tbl = _table(variants_raw, key, where)
        _check_keys(tbl, _STRATEGY_KEYS | _VARIANT_OWN_KEYS, where)
        if "name" not in tbl:
            raise ConfigError(f"[{where}] missing key: name")
        base = str(tbl.get("experience", "full"))
        if base not in EXPERIENCE_BASES:
            raise ConfigError(f"[{where}] experience must be one of {', '.join(EXPERIENCE_BASES)}")
        exp_over = _table(tbl, "experience_overrides", f"{where}.experience_overrides")
        cal_over = {k: exp_over.pop(k) for k in list(exp_over) if k in _CALENDAR_TO_EXPERIENCE}
        _check_experience_switches(exp_over, f"{where}.experience_overrides")
        exp_over.update(_check_calendar(cal_over, f"{where}.experience_overrides"))
        strat_over = {k: v for k, v in tbl.items() if k not in _VARIANT_OWN_KEYS}
        _check_strategy(strat_over, where)
        if strat_over.get("vol_scaling_days") is not None:
            no_ref = [s for s in SYMBOLS if symbols[s].first_hour_reference_range is None]
            if no_ref:
                raise ConfigError(
                    f"[{where}] vol_scaling_days needs first_hour_reference_range in [symbols.{no_ref[0]}]"
                )
        variants[key] = Variant(
            key, str(tbl["name"]), base, strat_over, exp_over, str(tbl.get("description", ""))
        )

    baselines = _table(data, "baselines")
    _check_keys(baselines, {"buy_and_hold", "random_entry"}, "baselines", required=True)
    buy_and_hold = _table(baselines, "buy_and_hold", "baselines.buy_and_hold")
    _check_keys(buy_and_hold, _BUY_HOLD_KEYS, "baselines.buy_and_hold", required=True)
    random_entry = _table(baselines, "random_entry", "baselines.random_entry")
    _check_keys(random_entry, _RANDOM_KEYS, "baselines.random_entry", required=True)

    return RunConfig(
        path=cfg_path,
        use_databento_5y=bool(run["use_databento_5y"]),
        start_date=run["start_date"] or None,
        end_date=run["end_date"] or None,
        run_ablation_comparison=bool(run["run_ablation_comparison"]),
        print_news_tracking=bool(run["print_news_tracking"]),
        audit_mode=audit_mode,
        focus_dates=tuple(str(d) for d in audit["focus_dates"]),
        non_focus_dates=tuple(str(d) for d in audit["non_focus_dates"]),
        engine=engine,
        symbols=symbols,
        calendar=calendar,
        experience=experience,
        strategy=strategy,
        variants=variants,
        buy_and_hold=buy_and_hold,
        random_entry=random_entry,
    )


# ------------------------------------------------------------------------------------------------
# Builders
# ------------------------------------------------------------------------------------------------
def build_experience_config(cfg: RunConfig, variant_key: str) -> ExperienceConfig:
    """`full`: ExperienceConfig.full() + [experience] + [calendar]; `pure`: pure_strategy().
    Per-variant experience_overrides are applied last, on either base."""
    variant = cfg.variants[variant_key]
    if variant.experience == "pure":
        exp = ExperienceConfig.pure_strategy()
    else:
        exp = replace(ExperienceConfig.full(), **cfg.experience, **cfg.calendar)
    if variant.experience_overrides:
        exp = replace(exp, **variant.experience_overrides)
    return exp


def build_strategy(
    cfg: RunConfig,
    variant_key: str,
    symbol: str,
    shared_daily_trade_dates: Optional[Dict[Any, Any]] = None,
) -> ICTMultiTimeframeStrategy:
    """One ICT strategy variant for one symbol, named as in the config."""
    variant = cfg.variants[variant_key]
    kwargs: Dict[str, Any] = {**cfg.strategy, **variant.strategy_overrides}
    strat = ICTMultiTimeframeStrategy(
        stop_loss_points=cfg.symbols[symbol].default_sl_points,
        vol_reference_range=cfg.symbols[symbol].first_hour_reference_range,
        shared_daily_trade_dates=shared_daily_trade_dates,
        experience_config=build_experience_config(cfg, variant_key),
        **kwargs,
    )
    strat.name = variant.name
    return strat


def build_engine(cfg: RunConfig, symbol: str, **extra: Any) -> BacktestEngine:
    return BacktestEngine(symbol=symbol, **cfg.engine, **extra)


def build_baselines(cfg: RunConfig, symbol: str) -> List[BaseStrategy]:
    """Buy-and-Hold and the seeded Random Entry baseline (SL = the symbol's default SL)."""
    sl = cfg.symbols[symbol].default_sl_points
    rnd = cfg.random_entry
    return [
        BuyAndHoldStrategy(quantity=int(cfg.buy_and_hold["quantity"])),
        RandomEntryStrategy(
            stop_loss_points=sl,
            take_profit_points=sl * float(rnd["tp_multiple"]),
            entry_probability=float(rnd["entry_probability"]),
            quantity=int(rnd["quantity"]),
            seed=int(rnd["seed"]),
        ),
    ]


def drop_bad_ticks(cfg: RunConfig, symbol: str, df: pd.DataFrame) -> pd.DataFrame:
    """Drop 1m bars whose high-low range reaches the symbol's bad-tick threshold, in the data and
    in its attached HTF look-back frame."""
    limit = cfg.symbols[symbol].bad_tick_range
    lookback = getattr(df, "_htf_lookback_df", None)
    out = df[(df["high"] - df["low"]) < limit]
    if lookback is not None:
        object.__setattr__(out, "_htf_lookback_df", lookback[(lookback["high"] - lookback["low"]) < limit])
    return out
