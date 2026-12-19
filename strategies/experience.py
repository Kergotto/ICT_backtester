# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

from domain.fvg import FairValueGap
from engine.event_bus import BarContext, history_len, history_rows, history_tail, swings_since
from engine.portfolio import Portfolio
from strategies.news_calendar import (  # noqa: F401  (load_fomc_statement_dates re-exported)
    BLOCKABLE_NEWS_CATEGORIES,
    load_bank_holidays,
    load_fomc_statement_dates,
    news_on,
)


GRADE_RANK: Dict[str, int] = {
    "B": 1,
    "A": 2,
    "A/A+": 3,
    "A+": 4,
}

@dataclass
class ExperienceConfig:
    """
    Granular toggles for every discretionary trader-experience component.
    - `ExperienceConfig.full()` enables all discretionary rules (Golden Baseline).
    - `ExperienceConfig.pure_strategy()` disables all discretionary overrides/filters
      so Layer 1 (Pure Entry Model) can be backtested in isolation.
    """
    enable_grading: bool = True
    enable_ath_regime: bool = True
    enable_exhaustion_filter: bool = True
    enable_anti_chasing: bool = True
    enable_symbol_sl_heuristics: bool = True
    enable_cross_index_exclusivity: bool = True
    enable_discretionary_targets: bool = True
    enable_partial_lot_quantization: bool = True
    enable_dual_index_5m_alignment: bool = True
    # Discretionary read of FVG validity: an FVG is spent once its own TF closes beyond a
    # swing formed after it (continuation already happened). Off in the pure mechanical model.
    enable_fvg_continuation_invalidation: bool = True
    # No-proper-retrace (1M_COUNTER_BOS_ONLY) entries are an exception: they stay Grade A
    # only when an intraday SMT raided >= 15m liquidity (15m pools formed before 09:30).
    enable_no_retrace_smt_quality: bool = True
    # Stand aside once the session's post-open SMT bias has flipped twice or more
    # (two-sided manipulation / consolidation instead of one manipulation then the move).
    enable_two_sided_session_filter: bool = True
    # Reject plans whose first partial (TP1) is >= 2.00R away.
    enable_tp1_distance_filter: bool = True
    # SMT reversals need an SMT on session / >= 5m liquidity or the NY session high/low.
    enable_significant_smt_filter: bool = True
    # Calendar stand-asides (strategies/news_calendar.py), decided before any result was seen.
    # Whole day, no new entries. FOMC statement days and US bank holidays are ON by default.
    enable_fomc_day_filter: bool = True
    enable_bank_holiday_filter: bool = True
    # Other USD high-impact news: one switch per category (news_calendar.BLOCKABLE_NEWS_CATEGORIES),
    # all OFF by default; they are tracked (tagged) so their effect can be measured, not blocked.
    blocked_news_categories: Tuple[str, ...] = ()

    @classmethod
    def full(cls) -> "ExperienceConfig":
        return cls()

    @classmethod
    def pure_strategy(cls) -> "ExperienceConfig":
        return cls(
            enable_grading=False,
            enable_ath_regime=False,
            enable_exhaustion_filter=False,
            enable_anti_chasing=False,
            enable_symbol_sl_heuristics=False,
            enable_cross_index_exclusivity=False,
            enable_discretionary_targets=False,
            enable_partial_lot_quantization=False,
            enable_dual_index_5m_alignment=False,
            enable_fvg_continuation_invalidation=False,
            enable_no_retrace_smt_quality=False,
            enable_two_sided_session_filter=False,
            enable_tp1_distance_filter=False,
            enable_significant_smt_filter=False,
            enable_fomc_day_filter=False,
            enable_bank_holiday_filter=False,
            blocked_news_categories=(),
        )


class ICTExperienceLayer:
    """
    Houses all discretionary ICT trader judgment:
    - Setup Grading & Quality Filtering
    - ATH + Dual-Index HTF-Bullish Regime Overrides
    - Exhaustion-Leg & Manipulation Anti-Chasing Filters
    - Symbol-Specific Structural SL Heuristics
    - Cross-Index Portfolio Exclusivity
    - Discretionary Multi-Target & Partial Take-Profit Heuristics
    - Whole-Contract Partial Lot Quantization & 3-TP Majority Sizing
    """

    def __init__(self, config: Optional[ExperienceConfig] = None):
        self.config: ExperienceConfig = config if config is not None else ExperienceConfig.full()
        # Multiplier for the fixed point values below (ATH distance, exhaustion leg, NQ stop cap).
        # 1.0 unless the strategy's volatility scaling is on (ICTMultiTimeframeStrategy.apply_point_scale).
        self.point_scale: float = 1.0

    @staticmethod
    def target_priority_rank(target_type: str) -> int:
        t_up = target_type.upper()
        if any(k in t_up for k in ("SESSION_", "WEEKEND_GAP", "4H_POOL", "EQUAL_HL_4H", "1H_POOL", "EQUAL_HL_1H")):
            return 1
        if "EQUAL_HL_15MIN" in t_up or "NY_OPENING_RANGE" in t_up:
            return 2
        return 3

    # ------------------------------------------------------------------
    # 1. Cross-Index Portfolio Exclusivity
    # ------------------------------------------------------------------
    def get_companion_trade_info(
        self,
        shared_daily_trade_dates: Optional[Dict[Any, Any]],
        trade_date: Any,
    ) -> Tuple[Optional[Any], Optional[pd.Timestamp]]:
        if not self.config.enable_cross_index_exclusivity or shared_daily_trade_dates is None:
            return None, None
        companion_info = shared_daily_trade_dates.get(trade_date)
        companion_entry_ts = companion_info[1] if isinstance(companion_info, tuple) else None
        return companion_info, companion_entry_ts

    def format_cross_index_rejection(
        self,
        companion_info: Any,
        companion_entry_ts: Optional[pd.Timestamp],
        date_str: str,
    ) -> str:
        other_sym = companion_info[0] if isinstance(companion_info, tuple) else str(companion_info)
        other_t_str = companion_entry_ts.strftime("%H:%M") if companion_entry_ts is not None else date_str
        return (
            f"Cross-Index Exclusivity: Companion index ({other_sym}) "
            f"already executed the trade of the day at {other_t_str}."
        )

    def record_cross_index_trade(
        self,
        shared_daily_trade_dates: Optional[Dict[Any, Any]],
        trade_date: Any,
        symbol: str,
        timestamp: pd.Timestamp,
    ) -> None:
        if self.config.enable_cross_index_exclusivity and shared_daily_trade_dates is not None:
            shared_daily_trade_dates[trade_date] = (symbol, timestamp)

    @staticmethod
    def compute_leader_score(
            trade: Any,
            df_1m: pd.DataFrame,
            er_bars: int = 15,
            range_bars: int = 20,
    ) -> Tuple[float, str]:
        """
        Scores whether an index is actively pushing in the trade direction (Leader)
        versus chopping sideways (Consolidator), strictly using bars up to entry_time.
        """
        entry_ts = trade.entry_time
        hist = df_1m.loc[:entry_ts]
        if len(hist) < 3:
            return 0.0, "insufficient_bars"

        sign = 1.0 if trade.direction == "LONG" else -1.0

        # 1. Signed Kaufman Efficiency Ratio (directional push vs. chop)
        er_slice = hist["close"].iloc[-(er_bars + 1):].to_numpy(dtype=float)
        if len(er_slice) >= 2:
            net_move = (er_slice[-1] - er_slice[0]) * sign
            path_len = float(abs(er_slice[1:] - er_slice[:-1]).sum())
            dir_er = (net_move / path_len) if path_len > 1e-9 else 0.0
        else:
            dir_er = 0.0

        # 2. Directional progress inside recent 20-bar range [0.0 .. 1.0]
        rng_slice = hist.iloc[-range_bars:]
        r_high = float(rng_slice["high"].max())
        r_low = float(rng_slice["low"].min())
        c_now = float(rng_slice["close"].iloc[-1])
        span = r_high - r_low
        if span > 1e-9:
            range_pos = ((c_now - r_low) / span) if trade.direction == "LONG" else ((r_high - c_now) / span)
        else:
            range_pos = 0.5

        # 3. Active intraday SMT displacement confirmer (which index actually broke 1m MSS)
        meta = trade.metadata or {}
        sym = trade.symbol.upper()
        dir_prefix = "Bullish SMT" if trade.direction == "LONG" else "Bearish SMT"
        conf_markers = (f"--> 1m MSS on {sym} ", f"--> 1m IFVG_MSS on {sym} ")
        is_smt_confirmer = any(
            (dir_prefix in line) and any(m in line for m in conf_markers)
            for line in meta.get("smt_detail", [])
        )
        smt_bonus = 0.25 if is_smt_confirmer else 0.0

        # Tiny tie-breaker from setup score (0..10)
        setup_score_bonus = 0.01 * float(meta.get("score", 0))

        total = (0.50 * dir_er) + (0.35 * range_pos) + smt_bonus + setup_score_bonus
        detail = f"leader={total:.2f} (dir_ER={dir_er:+.2f}, rng_pos={range_pos:.2f}, smt_confirmer={is_smt_confirmer})"
        return total, detail

    @classmethod
    def resolve_cross_index_winners(
            cls,
            res_es: Any,
            res_nq: Any,
            df_es_1m: pd.DataFrame,
            df_nq_1m: pd.DataFrame,
            tie_window_minutes: int = 0,
            verbose: bool = False,
    ) -> Tuple[Dict[Any, Any], Dict[Any, Any]]:
        """
        Resolves daily cross-index exclusivity with zero lookahead bias:
        - Strictly earlier valid entry wins in real time (`tie_window_minutes=0`).
        - When both indices fire on the exact same 1-minute bar, the actively
          pushing Leader index beats the Consolidator index.
        """
        es_by_date = {t.entry_time.date(): t for t in res_es.trades}
        nq_by_date = {t.entry_time.date(): t for t in res_nq.trades}

        blocked_for_es: Dict[Any, Any] = {}
        blocked_for_nq: Dict[Any, Any] = {}

        for d in sorted(set(es_by_date.keys()) | set(nq_by_date.keys())):
            t_es = es_by_date.get(d)
            t_nq = nq_by_date.get(d)

            if t_es is not None and t_nq is None:
                blocked_for_nq[d] = ("ES", t_es.entry_time)
                continue
            if t_nq is not None and t_es is None:
                blocked_for_es[d] = ("NQ", t_nq.entry_time)
                continue

            delta_min = (t_nq.entry_time - t_es.entry_time).total_seconds() / 60.0
            es_score, es_det = cls.compute_leader_score(t_es, df_es_1m)
            nq_score, nq_det = cls.compute_leader_score(t_nq, df_nq_1m)

            if abs(delta_min) > tie_window_minutes:
                winner = "ES" if t_es.entry_time < t_nq.entry_time else "NQ"
                reason = f"earlier ({abs(delta_min):.0f}m lead)"
            else:
                winner = "NQ" if nq_score > es_score else "ES"
                reason = "same-bar leader_score"

            if verbose:
                print(
                    f"   ⚖️  [Cross-Index {d}] ES {t_es.direction}@{t_es.entry_time.strftime('%H:%M')} [{es_det}] "
                    f"vs NQ {t_nq.direction}@{t_nq.entry_time.strftime('%H:%M')} [{nq_det}] "
                    f"--> WINNER: {winner} ({reason})"
                )

            if winner == "ES":
                blocked_for_nq[d] = ("ES", t_es.entry_time)
            else:
                blocked_for_es[d] = ("NQ", t_nq.entry_time)

        return blocked_for_es, blocked_for_nq

    # ------------------------------------------------------------------
    # 2. Market Regime Overrides (ATH Regime)
    # ------------------------------------------------------------------
    def detect_ath_bullish_regime(
        self,
        ctx: BarContext,
        price: float,
        t_4h: str,
        t_1h: str,
        t_15m: str,
        sec_4h: str,
        sec_1h: str,
        sec_15m: str,
    ) -> bool:
        if not self.config.enable_ath_regime:
            return False

        ny_open_ts = ctx.timestamp.replace(hour=9, minute=30, second=0, microsecond=0)
        overhead_htf_bsl_pools = [
            tp for tp in ctx.target_pools
            if tp["pool_type"] == "BSL"
               and float(tp["price"]) > price
               and any(
                k in str(tp["target_type"]).upper() for k in ("4H_POOL", "EQUAL_HL_4H", "1H_POOL", "EQUAL_HL_1H"))
               and tp.get("creation_time", ny_open_ts) < ny_open_ts
        ]
        has_recent_overhead_htf_bsl = any(
            (ctx.timestamp - tp["creation_time"]) <= pd.Timedelta(days=30)
            for tp in overhead_htf_bsl_pools
            if "creation_time" in tp
        )
        has_close_overhead_htf_bsl = any(
            (float(tp["price"]) - price) <= (15.0 if ctx.symbol == "ES" else 120.0) * self.point_scale
            for tp in overhead_htf_bsl_pools
        )
        is_true_ath_overhead = (not has_recent_overhead_htf_bsl) and (not has_close_overhead_htf_bsl)

        return (
            ctx.htf_trends.get("ath_regime") == "ACTIVE"
            and is_true_ath_overhead
            and t_4h == "BULLISH"
            and t_1h == "BULLISH"
            and t_15m == "BULLISH"
            and sec_4h == "BULLISH"
            and sec_1h == "BULLISH"
            and sec_15m == "BULLISH"
        )

    def check_ath_short_block(
        self,
        direction: str,
        is_ath_bullish_regime: bool,
    ) -> Optional[str]:
        if self.config.enable_ath_regime and direction == "SHORT" and is_ath_bullish_regime:
            return (
                "ATH + Dual-Index HTF-Bullish Regime active (ES & NQ 4H/1H/15m BULLISH): "
                "Counter-trend Bearish SMT shorts are forbidden at ATH."
            )
        return None

    def evaluate_ath_swept_continuation(
        self,
        ctx: BarContext,
        direction: str,
        is_ath_bullish_regime: bool,
        has_intraday_post_open_smt: bool,
        counter_events: List[Dict[str, Any]],
        inverted_1m_fvg_desc: str,
        trigger_desc: str,
    ) -> Optional[Tuple[bool, str, str, int, List[FairValueGap], str, str]]:
        if not (
            self.config.enable_ath_regime
            and direction == "LONG"
            and is_ath_bullish_regime
            and ctx.liquidity_taken_level in ("MEDIUM", "HIGH")
        ):
            return None

        if has_intraday_post_open_smt and (counter_events or inverted_1m_fvg_desc):
            retrace_label = (
                inverted_1m_fvg_desc
                if inverted_1m_fvg_desc
                else f"1m Counter-{counter_events[-1]['kind']} at {counter_events[-1]['close_time'].strftime('%H:%M')}"
            )
            detail = (
                f"ATH + Dual-Index HTF-Bullish Regime: {retrace_label} "
                f"+ Confirmed 1m Bullish SMT + {trigger_desc}"
            )
            return True, "ATH_SMT_CONTINUATION", detail, 3, [], trigger_desc, ""

        return (
            False,
            "NONE",
            "",
            0,
            [],
            trigger_desc,
            "ATH regime with London BSL already swept requires 1m FVG inversion/counter-break + confirmed 1m Bullish SMT.",
        )

    def evaluate_ath_fallback_continuation(
        self,
        direction: str,
        is_ath_bullish_regime: bool,
        has_intraday_post_open_smt: bool,
        counter_events: List[Dict[str, Any]],
        inverted_1m_fvg_desc: str,
        trigger_desc: str,
    ) -> Optional[Tuple[bool, str, str, int, List[FairValueGap], str, str]]:
        if not (
            self.config.enable_ath_regime
            and direction == "LONG"
            and is_ath_bullish_regime
            and has_intraday_post_open_smt
            and (counter_events or inverted_1m_fvg_desc)
        ):
            return None

        retrace_label = (
            inverted_1m_fvg_desc
            if inverted_1m_fvg_desc
            else f"1m Counter-{counter_events[-1]['kind']} at {counter_events[-1]['close_time'].strftime('%H:%M')}"
        )
        detail = (
            f"ATH + Dual-Index HTF-Bullish Regime: {retrace_label} "
            f"+ Confirmed 1m Bullish SMT + {trigger_desc}"
        )
        return True, "ATH_SMT_CONTINUATION", detail, 3, [], trigger_desc, ""

    # ------------------------------------------------------------------
    # 3. Exhaustion & Anti-Chasing Filters
    # ------------------------------------------------------------------
    def check_smt_anti_chasing(
        self,
        ctx: BarContext,
        direction: str,
        confirm_event: Dict[str, Any],
        stop_loss_points: float,
    ) -> Tuple[bool, str]:
        if not self.config.enable_anti_chasing:
            return True, ""

        recent_6 = history_tail(ctx, 6)
        if direction == "LONG":
            dist_from_manipulation = ctx.close - float(recent_6["low"].min())
        else:
            dist_from_manipulation = float(recent_6["high"].max()) - ctx.close

        # Immediate 1m IFVG_BOS on NQ (e.g., Oct 26 09:40) is an impulse reversal entry, not a late chase;
        # ES keeps the 1.5x cap so ES rejects 09:40 at 12.50 pts and hands the trade to NQ.
        is_immediate_nq_ifvg = (ctx.symbol == "NQ" and confirm_event.get("kind") == "IFVG_BOS")
        if is_immediate_nq_ifvg or dist_from_manipulation <= (stop_loss_points * 1.5):
            return True, ""

        return (
            False,
            f"Intraday SMT present, but price already moved {dist_from_manipulation:.2f} pts from manipulation extreme (> {stop_loss_points * 1.5:.2f} pts).",
        )

    def check_exhaustion_leg_filter(
        self,
        ctx: BarContext,
        direction: str,
        price: float,
        dir_exhaustion: str,
        is_synthetic_short_df: bool,
        t_hm: str,
        trigger_desc: str,
        retrace_type: str,
    ) -> Optional[str]:
        if not self.config.enable_exhaustion_filter:
            return None

        if dir_exhaustion == "HIGH" and not is_synthetic_short_df:
            ny_open_ts = ctx.timestamp.replace(hour=9, minute=30, second=0, microsecond=0)
            rth_df = history_rows(ctx, lo=ny_open_ts)
            rth_high = float(rth_df["high"].max()) if not rth_df.empty else price
            rth_low = float(rth_df["low"].min()) if not rth_df.empty else price
            rth_range = rth_high - rth_low
            max_exhaustion_leg_pts = (18.0 if ctx.symbol == "ES" else 150.0) * self.point_scale

            if direction == "SHORT":
                dist_below_high = rth_high - price
                if rth_range >= max_exhaustion_leg_pts and dist_below_high >= (max_exhaustion_leg_pts * 0.75):
                    return (
                        f"[{t_hm}] SHORT ({trigger_desc}, {retrace_type}) -> Rejected: HIGH liquidity exhaustion "
                        f"+ large downside expansion leg already completed ({rth_range:.2f} pts drop from RTH high {rth_high:.2f}; "
                        f"currently {dist_below_high:.2f} pts below high)."
                    )
            else:
                dist_above_low = price - rth_low
                if rth_range >= max_exhaustion_leg_pts and dist_above_low >= (max_exhaustion_leg_pts * 0.75):
                    return (
                        f"[{t_hm}] LONG ({trigger_desc}, {retrace_type}) -> Rejected: HIGH liquidity exhaustion "
                        f"+ large upside expansion leg already completed ({rth_range:.2f} pts rally from RTH low {rth_low:.2f}; "
                        f"currently {dist_above_low:.2f} pts above low)."
                    )
        return None

    def check_counter_trend_distant_target_filter(
            self,
            direction: str,
            retrace_type: str,
            t_15m: str,
            htf_aligned_count: int,
            target_info: Dict[str, Any],
    ) -> Optional[str]:
        """
        Rejects pure 1m counter-5m SMT reversals (`SMT_REVERSAL_MODEL`) when 15m is
        also against the trade, HTF is not aligned (< 2 aligned), FullTP is >= 3.0R,
        and even the FIRST available target (TP1 or FullTP) is >= 2.0R away.
        """
        if not (self.config.enable_discretionary_targets and self.config.enable_exhaustion_filter):
            return None

        wanted_bias = "BULLISH" if direction == "LONG" else "BEARISH"
        is_15m_opposite = t_15m not in (wanted_bias, "NEUTRAL")
        planned_rr = float(target_info.get("rr", 0.0))
        partials = target_info.get("partial_targets", [])
        first_target_rr = float(partials[0]["rr"]) if partials else planned_rr

        if (
                retrace_type == "SMT_REVERSAL_MODEL"
                and is_15m_opposite
                and htf_aligned_count < 2
                and planned_rr >= 3.00
                and first_target_rr >= 2.00
        ):
            return (
                f"Counter-trend 1m SMT reversal against {t_15m} 15m/5m structure with mixed/opposing HTF "
                f"({htf_aligned_count}/3 aligned) and no nearby partial (< 2.00R; first target at "
                f"{first_target_rr:.2f}R, FullTP at {planned_rr:.2f}R -> {target_info['target_type']})."
            )
        return None

    def check_laggard_index_smt_filter(
            self,
            direction: str,
            retrace_type: str,
            trend_5m: str,
            sec_trend_5m: str,
    ) -> Optional[str]:
        """
        Zero-lookahead leader-vs-laggard gate:
        Rejects a counter-5m `SMT_REVERSAL_MODEL` entry on the lagging index
        when the companion index's 5m structure is already aligned in the trade direction.
        """
        if not self.config.enable_cross_index_exclusivity:
            return None

        wanted_bias = "BULLISH" if direction == "LONG" else "BEARISH"
        if (
                retrace_type == "SMT_REVERSAL_MODEL"
                and trend_5m != wanted_bias
                and sec_trend_5m == wanted_bias
        ):
            return (
                f"Laggard index block: primary 5m is still {trend_5m} while companion index "
                f"5m is already {sec_trend_5m} (defer counter-5m SMT entry to leading index)."
            )
        return None

    def check_weaker_index_smt_reversal(
            self,
            direction: str,
            retrace_type: str,
            htf_trends: Tuple[str, str, str],
            sec_htf_trends: Tuple[str, str, str],
            symbol: str,
            dir_intraday_smts: List[Dict[str, Any]],
    ) -> Optional[str]:
        """
        Weaker-index block for `SMT_REVERSAL_MODEL`: when the companion index has MORE of its
        4H/1H/15m trends aligned with the trade direction AND the companion is the index that
        HELD in every post-open SMT behind the reversal (the primary was the one that swept),
        the companion leads on both structure and SMT, so the trade belongs on the companion
        after its own structure break.

        Oct 19 ES long (ES swept London SSL, NQ held; NQ 1H/15m bullish vs ES 0/3) is rejected;
        Oct 13 ES short and Sep 29 NQ long trade the index that held and pass.
        Zero lookahead: trends come from closed candles and SMTs are confirmed and active now.
        """
        if not self.config.enable_cross_index_exclusivity:
            return None
        wanted_bias = "BULLISH" if direction == "LONG" else "BEARISH"
        if retrace_type == "SMT_REVERSAL_MODEL" and dir_intraday_smts:
            own = sum(1 for b in htf_trends if b == wanted_bias)
            comp = sum(1 for b in sec_htf_trends if b == wanted_bias)
            primary_swept_all = all(ev.get("sweep_asset") == symbol for ev in dir_intraday_smts)
            if comp > own and primary_swept_all:
                fmt = lambda t: "/".join(f"{lbl}={v}" for lbl, v in zip(("4H", "1H", "15m"), t))
                companion = "NQ" if symbol == "ES" else "ES"
                return (
                    f"Weaker-index block: {companion} is the leader for this {direction} - it held while "
                    f"{symbol} swept the liquidity in every post-open {wanted_bias.title()} SMT, and its HTF "
                    f"structure is stronger ({comp}/3 {wanted_bias} vs {own}/3; {companion} {fmt(sec_htf_trends)}, "
                    f"{symbol} {fmt(htf_trends)}). The {direction} belongs on {companion} after its own structure break."
                )
        return None

    def check_dual_index_5m_alignment(
            self,
            direction: str,
            retrace_type: str,
            trend_5m: str,
            sec_trend_5m: str,
            symbol: str,
            desync_since: Optional[pd.Timestamp] = None,
            dir_smt_events: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[str]:
        """
        Dual-index 5m alignment gate for trend-continuation (Model 1) entries.

        A 5m continuation trade is only valid when BOTH ES and NQ are 5m-aligned in the
        trade direction. If the companion index is not (NEUTRAL or opposite), the trade is
        rejected unless the divergence itself is explained by an SMT that:
          1. formed at/after the moment the two indices' 5m trends went out of sync
             (`desync_since`); SMTs that predate the desync, e.g. pre-market 1h/4h SMTs,
             only strengthen bias and never unlock an entry; and
          2. was confirmed by an MSS on the index being traded (`symbol`).
        `SMT_REVERSAL_MODEL` is exempt (it has its own leader-vs-laggard gate).

        Examples: Oct 6 ES 09:40 (5min SMT 09:35, MSS on ES) and Oct 21 ES 09:42 (1min SMT
        09:40, MSS on ES) pass; Oct 9 ES 10:06 (1min SMT 10:05 confirmed on NQ) and Oct 9
        NQ 10:10 (only 1h/4h SMTs formed before the 09:59 desync) are rejected.

        Zero lookahead: `sec_trend_5m` and `desync_since` come from closed 5m candles at
        this bar, and `dir_smt_events` are SMTs already confirmed and active at this bar.
        """
        if not self.config.enable_dual_index_5m_alignment:
            return None
        if retrace_type == "SMT_REVERSAL_MODEL":
            return None

        wanted_bias = "BULLISH" if direction == "LONG" else "BEARISH"
        if trend_5m != wanted_bias or sec_trend_5m == wanted_bias:
            return None

        if desync_since is not None:
            for ev in dir_smt_events or []:
                ev_time = ev.get("time")
                if (
                        ev_time is not None
                        and pd.Timestamp(ev_time) >= desync_since
                        and ev.get("confirmation_asset") == symbol
                ):
                    return None

        since_str = desync_since.strftime("%H:%M") if desync_since is not None else "n/a"
        return (
            f"Dual-index 5m misalignment: primary 5m is {trend_5m} but companion index 5m is "
            f"{sec_trend_5m} (out of sync since {since_str}), and no {wanted_bias.title()} SMT formed "
            f"after the desync was confirmed on {symbol} (5m continuation requires BOTH ES and NQ 5m {wanted_bias})."
        )

    TWO_SIDED_MAX_FLIPS = 1

    def check_two_sided_session(
            self,
            session_smts: List[Tuple[pd.Timestamp, str]],
    ) -> Optional[str]:
        """
        Two-sided session filter (experience rule).

        `session_smts` holds (confirmation_time, "Bullish"/"Bearish") for every intraday
        post-09:30 SMT confirmed so far today. One flip of SMT bias is the normal model
        (manipulation one way, then the real move). Once bias has flipped twice or more,
        the market has manipulated both sides and is consolidating inside the NY range,
        so any further entry is a coin-flip and the day is called.

        Oct 23 (bear 09:35 -> bull 09:56 -> bear 10:06 -> bull 10:08: 3 flips) and Oct 27
        (bear -> bull -> bear: 2 flips) are rejected; every journal trade had <= 1 flip.
        Zero lookahead: only SMTs whose confirmation candle has closed are listed.
        """
        if not self.config.enable_two_sided_session_filter or not session_smts:
            return None
        seq: List[Tuple[str, pd.Timestamp]] = []
        for conf_t, bias in sorted(session_smts, key=lambda x: x[0]):
            if not seq or seq[-1][0] != bias:
                seq.append((bias, conf_t))
        flips = len(seq) - 1
        if flips <= self.TWO_SIDED_MAX_FLIPS:
            return None
        path = " -> ".join(f"{b} {t.strftime('%H:%M')}" for b, t in seq)
        return (
            f"Two-sided session: post-open SMT bias already flipped {flips} times ({path}); "
            f"both sides have been manipulated inside the NY range, so the session is choppy - stand aside."
        )

    SIGNIFICANT_SMT_TIERS = ("SESSION", "4h", "1h", "15min", "5min")

    def check_significant_reversal_smt(
            self,
            retrace_type: str,
            dir_intraday_smts: List[Dict[str, Any]],
    ) -> Optional[str]:
        """An SMT reversal needs a significant post-open SMT behind it: one that raided session or
        >= 5m liquidity, or the NY session high/low so far. A 1m SMT on a random 1m high/low inside
        the range is noise (Oct 30 ES 09:58: NQ swept a 09:52 1m low at 28755.50 while the session
        low was 28668.25). Sep 29 (NY low 7739.00) and Oct 14 (5m 08:50 high 30639.00) qualify."""
        if not self.config.enable_significant_smt_filter or retrace_type != "SMT_REVERSAL_MODEL":
            return None
        for ev in dir_intraday_smts:
            tier = str(ev.get("swept_liq_tier") or ev.get("timeframe") or "")
            if tier in self.SIGNIFICANT_SMT_TIERS or ev.get("swept_5m_swing") or ev.get("swept_ny_extreme"):
                return None
        desc = "; ".join(
            f"{pd.Timestamp(ev['time']).strftime('%H:%M')} {ev.get('timeframe')} SMT swept "
            f"{ev.get('sweep_asset')} @ {float(ev.get('swept_level', 0.0)):.2f}"
            for ev in dir_intraday_smts
        ) or "none"
        return (
            f"Insignificant SMT: the reversal rests only on 1m SMT(s) that swept a minor 1m swing ({desc}), "
            f"not session / >= 5m liquidity or the NY session high/low."
        )

    # A first partial this far away means there is no nearby liquidity to pay the trade before
    # the full move; same 2.00R "nearby partial" bound as the counter-trend reversal filter.
    MAX_TP1_RR = 2.00

    def check_tp1_too_far(self, target_info: Dict[str, Any]) -> Optional[str]:
        """Reject a plan whose first partial (TP1) sits >= MAX_TP1_RR away (Sep 30 ES 09:45 short:
        the nearest TP1 was a 15m pool at 2.37R). Single-target plans are not partials and pass."""
        if not self.config.enable_tp1_distance_filter:
            return None
        partials = target_info.get("partial_targets") or []
        if not partials:
            return None
        tp1 = min(partials, key=lambda p: float(p["rr"]))
        if float(tp1["rr"]) < self.MAX_TP1_RR:
            return None
        return (
            f"TP1 too far: first partial {tp1['target_type']} sits at {float(tp1['rr']):.2f}R "
            f"(>= {self.MAX_TP1_RR:.2f}R); no nearby liquidity pays the trade before FullTP at "
            f"{float(target_info['rr']):.2f}R."
        )

    def check_fomc_day(self, trade_date: Any) -> Optional[str]:
        """Stand aside for the whole New York session on a scheduled FOMC statement day.

        Decided in advance as a risk rule, not fitted to results: around scheduled macro
        announcements, volatility, spreads and slippage rise and price can jump on the release,
        so the fixed-risk execution model (1-tick slippage, structural SL) is least realistic.
        The 14:00 ET statement comes after the 09:40-10:30 entry window, but a trade opened in
        the morning can still be open at the release, and pre-announcement positioning shapes
        the morning session. Runs last, so it only replaces an otherwise valid trade.
        """
        if not self.config.enable_fomc_day_filter:
            return None
        day = pd.Timestamp(trade_date).strftime("%Y-%m-%d")
        release = load_fomc_statement_dates().get(day)
        if release is None:
            return None
        return f"FOMC day: scheduled policy statement at {release} ET; no new entries on statement days."

    def check_bank_holiday(self, trade_date: Any) -> Optional[str]:
        """Stand aside on US bank holidays (Federal Reserve Banks closed).

        Decided in advance as a liquidity rule: with banks and the bond market closed, index
        futures trade on thinner participation, so fills and structure are less representative
        of a normal session.
        """
        if not self.config.enable_bank_holiday_filter:
            return None
        name = load_bank_holidays().get(pd.Timestamp(trade_date).strftime("%Y-%m-%d"))
        if name is None:
            return None
        return f"Bank holiday: {name} (Federal Reserve Banks closed); no new entries on bank holidays."

    def check_news_day(self, trade_date: Any) -> Optional[str]:
        """Stand aside on days with a switched-on high-impact news category (all off by default)."""
        blocked = self.config.blocked_news_categories
        if not blocked:
            return None
        unknown = set(blocked) - set(BLOCKABLE_NEWS_CATEGORIES)
        if unknown:
            raise ValueError(f"Not a blockable news category: {sorted(unknown)}; use {BLOCKABLE_NEWS_CATEGORIES}")
        for ev in news_on(trade_date):
            if ev.category in blocked:
                return (
                    f"News day: {ev.category} ({ev.title} at {ev.hm} ET); "
                    f"this news type is switched off for trading."
                )
        return None

    def check_calendar_day(self, trade_date: Any) -> Optional[str]:
        """All calendar stand-asides in fixed order: FOMC, bank holiday, switched-on news."""
        return self.check_fomc_day(trade_date) or self.check_bank_holiday(trade_date) or self.check_news_day(trade_date)

    NO_RETRACE_TYPES = ("1M_COUNTER_BOS_ONLY",)

    def evaluate_no_retrace_smt_quality(
            self,
            retrace_type: str,
            dir_smt_events: Optional[List[Dict[str, Any]]],
            timestamp: pd.Timestamp,
    ) -> Optional[Tuple[bool, str]]:
        """
        An entry without a proper retracement (no 5m FVG / EQ / OTE mitigated; only a 1m
        counter-BOS pullback) is an EXCEPTION. It may keep its A-tier grade only when an
        intraday SMT (formed today at/after 09:30) raided solid liquidity:
          - a session high/low (SESSION), or a 1h/4h level, or
          - a 15m level that was already in place before the 09:30 open.
        Raiding only 1m/5m liquidity, or a 15m level created after the open, caps it at Grade B.
        E.g. Oct 9 ES 10:12: the 10:10 5min SMT swept NQ's 30995.50 low, a 15m low formed at
        09:45, after the open -> Grade B.
        Returns None when the rule does not apply, else (qualifies, explanation).
        """
        if not self.config.enable_no_retrace_smt_quality or retrace_type not in self.NO_RETRACE_TYPES:
            return None
        ny_open = timestamp.replace(hour=9, minute=30, second=0, microsecond=0)
        best_weak = None
        for ev in dir_smt_events or []:
            ev_time = ev.get("time")
            if ev_time is None or not (ny_open <= pd.Timestamp(ev_time) <= timestamp):
                continue
            tier = str(ev.get("swept_liq_tier") or ev.get("timeframe") or "")
            liq_time = ev.get("swept_liq_time")
            lvl = ev.get("swept_level")
            lvl_str = f"{float(lvl):.2f}" if lvl is not None else "n/a"
            ev_hm = pd.Timestamp(ev_time).strftime("%H:%M")
            asset = ev.get("sweep_asset", "")
            if tier in ("SESSION", "1h", "4h") or (
                    tier == "15min" and liq_time is not None and pd.Timestamp(liq_time) < ny_open
            ):
                liq_desc = tier if tier != "15min" else f"15m (formed {pd.Timestamp(liq_time).strftime('%m-%d %H:%M')})"
                return True, (
                    f"No-Retrace Exception Justified: {ev_hm} SMT raided {liq_desc} liquidity "
                    f"({asset} @ {lvl_str})"
                )
            if best_weak is None:
                if tier == "15min" and liq_time is not None:
                    liq_desc = f"a 15m level formed after the open ({pd.Timestamp(liq_time).strftime('%H:%M')})"
                else:
                    liq_desc = f"only {tier} liquidity"
                best_weak = f"{ev_hm} SMT raided {liq_desc} ({asset} @ {lvl_str})"
        why = best_weak if best_weak is not None else "no intraday SMT formed since the 09:30 open"
        return False, (
            f"No-Retrace Exception Unjustified (capped at Grade B): {why}; needs an SMT on "
            f"session/1h/4h liquidity or a 15m level formed before 09:30"
        )

    # ------------------------------------------------------------------
    # 4. Symbol-Specific Structural SL Heuristics
    # ------------------------------------------------------------------
    def get_stop_loss_parameters(
        self,
        symbol: str,
        direction: str,
        retrace_type: str,
        retrace_pts: int,
        stop_loss_points: float,
        buffer_pts: float,
    ) -> Dict[str, Any]:
        if self.config.enable_symbol_sl_heuristics:
            # Allow structural Stop-Losses up to 102.0 pts on NQ whenever backed by a 3-point
            # 5m FVG/EQ or SMT entry model (regardless of whether liquidity exhaustion is LOW, MEDIUM, or HIGH).
            if symbol == "NQ" and retrace_pts >= 3:
                max_valid_sl: Optional[float] = max(stop_loss_points * 1.6, 102.0 * self.point_scale)
            else:
                max_valid_sl = stop_loss_points * 1.6

            use_tight_smt_peak = (retrace_type == "SMT_REVERSAL_MODEL" and symbol == "ES")
            lookback_bars = 5 if use_tight_smt_peak else 8
            swing_age_min = 5 if use_tight_smt_peak else 12
        else:
            max_valid_sl = None
            lookback_bars = 8
            swing_age_min = 12

        use_exact_cluster_low = (
            self.config.enable_ath_regime
            and symbol == "ES"
            and direction == "LONG"
            and retrace_type == "ATH_SMT_CONTINUATION"
        )
        eff_buf = 0.0 if use_exact_cluster_low else buffer_pts

        return {
            "max_valid_sl": max_valid_sl,
            "lookback_bars": lookback_bars,
            "swing_age_min": swing_age_min,
            "eff_buf": eff_buf,
        }

    # ------------------------------------------------------------------
    # 5. Discretionary Target & Partial Take-Profit Heuristics
    # ------------------------------------------------------------------
    def select_discretionary_target(
            self,
            ctx: BarContext,
            direction: str,
            fill_price: float,
            actual_risk_pts: float,
            all_directional_targets: List[Dict[str, Any]],
            min_rr: float,
            min_tp1_rr: float,
            max_rr: float,
            partial_cut_pct: float,
            enable_partials: bool,
            reward_risk_ratio: float,
            allow_opening_range_target: bool = False,
            allow_exception_tp1: bool = False,
    ) -> Tuple[Optional[Dict[str, Any]], str]:
        # 3. Confirmed NY Opening Range Swing Target (Strictly when 5m + 1m SMT align, e.g., Oct 14 09:51 NQ Short)
        if allow_opening_range_target and ctx.confirmed_swings:
            ny_open_ts = ctx.timestamp.replace(hour=9, minute=30, second=0, microsecond=0)
            if direction == "LONG":
                post_open_highs = [
                    s for s in swings_since(ctx.confirmed_swings, ny_open_ts)
                    if s["type"] == "SwingHigh"
                       and ny_open_ts < s["time"] <= (ctx.timestamp - pd.Timedelta(minutes=6))
                       and float(s["price"]) > fill_price
                ]
                if post_open_highs:
                    best_sh = max(post_open_highs, key=lambda x: x["price"])
                    sh_p = float(best_sh["price"])
                    rr = (sh_p - fill_price) / actual_risk_pts if actual_risk_pts > 0 else 0.0
                    all_directional_targets.append({
                        "price": sh_p,
                        "rr": float(rr),
                        "target_type": f"NY_OPENING_RANGE_HIGH (BSL @ {sh_p:.2f}, formed {best_sh['time'].strftime('%m-%d %H:%M')})",
                        "tier": 2,
                        "priority": 2,
                    })
            else:
                post_open_lows = [
                    s for s in swings_since(ctx.confirmed_swings, ny_open_ts)
                    if s["type"] == "SwingLow"
                       and ny_open_ts < s["time"] <= (ctx.timestamp - pd.Timedelta(minutes=6))
                       and float(s["price"]) < fill_price
                ]
                if post_open_lows:
                    best_sl = min(post_open_lows, key=lambda x: x["price"])
                    sl_p = float(best_sl["price"])
                    rr = (fill_price - sl_p) / actual_risk_pts if actual_risk_pts > 0 else 0.0
                    all_directional_targets.append({
                        "price": sl_p,
                        "rr": float(rr),
                        "target_type": f"NY_OPENING_RANGE_LOW (SSL @ {sl_p:.2f}, formed {best_sl['time'].strftime('%m-%d %H:%M')})",
                        "tier": 2,
                        "priority": 2,
                    })

        eff_tp1_min_rr = 0.55 if allow_exception_tp1 else min_tp1_rr
        full_tp_min_rr = 1.60 if allow_exception_tp1 else (
            max(1.65, min_rr) if enable_partials else min_rr
        )

        prio1_targets = [c for c in all_directional_targets if c["priority"] == 1 and c["rr"] >= 0.25]
        if prio1_targets:
            prio1_targets.sort(key=lambda x: x["rr"])
            closest_prio1 = prio1_targets[0]

            if closest_prio1["rr"] < (eff_tp1_min_rr if enable_partials else min_rr):
                return (
                    None,
                    f"Closest Priority-1 target {closest_prio1['target_type']} only offered "
                    f"{closest_prio1['rr']:.2f}R (< min TP1 {eff_tp1_min_rr:.2f}R); skipping past a major target is forbidden.",
                )

            # MULTI-TP PATH A: Closest Priority-1 pool is in [eff_tp1_min_rr, full_tp_min_rr) -> use as TP1 (30%) and look for FullTP >= 1.60R
            if enable_partials and closest_prio1["rr"] < full_tp_min_rr:
                tp1_cand = closest_prio1
                further_cands = [
                    c for c in all_directional_targets
                    if c["priority"] <= 2
                       and (tp1_cand["rr"] + 0.35) <= c["rr"] <= max_rr
                ]
                further_cands.sort(key=lambda x: (x["rr"], x["priority"]))

                full_tp_cands = [c for c in further_cands if c["rr"] >= full_tp_min_rr]
                if not full_tp_cands:
                    return (
                        None,
                        f"Closest Priority-1 target {tp1_cand['target_type']} offered {tp1_cand['rr']:.2f}R (valid for TP1), "
                        f"but no unbroken FullTP target >= {full_tp_min_rr:.2f}R exists ahead.",
                    )

                full_tp_cands_prio = sorted(full_tp_cands, key=lambda x: (x["priority"], x["rr"]))
                full_tp = dict(full_tp_cands_prio[0])

                mid_cands = [
                    c for c in further_cands
                    if c["priority"] <= 2
                       and (tp1_cand["rr"] + 0.35) <= c["rr"] <= (full_tp["rr"] - 0.35)
                ]
                if not mid_cands and tp1_cand["rr"] >= min_tp1_rr and full_tp["rr"] <= 2.00:
                    higher_prio1 = [
                        c for c in full_tp_cands
                        if c["priority"] == 1 and (full_tp["rr"] + 0.50) <= c["rr"] <= max_rr
                    ]
                    if higher_prio1:
                        mid_cands = [full_tp]
                        full_tp = dict(higher_prio1[0])

                # If there is a wide gap (>= 1.80R) between TP1 and FullTP (e.g. Oct 8 ES Long: TP1 @ 1.23R -> FullTP @ 3.62R),
                # look for an intermediate 15m liquidity pool (such as 7845.00 @ 2.46R) to serve as TP2.
                if not mid_cands and (full_tp["rr"] - tp1_cand["rr"]) >= 1.80:
                    mid_target_rr = 0.5 * (tp1_cand["rr"] + full_tp["rr"])
                    mid_15m_cands = [
                        c for c in all_directional_targets
                        if "15MIN" in c["target_type"].upper()
                           and (tp1_cand["rr"] + 0.80) <= c["rr"] <= (full_tp["rr"] - 0.60)
                    ]
                    mid_15m_cands.sort(key=lambda x: abs(x["rr"] - mid_target_rr))
                    if mid_15m_cands:
                        mid_cands = [mid_15m_cands[0]]

                # If TP1 sacrificed below 0.80R (e.g. 0.57R on Oct 1 NQ Short),
                # strictly require BOTH a valid TP2 (>= 0.95R) and FullTP (>= 1.60R)!
                if tp1_cand["rr"] < min_tp1_rr and not mid_cands:
                    return (
                        None,
                        f"TP1 {tp1_cand['target_type']} is < {min_tp1_rr:.2f}R ({tp1_cand['rr']:.2f}R) "
                        f"and no intermediate Priority-1/2 TP2 exists between TP1 and FullTP.",
                    )

                partial_list: List[Dict[str, Any]] = [
                    {
                        "label": "TP1",
                        "price": float(tp1_cand["price"]),
                        "rr": round(float(tp1_cand["rr"]), 2),
                        "weight": partial_cut_pct,
                        "target_type": tp1_cand["target_type"],
                        "tier": tp1_cand["tier"],
                        "hit": False,
                    }
                ]
                if mid_cands:
                    tp2_cand = mid_cands[0]
                    partial_list.append({
                        "label": "TP2",
                        "price": float(tp2_cand["price"]),
                        "rr": round(float(tp2_cand["rr"]), 2),
                        "weight": partial_cut_pct,
                        "target_type": tp2_cand["target_type"],
                        "tier": tp2_cand["tier"],
                        "hit": False,
                    })

                if len(partial_list) >= 2 and all(
                        self.target_priority_rank(pt["target_type"]) == 1 for pt in partial_list
                ):
                    full_tp["priority"] = 1
                    full_tp["tier"] = 1

                full_tp["partial_targets"] = partial_list
                return full_tp, ""

            # MULTI-TP PATH B (HOMERUN TRADE >= 3.0R TO CLOSEST PRIORITY-1 POOL, e.g., Oct 6 ES Long to 7892.00 @ 3.23R):
            if enable_partials and 3.00 <= closest_prio1["rr"] <= max_rr:
                full_tp = dict(closest_prio1)
                intermediate_15m = [
                    c for c in all_directional_targets
                    if "15MIN" in c["target_type"].upper()
                       and 1.00 <= c["rr"] <= (full_tp["rr"] - 0.50)
                ]
                intermediate_15m.sort(key=lambda x: x["rr"])

                partial_list = []
                if intermediate_15m:
                    tp1_cand = intermediate_15m[0]
                    partial_list.append({
                        "label": "TP1",
                        "price": float(tp1_cand["price"]),
                        "rr": round(float(tp1_cand["rr"]), 2),
                        "weight": partial_cut_pct,
                        "target_type": tp1_cand["target_type"],
                        "tier": tp1_cand["tier"],
                        "hit": False,
                    })
                    tp2_cands = [
                        c for c in intermediate_15m[1:]
                        # TP2 must sit >= 0.44R beyond TP1 (Oct 9 ES: 15m highs 7845.25 @ 1.80R and
                        # 7847.75 @ 2.27R are both valid partials).
                        if c["rr"] >= (tp1_cand["rr"] + 0.44) and c["rr"] <= (full_tp["rr"] - 0.50)
                    ]
                    if tp2_cands:
                        tp2_cand = tp2_cands[0]
                        partial_list.append({
                            "label": "TP2",
                            "price": float(tp2_cand["price"]),
                            "rr": round(float(tp2_cand["rr"]), 2),
                            "weight": partial_cut_pct,
                            "target_type": tp2_cand["target_type"],
                            "tier": tp2_cand["tier"],
                            "hit": False,
                        })

                full_tp["partial_targets"] = partial_list
                return full_tp, ""

        # SINGLE-TP PATH: Closest major target already offers >= 1.60R (e.g., Oct 13 ES @ 2.32R, Oct 14 NQ @ 2.04R, Oct 21 ES @ 1.67R, Oct 26 NQ @ 2.35R)
        valid_candidates = [
            c for c in all_directional_targets
            if c["priority"] <= 2 and full_tp_min_rr <= c["rr"] <= max_rr
        ]
        if valid_candidates:
            valid_candidates.sort(key=lambda x: (x["priority"], x["rr"]))
            best = dict(valid_candidates[0])
            best["partial_targets"] = []

            # When no intermediate Priority-1 pool exists before FullTP (e.g. Oct 26 NQ Short @ 09:40 to 29072.75 @ 2.35R,
            # or Oct 21 ES Short @ 09:42 to 7757.25 @ 1.67R), check if an unbroken NY Opening Range Low/High sits ahead
            # with >= 0.80R room to FullTP. Use body closure (min/max of open, close) when >= 0.70R, or wick if body < 0.70R.
            if enable_partials and history_len(ctx) >= 25:
                ny_open_ts = ctx.timestamp.replace(hour=9, minute=30, second=0, microsecond=0)
                or_cutoff_ts = ctx.timestamp - pd.Timedelta(minutes=5)
                or_df = history_rows(ctx, lo=ny_open_ts, hi=or_cutoff_ts)
                post_open_df = history_rows(ctx, lo=ny_open_ts, hi=ctx.timestamp, hi_inclusive=False)
                if not or_df.empty:
                    if direction == "SHORT":
                        or_ts = or_df["low"].idxmin()
                        wick_p = float(or_df["low"].min())
                        bar = or_df.loc[or_ts] if or_ts in or_df.index else None  # or_df rows are a subset of the history
                        body_p = float(min(bar["open"], bar["close"])) if bar is not None else wick_p
                        after_or_df = post_open_df[post_open_df.index > or_ts]
                        unbroken_or = after_or_df.empty or float(after_or_df["low"].min()) >= wick_p

                        body_rr = (fill_price - body_p) / actual_risk_pts if actual_risk_pts > 0 else 0.0
                        wick_rr = (fill_price - wick_p) / actual_risk_pts if actual_risk_pts > 0 else 0.0
                        or_p, or_rr = (body_p, body_rr) if body_rr >= 0.70 else (wick_p, wick_rr)

                        if unbroken_or and 0.70 <= or_rr <= 1.25 and (best["rr"] - or_rr) >= 0.80:
                            best["partial_targets"] = [{
                                "label": "TP1",
                                "price": or_p,
                                "rr": round(float(or_rr), 2),
                                "weight": partial_cut_pct,
                                "target_type": f"NY_OPENING_RANGE_LOW (SSL @ {or_p:.2f}, formed {or_ts.strftime('%m-%d %H:%M')})",
                                "tier": 2,
                                "hit": False,
                            }]
                    else:
                        or_ts = or_df["high"].idxmax()
                        wick_p = float(or_df["high"].max())
                        bar = or_df.loc[or_ts] if or_ts in or_df.index else None  # or_df rows are a subset of the history
                        body_p = float(max(bar["open"], bar["close"])) if bar is not None else wick_p
                        after_or_df = post_open_df[post_open_df.index > or_ts]
                        unbroken_or = after_or_df.empty or float(after_or_df["high"].max()) <= wick_p

                        body_rr = (body_p - fill_price) / actual_risk_pts if actual_risk_pts > 0 else 0.0
                        wick_rr = (wick_p - fill_price) / actual_risk_pts if actual_risk_pts > 0 else 0.0
                        or_p, or_rr = (body_p, body_rr) if body_rr >= 0.70 else (wick_p, wick_rr)

                        if unbroken_or and 0.70 <= or_rr <= 1.25 and (best["rr"] - or_rr) >= 0.80:
                            best["partial_targets"] = [{
                                "label": "TP1",
                                "price": or_p,
                                "rr": round(float(or_rr), 2),
                                "weight": partial_cut_pct,
                                "target_type": f"NY_OPENING_RANGE_HIGH (BSL @ {or_p:.2f}, formed {or_ts.strftime('%m-%d %H:%M')})",
                                "tier": 2,
                                "hit": False,
                            }]

            # Partials are taken whenever valid ones exist, regardless of FullTP RR. HTF pools always
            # outrank 15m liquidity, but when nothing else sits before FullTP, unbroken 15m pools serve
            # as partials under the same rules as the homerun path: TP1 >= min TP1 RR, TP2 >= TP1 + 0.44R,
            # and every partial >= 0.50R short of FullTP (e.g. Oct 9 ES 10:12: 15m 7845.125 @ 0.81R
            # before the London high @ 1.82R).
            if enable_partials and not best["partial_targets"]:
                inter_15m = sorted(
                    (
                        c for c in all_directional_targets
                        if "15MIN" in c["target_type"].upper()
                           and min_tp1_rr <= c["rr"] <= (best["rr"] - 0.50)
                    ),
                    key=lambda x: x["rr"],
                )
                if inter_15m:
                    chosen = [inter_15m[0]]
                    tp2_pool = [c for c in inter_15m[1:] if c["rr"] >= (chosen[0]["rr"] + 0.44)]
                    if tp2_pool:
                        chosen.append(tp2_pool[0])
                    best["partial_targets"] = [
                        {
                            "label": f"TP{i + 1}",
                            "price": float(c["price"]),
                            "rr": round(float(c["rr"]), 2),
                            "weight": partial_cut_pct,
                            "target_type": c["target_type"],
                            "tier": c["tier"],
                            "hit": False,
                        }
                        for i, c in enumerate(chosen)
                    ]

            return best, ""

        # Fallback: Tier-2 lower-TF targets (regular 15MIN_POOL, priority == 3).
        # Passed to grade_setup() strictly as Grade B so Grade A/A+ logs the full
        # Grade B rejection (15m target + exhaustion/HTF cons) while Allow Grade B tracks them.
        if self.config.enable_grading:
            tier2_candidates = [
                c for c in all_directional_targets
                if c["priority"] == 3 and full_tp_min_rr <= c["rr"] <= max_rr
            ]
            if tier2_candidates:
                tier2_candidates.sort(key=lambda x: x["rr"])
                best = dict(tier2_candidates[0])
                best["partial_targets"] = []
                return best, ""

        if history_len(ctx) < 25:
            default_tp = (
                fill_price + (actual_risk_pts * reward_risk_ratio)
                if direction == "LONG"
                else fill_price - (actual_risk_pts * reward_risk_ratio)
            )
            return {
                "price": float(default_tp),
                "rr": float(reward_risk_ratio),
                "target_type": f"SYNTHETIC_DEFAULT_RR @ {default_tp:.2f}",
                "tier": 1,
                "priority": 1,
                "partial_targets": [],
            }, ""

        if all_directional_targets:
            best_rr = min(all_directional_targets, key=lambda x: abs(x["rr"] - 2.0))
            return (
                None,
                f"No unbroken target inside [{full_tp_min_rr:.2f}R, {max_rr:.2f}R] "
                f"(closest candidate was {best_rr['target_type']} at {best_rr['rr']:.2f}R).",
            )
        return None, "No unbroken Session/HTF target pools remaining ahead in trade direction."

    # ------------------------------------------------------------------
    # 6. Whole-Contract Sizing & Partial Lot Quantization
    # ------------------------------------------------------------------
    def calculate_contracts(
        self,
        portfolio: Portfolio,
        symbol: str,
        actual_risk_pts: float,
        use_dynamic_sizing: bool,
        quantity: int,
        risk_per_trade_pct: float,
        partial_cut_pct: float,
        num_partials: int = 0,
    ) -> Tuple[float, str, int, str]:
        """
        Sizes positions to match TradingView whole-contract execution:
        1. Tries whole standard contracts (ES / NQ) within ($800, $1,100] as long as there are enough
           whole contracts to split across all partial targets (`chosen_std > num_partials`).
        2. Otherwise falls back to Micro contracts (MES / MNQ).
        3. On 3-target setups (`num_partials == 2`, 30%/30%/40%), if `chosen_micro` would force an equal
           lot split where FullTP has no majority over TP1 (e.g., 6 MNQ -> 2 / 2 / 2), bumps by +1 Micro
           (to 7 MNQ -> 2 / 2 / 3) if risk stays <= $1,200.
        """
        clean_sym = symbol.upper()
        if not use_dynamic_sizing or actual_risk_pts <= 0:
            lots = max(1, int(quantity))
            return float(lots), f"{lots} {clean_sym}", lots, clean_sym

        target_risk = 100_000.0 * risk_per_trade_pct  # $1,000.00
        min_acceptable_risk = target_risk * 0.80  # $800.00
        max_acceptable_risk = target_risk * 1.10  # $1,100.00

        std_point_val = portfolio.get_point_value(clean_sym)
        std_unit_risk = actual_risk_pts * std_point_val
        if std_unit_risk <= 0:
            lots = max(1, int(quantity))
            return float(lots), f"{lots} {clean_sym}", lots, clean_sym

        low_std = int(target_risk // std_unit_risk)
        high_std = low_std + 1

        low_std_risk = low_std * std_unit_risk
        high_std_risk = high_std * std_unit_risk

        chosen_std: Optional[int] = None
        if low_std >= 1 and low_std_risk > min_acceptable_risk:
            if high_std_risk <= max_acceptable_risk and abs(high_std_risk - target_risk) < abs(
                low_std_risk - target_risk
            ):
                chosen_std = high_std
            else:
                chosen_std = low_std
        elif high_std >= 1 and high_std_risk <= max_acceptable_risk and high_std_risk > min_acceptable_risk:
            chosen_std = high_std

        if self.config.enable_partial_lot_quantization:
            # Ensure standard contract count can support whole-contract partial exits on TradingView
            if chosen_std is not None and chosen_std > num_partials:
                if num_partials == 2:
                    tp1_l = max(1, int(round(chosen_std * partial_cut_pct)))
                    tp2_l = max(1, int(round(chosen_std * partial_cut_pct)))
                    full_l = chosen_std - tp1_l - tp2_l
                    if full_l >= tp1_l:
                        return float(chosen_std), f"{chosen_std} {clean_sym}", chosen_std, clean_sym
                else:
                    return float(chosen_std), f"{chosen_std} {clean_sym}", chosen_std, clean_sym
        else:
            if chosen_std is not None:
                return float(chosen_std), f"{chosen_std} {clean_sym}", chosen_std, clean_sym

        # Fallback to Micro contracts (MES = 0.1 ES, MNQ = 0.1 NQ)
        micro_sym = f"M{clean_sym}" if not clean_sym.startswith("M") else clean_sym
        micro_unit_risk = std_unit_risk * 0.10

        low_micro = int(target_risk // micro_unit_risk)
        high_micro = low_micro + 1

        low_micro_risk = low_micro * micro_unit_risk
        high_micro_risk = high_micro * micro_unit_risk

        if low_micro >= 1 and low_micro_risk > min_acceptable_risk:
            if high_micro_risk <= max_acceptable_risk and abs(high_micro_risk - target_risk) < abs(
                low_micro_risk - target_risk
            ):
                chosen_micro = high_micro
            else:
                chosen_micro = low_micro
        elif high_micro_risk <= max_acceptable_risk:
            chosen_micro = max(1, high_micro)
        else:
            chosen_micro = max(1, low_micro)

        # TradingView 3-target whole-contract rule: avoid 2/2/2 equal split on 6 MNQ when 7 MNQ (2/2/3) keeps FullTP majority
        if self.config.enable_partial_lot_quantization and num_partials == 2 and chosen_micro >= 3:
            tp1_m = max(1, int(round(chosen_micro * partial_cut_pct)))
            tp2_m = max(1, int(round(chosen_micro * partial_cut_pct)))
            full_m = chosen_micro - tp1_m - tp2_m
            if full_m <= tp1_m and (chosen_micro + 1) * micro_unit_risk <= target_risk * 1.20:
                chosen_micro += 1

        std_equiv_qty = round(chosen_micro * 0.10, 2)
        return std_equiv_qty, f"{chosen_micro} {micro_sym}", chosen_micro, micro_sym

    def quantize_partial_lots(
        self,
        partial_targets_list: List[Dict[str, Any]],
        total_int_lots: int,
        unit_sym: str,
        partial_cut_pct: float,
    ) -> None:
        if not self.config.enable_partial_lot_quantization:
            return

        # Quantize partial exits to exact whole TradingView contracts (e.g., 7 MNQ -> 2 / 2 / 3 MNQ)
        if len(partial_targets_list) == 1 and total_int_lots >= 2:
            tp1_lots = max(1, min(total_int_lots - 1, int(round(total_int_lots * partial_cut_pct))))
            partial_targets_list[0]["lots"] = tp1_lots
            partial_targets_list[0]["unit_sym"] = unit_sym
            partial_targets_list[0]["weight"] = tp1_lots / float(total_int_lots)
        elif len(partial_targets_list) == 2 and total_int_lots >= 3:
            tp1_lots = max(1, int(round(total_int_lots * partial_cut_pct)))
            tp2_lots = max(1, int(round(total_int_lots * partial_cut_pct)))
            if tp1_lots + tp2_lots >= total_int_lots:
                tp1_lots = 1
                tp2_lots = 1
            partial_targets_list[0]["lots"] = tp1_lots
            partial_targets_list[0]["unit_sym"] = unit_sym
            partial_targets_list[0]["weight"] = tp1_lots / float(total_int_lots)
            partial_targets_list[1]["lots"] = tp2_lots
            partial_targets_list[1]["unit_sym"] = unit_sym
            partial_targets_list[1]["weight"] = tp2_lots / float(total_int_lots)

    # ------------------------------------------------------------------
    # 7. Setup Grading & Quality Gate
    # ------------------------------------------------------------------
    @staticmethod
    def grade_setup(
            direction: str,
            target_info: Dict[str, Any],
            retracement_type: str,
            retracement_pts: int,
            has_smt: bool,
            has_macro_sweep: bool,
            has_structural_sweep: bool,
            htf_trends: Dict[str, str],
            liquidity_taken_level: str,
            has_cross_index_htf_smt_alignment: bool = False,
    ) -> Tuple[str, int, List[str], List[str]]:
        score = 0
        pros: List[str] = []
        cons: List[str] = []

        prio = int(target_info.get("priority", 1))
        if prio == 1:
            score += 3
            pros.append(f"Tier-1 Primary Target ({target_info['target_type']}, RR={target_info['rr']:.2f})")
        elif prio == 2:
            score += 2
            pros.append(f"Intraday / 15m Equal H/L Target ({target_info['target_type']}, RR={target_info['rr']:.2f})")
        else:
            score += 1
            cons.append(f"Tier-2 Lower-TF Target ({target_info['target_type']}, RR={target_info['rr']:.2f})")

        score += retracement_pts
        if retracement_pts >= 3:
            pros.append(f"Strong Entry / Retracement Model ({retracement_type})")
        elif retracement_pts == 2:
            pros.append("5m Fibonacci OTE Retracement")
        else:
            cons.append("1m Counter-BOS Pullback Only (No 5m FVG/EQ Mitigated)")

        if has_smt:
            score += 2
            pros.append("Confirmed SMT Divergence Catalyst")
        elif has_macro_sweep:
            score += 2
            pros.append("Macro Session Liquidity Sweep Catalyst")
        elif has_structural_sweep:
            score += 1
            pros.append("HTF Structural Liquidity Sweep Catalyst")
        else:
            score -= 1
            cons.append("No Prior Opposite-Side Sweep / SMT Manipulation")

        wanted_bias = "BULLISH" if direction == "LONG" else "BEARISH"
        t_4h = htf_trends.get("4h", "NEUTRAL")
        t_1h = htf_trends.get("1h", "NEUTRAL")
        t_15m = htf_trends.get("15min", "NEUTRAL")

        aligned_count = sum(1 for t_bias in (t_4h, t_1h, t_15m) if t_bias == wanted_bias)
        neutral_count = sum(1 for t_bias in (t_4h, t_1h, t_15m) if t_bias == "NEUTRAL")

        if aligned_count >= 2 or neutral_count == 3:
            score += 2
            pros.append(f"HTF Structure Aligned (4H={t_4h}, 1H={t_1h}, 15m={t_15m})")
        elif aligned_count == 1 and has_cross_index_htf_smt_alignment:
            score += 2
            pros.append(
                f"HTF Structure Aligned via Confirmed 1H/4H SMT & Companion HTF MSS (4H={t_4h}, 1H={t_1h}, 15m={t_15m})")
        elif aligned_count == 1:
            score += 1
            cons.append(f"Mixed HTF Structure (4H={t_4h}, 1H={t_1h}, 15m={t_15m})")
        elif has_smt or "WEEKEND_GAP" in target_info["target_type"]:
            score += 1
            cons.append(
                f"Counter-HTF on Primary Index (4H={t_4h}, 1H={t_1h}, 15m={t_15m} — Overridden by Confirmed Cross-Index SMT)"
            )
        else:
            score -= 1
            cons.append(f"Counter-HTF Structure (4H={t_4h}, 1H={t_1h}, 15m={t_15m})")

        if liquidity_taken_level == "HIGH":
            score -= 1 if has_smt else 3
            cons.append("High Cross-Index Session/HTF Liquidity Already Taken Prior to Entry")
        elif liquidity_taken_level == "MEDIUM":
            pros.append("Medium Pre-Entry Liquidity Taken (Primary Targets Intact)")
        else:
            pros.append("Low Pre-Entry Liquidity Exhaustion (Clean Draw Ahead)")

        if prio >= 3:
            grade = "B"
        elif liquidity_taken_level == "HIGH" and not has_smt:
            grade = "B"
        elif liquidity_taken_level == "HIGH" and has_smt:
            grade = "A" if score >= 5 else "B"
        elif score >= 9 and prio == 1:
            grade = "A+"
        elif score >= 7 and prio <= 2:
            grade = "A/A+"
        elif score >= 5:
            grade = "A"
        else:
            grade = "B"

        return grade, score, pros, cons

    def passes_grade_filter(self, grade: str, min_grade: str) -> bool:
        if not self.config.enable_grading:
            return True
        return GRADE_RANK.get(grade, 0) >= GRADE_RANK.get(min_grade, 2)