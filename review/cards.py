# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""One card per finding: what is compared, in plain words, and the trading idea behind it.

Drafts written from the code. The trader who made the rules corrects them (`checked=True`).
The ideas are reasons the rule was made for; nothing here says that a rule works.
"""

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class Card:
    title: str
    does: str
    idea: str
    a: str = "rule on"                     # the first group: a positive difference means it did better
    b: str = "rule off"
    checked: bool = False


CARDS: Dict[str, Card] = {
    # --- rules (ids as in tools/rule_ablation.py)
    "grading": Card(
        "Setup grading",
        "Scores every setup by target, retracement, SMT or sweep, higher-timeframe agreement and liquidity already "
        "taken, and trades only Grade A or better.",
        "A setup where several things agree should work more often than one that only just qualifies."),
    "min_grade_A": Card(
        "Grade A or better only",
        "Skips setups graded B. With the rule off they are traded too.",
        "Fewer, better trades: weak setups cost money and attention.", checked=True),
    "ath_regime": Card(
        "All-time-high rules",
        "At an all-time high, with both indices bullish on the 4h, 1h and 15m, shorts are not taken, and special "
        "continuation longs are allowed if an SMT formed after the open.",
        "With no old highs above, there is little to stop the move, so fading it is fighting the trend."),
    "exhaustion": Card(
        "Exhaustion filter",
        "Skips an entry when most of the nearby liquidity is already taken and price has already made a big move "
        "since the open (18 points on ES, 150 on NQ) in that direction.",
        "After a big move that has already collected its targets, little fuel is left for another leg."),
    "anti_chasing": Card(
        "Anti-chasing filter",
        "Skips an SMT entry when price has already run more than 1.5 stop sizes from the extreme of the last six minutes.",
        "Entering late means a worse price and a stop that no longer sits behind the structure."),
    "symbol_sl": Card(
        "Stop size per index",
        "Limits the stop to 1.6 times the index's usual stop, lets NQ use a wider one when the retracement is "
        "strong, and looks closer for the stop on ES reversals.",
        "ES and NQ move differently, so one stop recipe does not fit both."),
    "one_trade_es_nq": Card(
        "One trade a day across ES and NQ",
        "Takes at most one trade a day on the two indices together. The earlier entry wins.",
        "The two indices move together, so a second trade mostly doubles the same risk."),
    "discr_targets": Card(
        "Chosen partial targets",
        "Picks the partial targets by the importance of the liquidity level, and skips a counter-trend trade toward "
        "a distant target after a big move.",
        "Taking part of the profit where price is likely to react protects the trade."),
    "lot_rounding": Card(
        "Whole-contract partial exits",
        "Rounds partial exits to whole contracts, as a real account must.",
        "Practical, not a prediction: the test should match what can really be traded."),
    "dual_5m": Card(
        "Both indices agree on the 5m",
        "A continuation entry needs ES and NQ both trending its way on the 5m, unless a fresh confirmed SMT explains "
        "the disagreement.",
        "When the two indices disagree, the move is less reliable."),
    "fvg_spent": Card(
        "Used gaps do not count",
        "A fair value gap is no longer an entry zone once a candle of its own timeframe has closed beyond a swing "
        "formed since the gap (above a swing high for a bullish gap, below a swing low for a bearish one).",
        "The gap did its work; coming back later is a different situation.", checked=True),
    "no_retrace_smt": Card(
        "No pullback needs a strong SMT",
        "An entry without a proper pullback is Grade B unless an SMT of that day took important liquidity.",
        "Without a pullback the price is worse, so the reason to enter must be stronger."),
    "two_sided": Card(
        "Stand aside after two flips",
        "No entry once the direction given by SMTs after the open has flipped twice or more.",
        "When both sides are being swept, the market is ranging and the direction is unclear."),
    "tp1_distance": Card(
        "First target not too far",
        "Skips a plan whose first partial target is 2R or more away.",
        "A far first target means the whole position stays at risk for long."),
    "significant_smt": Card(
        "Reversals need real liquidity",
        "An SMT reversal is taken only if the SMT swept a session, 1h, 4h, 15m or 5m level, or the high or low of the "
        "New York session so far.",
        "A sweep of a random small swing is noise; a sweep of a level many traders watch is not."),
    "fomc": Card(
        "No trades on FOMC days",
        "No new entries on days with a Federal Reserve rate statement.",
        "The market often waits for the statement and moves without structure before it."),
    "bank_holiday": Card(
        "No trades on US bank holidays",
        "No new entries on Federal Reserve bank holidays.",
        "Fewer participants, thinner market, less reliable moves."),
    # --- exits: the same entry rules, managed another way, against the fixed stop with partials
    "exp_single_tp": Card(
        "One target instead of three",
        "Closes the whole position at the first target. Skips the trade if that target is under 1.1R.",
        "Many trades reach the first target and then come back.", "one target", "fixed stop with partials"),
    "exp_vol_scaled": Card(
        "Point values scaled to the market",
        "Multiplies every fixed point value (stop, limits, distances) by how much the market has moved lately.",
        "A stop made for a fast market is too wide in a quiet one.", "scaled values", "fixed values"),
    "grade_a_only": Card(
        "Trailing stop",
        "Moves the stop behind new structure as the trade goes on.",
        "Protects open profit when the move turns.", "trailing stop", "stop that never moves"),
    # --- conditions: the mechanical trades, split by one fact known at entry
    "nq_or_es": Card("NQ or ES", "Compares trades on the two indices.",
                     "They have a different character: NQ moves faster.", "NQ", "ES"),
    "long_or_short": Card("Long or short", "Compares the two directions.",
                          "Indices rise over the long run and fall faster than they rise.", "long", "short"),
    "reversal_or_continuation": Card(
        "Reversal or continuation", "Compares SMT reversals with trades that follow the 5m trend.",
        "They are two different models and may suit different markets.", "reversal", "continuation"),
    "with_or_against_trend": Card(
        "With or against the trend", "Direction of the trade against the last 20 sessions.",
        "Trades with the bigger trend have more room.", "with the trend", "against the trend"),
    "high_or_low_volatility": Card(
        "Fast or quiet market", "Usual first-hour range against its own past, per index.",
        "Targets are reached more easily when the market moves more.", "fast market", "quiet market"),
    "near_or_far_from_high": Card(
        "Near or far from the high", "Distance to the highest price in the data against its own past, per index.",
        "Near the highs fewer old levels are left above.", "near the high", "far from the high"),
    "gap_for_or_against": Card(
        "Overnight gap", "Whether the day opened in the trade's direction from the previous close.",
        "A gap shows what traders did overnight.", "gap in the trade's direction", "gap against the trade"),
    "liquidity_taken_high_or_not": Card(
        "Liquidity already taken", "Whether much of the nearby liquidity was already taken before entry.",
        "Less liquidity left means less reason to continue.", "much already taken", "not much taken"),
    "early_or_late_entry": Card(
        "Early or late entry", "Entries before and from 10:05 New York time.",
        "The first move after the open may differ from the later one.", "before 10:05", "10:05 or later"),
    "high_or_low_planned_rr": Card(
        "Far or near final target", "Planned reward to risk against its own past, per index.",
        "Far targets pay more but are reached less often.", "far target", "near target"),
}
