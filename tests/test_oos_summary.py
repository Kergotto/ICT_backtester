# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""W/BE/L buckets of the out-of-sample summary table (tools/oos_run.py)."""
from tools.oos_run import outcome


def _t(reason, pnl, stop=100.0, final=100.0):
    return {"exit_reason": reason, "net_pnl": pnl, "stop_loss": stop, "final_stop_loss": final}


def test_partial_then_original_stop_is_a_win():
    assert outcome(_t("BE_TRAILED_SL", 450.0)) == "W"


def test_moved_stop_is_breakeven():
    assert outcome(_t("BE_TRAILED_SL", 620.0, stop=100.0, final=104.0)) == "BE"


def test_plain_stop_and_target():
    assert outcome(_t("STOP_LOSS", -1010.0)) == "L"
    assert outcome(_t("TAKE_PROFIT", 2400.0)) == "W"
