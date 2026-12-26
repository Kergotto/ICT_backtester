# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Histogram against random entries. Invented numbers only."""

import json

import numpy as np
import pytest

from tools import walk_forward_chart as wc


def _saved(folder, version="walk-forward", p=None):
    rng, tables = np.random.default_rng(1), {}
    for i, v in enumerate(wc.wf.TUNED):
        runs = np.round(rng.normal(-0.03, 0.05 + 0.03 * i, 2_000), 10)
        real = (1 + int((runs >= 0.02).sum())) / 2_001
        tables[v] = {"main": {version: {"avg_r": 0.02, "p_shared_day": real if p is None else p}}}
        (folder / f"net_random_{v}_{version}.csv").write_text(
            "run,avg_r_with_commission\n" + "".join(f"{k},{x:.10f}\n" for k, x in enumerate(runs)), encoding="utf-8")
    (folder / "net_tables.json").write_text(json.dumps({"variants": tables}), encoding="utf-8")


def test_no_bar_mixes_better_and_worse_runs():
    left, count, good = wc.bars(np.array([-0.031, -0.001, 0.015, 0.0249, 0.025, 0.049]), 0.015)
    assert count.sum() == 6 and count[good].sum() == 4          # a run equal to the strategy counts as at least as good
    assert left[good].min() == pytest.approx(0.015)
    assert count[good].tolist() == [2, 1, 0, 1]


def test_every_run_is_drawn_and_the_share_is_the_saved_p(tmp_path):
    _saved(tmp_path)
    for p in wc.load("walk-forward", tmp_path).values():
        assert p["count"].sum() == 2_000
        assert 0 < p["share"] < 100


def test_refuses_runs_that_do_not_belong_to_the_table(tmp_path):
    _saved(tmp_path, p=0.5)
    with pytest.raises(SystemExit, match="run tools/walk_forward_tables.py again"):
        wc.load("walk-forward", tmp_path)


def test_refuses_without_tables(tmp_path):
    with pytest.raises(SystemExit, match="no saved tables"):
        wc.load("walk-forward", tmp_path)


def test_numbers_in_both_languages():
    assert wc.number(0.0151, "+.3f", "uk") == "+0,015" and wc.number(-0.1, "+.1f", "en") == "\u22120.1"
    assert wc.WORDS["uk"].keys() == wc.WORDS["en"].keys()


@pytest.mark.parametrize("lang", ["uk", "en"])
def test_draws_a_picture(tmp_path, lang):
    _saved(tmp_path)
    wc.draw(wc.load("walk-forward", tmp_path), lang, tmp_path / "x.png")
    assert (tmp_path / "x.png").read_bytes()[:4] == b"\x89PNG"
