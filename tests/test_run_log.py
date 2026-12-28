# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Tests for run_log.py: the log describes a run and never changes it."""

import logging
import warnings

import pytest

import run_log as rl
from run_log import file_fingerprint, log, run_log


def _text(path):
    return path.read_text(encoding="utf-8")


def _files(folder):
    return sorted(folder.glob("*.log"))


def test_log_has_start_code_version_messages_and_end(tmp_path):
    with run_log("main", tmp_path / "logs") as path:
        log.info("Data %s: %d bars", "ES", 3)
    text = _text(path)
    for part in ("Started: ", "Code: ", "Python ", "INFO    Data ES: 3 bars", "Finished in "):
        assert part in text
    assert path.name.startswith("main_") and path.suffix == ".log"


def test_error_is_logged_with_its_place_and_raised_unchanged(tmp_path):
    error = ValueError("ціна відсутня")
    with pytest.raises(ValueError) as caught:
        with run_log("main", tmp_path):
            raise error
    assert caught.value is error
    text = _text(_files(tmp_path)[0])
    assert "ERROR" in text and "ValueError: ціна відсутня" in text and "test_run_log.py" in text
    assert "Finished" not in text


@pytest.mark.parametrize("stop, word", [
    (SystemExit("rule code differs"), "ERROR   Stopped after"),
    (SystemExit(0), "Finished in"),
    (KeyboardInterrupt(), "Stopped by the user"),
])
def test_every_way_to_stop_is_named(tmp_path, stop, word):
    with pytest.raises(type(stop)):
        with run_log("main", tmp_path):
            raise stop
    assert word in _text(_files(tmp_path)[0])


def test_warning_is_logged_and_still_shown(tmp_path, monkeypatch):
    shown = []
    monkeypatch.setattr(warnings, "showwarning", lambda *a, **k: shown.append(str(a[0])))
    before = warnings.showwarning
    with run_log("main", tmp_path) as path:
        with warnings.catch_warnings():
            warnings.simplefilter("always")
            warnings.warn("old data file")
    assert "WARNING UserWarning: old data file" in _text(path)
    assert shown == ["old data file"]
    assert warnings.showwarning is before


def test_two_runs_in_the_same_second_get_two_files(tmp_path, monkeypatch):
    class Clock:
        @staticmethod
        def now():
            return rl_datetime(2026, 1, 2, 3, 4, 5)

    rl_datetime = rl.datetime
    monkeypatch.setattr(rl, "datetime", Clock)
    for word in ("first", "second"):
        with run_log("main", tmp_path):
            log.info(word)
    assert [p.name for p in _files(tmp_path)] == ["main_2026-01-02_03-04-05.log", "main_2026-01-02_03-04-05_2.log"]
    assert [w in _text(p) for p in _files(tmp_path) for w in ("first", "second")] == [True, False, False, True]


def test_run_goes_on_when_the_log_cannot_be_written(tmp_path, capsys):
    blocked = tmp_path / "logs"
    blocked.write_text("a file, not a folder", encoding="utf-8")
    ran = []
    with run_log("main", blocked) as path:
        ran.append(True)
    assert path is None and ran == [True]
    assert "No log file for this run" in capsys.readouterr().err


def test_asking_for_help_makes_no_log(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(rl.sys, "argv", ["mentor.py", "--help"])
    with run_log("mentor", tmp_path) as path:
        pass
    assert path is None and _files(tmp_path) == [] and capsys.readouterr().err == ""


def test_nothing_is_written_outside_a_run(tmp_path, capsys):
    before = list(log.handlers)
    log.warning("no run is open")
    assert capsys.readouterr() == ("", "")
    with run_log("main", tmp_path):
        pass
    log.warning("the run is over")
    assert "the run is over" not in _text(_files(tmp_path)[0])
    assert log.handlers == before and any(type(h) is logging.NullHandler for h in before)


def test_code_version_without_git(monkeypatch):
    monkeypatch.setattr(rl, "_git", lambda *a: None)
    assert rl.code_version() == "unknown (no git)"


def test_fingerprint_follows_the_content(tmp_path):
    a, b = tmp_path / "a.toml", tmp_path / "b.toml"
    a.write_text("x = 1", encoding="utf-8")
    b.write_text("x = 2", encoding="utf-8")
    assert file_fingerprint(a) != file_fingerprint(b) and len(file_fingerprint(a)) == 12
    assert file_fingerprint(tmp_path / "missing.toml") == "unknown"


def test_main_prints_the_same_with_and_without_a_log(tmp_path, monkeypatch, capsys):
    """Made-up prices in an empty folder: the output must not depend on logging."""
    import main

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(main, "USE_DATABENTO_5Y", False)
    monkeypatch.setattr(main, "BACKTEST_START_DATE", None)
    monkeypatch.setattr(main, "BACKTEST_END_DATE", None)
    main.main()
    plain = capsys.readouterr().out
    with run_log("main", tmp_path / "logs") as path:
        main.main()
    assert capsys.readouterr().out == plain and "ES RESULTS" in plain
    text = _text(path)
    for part in ("Settings: ", "fingerprint", "Strategy: ", "Data ES: ", "Data NQ: ",
                 "Result ES RandomEntryBaseline: ", "Result NQ ICT_PureStrategy (Fixed SL): "):
        assert part in text
    assert text.count("Result ") == 16  # 8 table rows for each index
