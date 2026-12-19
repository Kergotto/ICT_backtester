# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Parallel chunk runner of tools/oos_run.py: every job runs, logs stay separate, failures stop the run."""

import sys

import pytest

from tools import oos_run


def _job(tmp_path, name, code):
    return (name, [sys.executable, "-c", code], tmp_path / f"{name}.log")


def test_parallel_runner_runs_every_job_with_its_own_log(tmp_path):
    jobs = [_job(tmp_path, f"c{i}", f"import time; time.sleep(0.2); print('chunk {i} done')") for i in range(4)]
    oos_run.run_chunk_processes(jobs, n_jobs=3)
    for i in range(4):
        assert (tmp_path / f"c{i}.log").read_text(encoding="utf-8").strip() == f"chunk {i} done"


def test_parallel_runner_stops_on_a_failed_chunk(tmp_path):
    jobs = [_job(tmp_path, "bad", "import sys; sys.exit(3)"),
            _job(tmp_path, "later", "print('should not start')")]
    with pytest.raises(SystemExit, match="bad failed"):
        oos_run.run_chunk_processes(jobs, n_jobs=1)
    assert not (tmp_path / "later.log").exists()


def test_safe_jobs_never_below_one():
    assert oos_run.safe_jobs(0) == 1
    assert 1 <= oos_run.safe_jobs(3) <= 3
