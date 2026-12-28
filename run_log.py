# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Log file of a run: what was started, with which settings and code, what came out, what went wrong.

    with run_log("main"):
        log.info("...")

writes `logs/main_<date>_<time>.log`. Logging only describes a run: it never changes a result or the
tables on the screen (the path of the log goes to stderr). Outside `run_log` nothing is written
anywhere, so importing `main` as a library stays silent.
"""

import hashlib
import logging
import platform
import subprocess
import sys
import time
import warnings
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Optional

ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "logs"
LINE = "%(asctime)s %(levelname)-7s %(message)s"

log = logging.getLogger("ict_backtester")
log.addHandler(logging.NullHandler())
log.setLevel(logging.INFO)
log.propagate = False


def _git(*args: str) -> Optional[str]:
    try:
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def code_version() -> str:
    """The commit of the code, and whether tracked files were changed after it."""
    head = _git("rev-parse", "--short", "HEAD")
    if not head:
        return "unknown (no git)"
    changed = _git("status", "--porcelain", "--untracked-files=no")
    if changed is None:
        return head
    return f"{head}, {len(changed.splitlines())} tracked file(s) changed since" if changed else f"{head}, unchanged"


def file_fingerprint(path: Path) -> str:
    """First 12 characters of the SHA-256: shows later whether the same settings file was used."""
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]
    except OSError:
        return "unknown"


def _open_file(name: str, folder: Path) -> Optional[logging.FileHandler]:
    """A new file for this run, or None (with a note on stderr) if it cannot be written."""
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    try:
        folder.mkdir(parents=True, exist_ok=True)
        for n in range(1, 1000):
            path = folder / (f"{name}_{stamp}.log" if n == 1 else f"{name}_{stamp}_{n}.log")
            try:
                handler = logging.FileHandler(path, mode="x", encoding="utf-8")
            except FileExistsError:  # another run started in the same second
                continue
            handler.setFormatter(logging.Formatter(LINE))
            return handler
    except OSError as e:
        print(f"No log file for this run: {e}", file=sys.stderr)
    return None


@contextmanager
def run_log(name: str, folder: Optional[Path] = None) -> Iterator[Optional[Path]]:
    """Log everything inside the block to a new file. Errors are logged and raised again unchanged."""
    asked_for_help = any(a in ("-h", "--help") for a in sys.argv[1:])  # not a run: no file
    handler = None if asked_for_help else _open_file(name, Path(folder) if folder is not None else LOG_DIR)
    if handler is None:
        yield None
        return

    show = warnings.showwarning

    def show_and_log(message: Any, category: Any, filename: str, lineno: int, *rest: Any, **kw: Any) -> None:
        log.warning("%s: %s (%s:%s)", category.__name__, message, filename, lineno)
        show(message, category, filename, lineno, *rest, **kw)

    log.addHandler(handler)
    warnings.showwarning = show_and_log
    path = Path(handler.baseFilename)
    t0 = time.perf_counter()
    try:
        log.info("Started: %s", " ".join([Path(sys.argv[0]).name, *sys.argv[1:]]))
        log.info("Code: %s | Python %s | %s", code_version(), platform.python_version(), platform.platform())
        yield path
        log.info("Finished in %.1f s", time.perf_counter() - t0)
    except KeyboardInterrupt:
        log.warning("Stopped by the user after %.1f s", time.perf_counter() - t0)
        raise
    except SystemExit as e:
        if e.code in (None, 0):
            log.info("Finished in %.1f s", time.perf_counter() - t0)
        else:
            log.error("Stopped after %.1f s: %s", time.perf_counter() - t0, e.code)
        raise
    except BaseException:
        log.exception("Failed after %.1f s", time.perf_counter() - t0)
        raise
    finally:
        warnings.showwarning = show
        log.removeHandler(handler)
        handler.close()
        print(f"Log: {path}", file=sys.stderr)
