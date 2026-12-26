# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Histogram of the walk-forward result against random entries.

    python tools/walk_forward_chart.py                      # Ukrainian labels
    python tools/walk_forward_chart.py --lang en
    python tools/walk_forward_chart.py --version frozen     # the frozen numbers instead of the re-chosen ones

Reads what tools/walk_forward_tables.py saved and calculates no new result: the average R of 10,000 random runs in which
an ES and a NQ trade of one day stay on one random day, and the average R of the strategy. Slippage and commission are
inside R. The dark bars are the runs that did at least as well as the strategy; their share must agree with the saved
p-value, otherwise nothing is drawn. Saves data/oos/walk_forward/histogram_<version>_<lang>.png.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import walk_forward as wf  # noqa: E402

BIN = 0.01                              # width of a bar in R, the same in both panels
TOLERANCE = 1e-9                        # the saved averages are rounded to 10 decimals
REST, AS_GOOD, INK, MUTED, GRID = "#c4c4c4", "#2370cd", "#191919", "#666666", "#e4e4e4"
WORDS = {
    "uk": {"pure": "а) шар 1: лише механічна модель входу", "exp_fixed_sl": "б) шари 1 і 2: з правилами досвіду трейдера",
           "strategy": "стратегія {avg}R", "rest": "гірші за стратегію",
           "as_good": "не гірші за стратегію: {share} %", "x": "Середній результат однієї угоди, R",
           "y": "Кількість випадкових наборів"},
    "en": {"pure": "a) layer 1: mechanical entry model only", "exp_fixed_sl": "b) layers 1 and 2: with the trader's rules",
           "strategy": "strategy {avg}R", "rest": "worse than the strategy",
           "as_good": "at least as good as the strategy: {share}%", "x": "Average result per trade, R",
           "y": "Number of random runs"},
}


def bars(runs: np.ndarray, strategy: float, width: float = BIN) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Left edges, counts, and whether the bar holds runs at least as good as the strategy.

    The strategy's average is itself an edge, so no bar mixes better and worse runs.
    """
    k = np.floor((np.asarray(runs, float) - strategy + TOLERANCE) / width).astype(int)
    index = np.arange(k.min(), k.max() + 1)
    return strategy + index * width, np.bincount(k - k.min(), minlength=len(index)), index >= 0


def panel(saved: Dict[str, Any], runs: np.ndarray) -> Dict[str, Any]:
    left, count, good = bars(runs, saved["avg_r"])
    p = (1 + int(count[good].sum())) / (len(runs) + 1)
    if abs(p - saved["p_shared_day"]) > 1e-9:
        raise SystemExit(f"The saved random runs give p = {p:.4f}, the saved table {saved['p_shared_day']:.4f}: "
                         "run tools/walk_forward_tables.py again")
    return {"avg": saved["avg_r"], "left": left, "count": count, "good": good, "share": 100 * count[good].sum() / len(runs)}


def load(version: str, folder: Path) -> Dict[str, Dict[str, Any]]:
    path = folder / "net_tables.json"
    if not path.exists():
        raise SystemExit("There are no saved tables yet: run tools/walk_forward_tables.py first")
    tables = json.loads(path.read_text(encoding="utf-8"))["variants"]
    return {v: panel(tables[v]["main"][version],
                     np.loadtxt(folder / f"net_random_{v}_{version}.csv", delimiter=",", skiprows=1, usecols=1))
            for v in wf.TUNED}


def number(value: float, spec: str, lang: str) -> str:
    text = f"{value:{spec}}".replace("-", "\u2212")
    return text.replace(".", ",") if lang == "uk" else text


def draw(panels: Dict[str, Dict[str, Any]], lang: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter, MultipleLocator

    words = WORDS[lang]
    with plt.rc_context({"font.family": ["Times New Roman", "DejaVu Serif"], "font.size": 12, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED}):
        fig, axes = plt.subplots(len(panels), 1, figsize=(6.9, 5.8), sharex=True, sharey=True, layout="constrained")
        top = max(p["count"].max() for p in panels.values())
        for ax, (variant, p) in zip(axes, panels.items()):
            for good, color in ((False, REST), (True, AS_GOOD)):
                pick = p["good"] == good
                ax.bar(p["left"][pick], p["count"][pick], BIN, align="edge", color=color, edgecolor="white", linewidth=0.7, zorder=2)
            ax.axvline(p["avg"], color=MUTED, linewidth=1.3, dashes=(5, 3), zorder=3)
            ax.annotate(words["strategy"].format(avg=number(p["avg"], "+.3f", lang)), (p["avg"], top * 1.12), xytext=(6, 0),
                        textcoords="offset points", va="center")
            ax.set_title(words[variant], loc="left", fontsize=12)
            ax.set_ylim(0, top * 1.22)
            ax.grid(axis="y", color=GRID, linewidth=0.7, zorder=0)
            ax.set_axisbelow(True)
            ax.tick_params(length=0)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color("#b0b0b0")
            ax.legend(handles=[Patch(color=REST, label=words["rest"]),
                               Patch(color=AS_GOOD, label=words["as_good"].format(share=number(p["share"], ".1f", lang)))],
                      loc="upper left", facecolor="white", edgecolor="none", framealpha=1, fontsize=11, handlelength=1, handleheight=1, borderaxespad=0.2)
        axes[-1].xaxis.set_major_locator(MultipleLocator(0.1))
        axes[-1].xaxis.set_major_formatter(FuncFormatter(lambda x, _: "0" if abs(x) < 1e-9 else number(x, "+.1f", lang)))
        axes[-1].set_xlabel(words["x"])
        fig.supylabel(words["y"], fontsize=12)
        fig.savefig(path, dpi=300, facecolor="white")
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", choices=("walk-forward", "frozen"), default="walk-forward")
    ap.add_argument("--lang", choices=tuple(WORDS), default="uk")
    args = ap.parse_args()
    path = wf.OUT_DIR / f"histogram_{args.version}_{args.lang}.png"
    panels = load(args.version, wf.OUT_DIR)
    draw(panels, args.lang, path)
    for variant, p in panels.items():
        print(f"{variant}: strategy {p['avg']:+.3f}R, {p['share']:.1f}% of the random runs did at least as well")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
