"""Static matplotlib charts for the README (PNG)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from . import CRITERIA  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def evaluation_chart(metrics: dict, y_true, y_pred, out: str | Path) -> Path:
    labels = {"length": "Length baseline", "offline_rules": "Offline rules (LLM stand-in)",
              "gbr": "Gradient boosting", "ridge": "Ridge + TF-IDF (selected)"}
    kinds = [k for k in ("length", "offline_rules", "gbr", "ridge") if k in metrics]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1.6, 1]})
    x = np.arange(len(CRITERIA))
    w = 0.8 / len(kinds)
    for i, k in enumerate(kinds):
        vals = [metrics[k][c]["qwk"] for c in CRITERIA]
        ax.bar(x + (i - (len(kinds) - 1) / 2) * w, vals, w * 0.92, color=SERIES[i], label=labels[k])
    for j, c in enumerate(CRITERIA):
        v = metrics["ridge"][c]["qwk"]
        ax.text(x[j] + (len(kinds) - 1) / 2 * w, v + 0.015, f"{v:.2f}", ha="center", color=INK, fontsize=9)
    ax.set_xticks(x, [c.capitalize() for c in CRITERIA], color=INK)
    ax.set_ylim(0, 1.25)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("Quadratic weighted kappa vs. teacher", color=INK2)
    ax.set_title("Agreement with held-out teacher scores (synthetic data)", color=INK, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    _style(ax)

    cm = pd.crosstab(pd.Series(y_true, name="t"), pd.Series(y_pred, name="p")).reindex(
        index=range(4, 17), columns=range(4, 17), fill_value=0)
    ax2.imshow(cm.values, cmap=BLUES, origin="lower")
    ax2.set_xticks(range(0, 13, 2), range(4, 17, 2))
    ax2.set_yticks(range(0, 13, 2), range(4, 17, 2))
    ax2.set_xlabel("Model total score (4-16)", color=INK2)
    ax2.set_ylabel("Teacher total score (4-16)", color=INK2)
    ax2.set_title("Total score: teacher vs. model", color=INK, loc="left")
    ax2.plot([0, 12], [0, 12], color=INK2, linewidth=1, linestyle="--")
    for s in ax2.spines.values():
        s.set_visible(False)
    ax2.tick_params(colors=INK2)
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, facecolor="white")
    plt.close(fig)
    return out


def class_report_chart(graded: pd.DataFrame, out: str | Path, title: str = "Class report") -> Path:
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [1.6, 1]})
    x = np.arange(len(CRITERIA))
    for lvl, col, i in zip(range(1, 5), ["#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"], range(4)):
        counts = [(graded[c] == lvl).sum() for c in CRITERIA]
        ax.bar(x + (i - 1.5) * 0.2, counts, 0.18, color=col, label=f"Score {lvl}")
    ax.set_xticks(x, [c.capitalize() for c in CRITERIA], color=INK)
    ax.set_ylabel("Students", color=INK2)
    ax.set_title(f"{title}: score distribution per criterion", color=INK, loc="left")
    ax.legend(frameon=False, ncol=4, fontsize=9, loc="upper left", bbox_to_anchor=(0, -0.1))
    _style(ax)
    means = [graded[c].mean() for c in CRITERIA]
    ax2.barh([c.capitalize() for c in CRITERIA][::-1], means[::-1], color=SERIES[0], height=0.5)
    for i, v in enumerate(means[::-1]):
        ax2.text(v + 0.05, i, f"{v:.2f}", va="center", color=INK, fontsize=9)
    ax2.set_xlim(0, 4.4)
    ax2.set_xlabel("Class mean (1-4)", color=INK2)
    n_flag = int(graded["needs_human_review"].sum())
    ax2.set_title(f"Mean per criterion | {n_flag}/{len(graded)} flagged for review", color=INK, loc="left", fontsize=10)
    _style(ax2)
    ax2.yaxis.grid(False)
    ax2.xaxis.grid(True, color=GRID)
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, facecolor="white")
    plt.close(fig)
    return out
