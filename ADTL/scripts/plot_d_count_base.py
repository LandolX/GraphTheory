#!/usr/bin/env python3
"""Plot D-count base experts' native val-dev accuracy and count MAE (E1, seed0).

Reads results/e1/seed0/D-count-*/train_eval_metrics.json and writes
docs/figures/d_count_base_accuracy.png. No GPU, no data/model changes.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

SIZES = ["small", "medium", "large"]
BACKBONES = {"small": "ResNet-18", "medium": "ResNet-50", "large": "ViT-B"}
COUNT_COLOR = "#4C78A8"
EXIST_COLOR = "#54A24B"
MAE_COLOR = "#8C564B"


def wilson(k: int, n: int, z: float = 1.96):
    """95% Wilson score interval for a binomial proportion."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, center - half), min(1.0, center + half)


def load():
    out = {}
    for size in SIZES:
        d = json.loads(
            (ROOT / "results" / "e1" / "seed0" / f"D-count-{size}" / "train_eval_metrics.json").read_text()
        )
        m = d["result"]["metrics"]
        count = m["count"]
        exist = m["exist"]
        k_count = sum(int(v["exact"]) for v in count["per_class"].values())
        k_exist = sum(exist["confusion_matrix"][i][i] for i in range(2))
        out[size] = {
            "count_k": k_count,
            "count_n": int(count["n"]),
            "count_acc": float(count["accuracy"]),
            "count_ci": wilson(k_count, int(count["n"])),
            "count_mae": float(count["mae"]),
            "exist_k": k_exist,
            "exist_n": int(exist["n"]),
            "exist_acc": float(exist["accuracy"]),
            "exist_ci": wilson(k_exist, int(exist["n"])),
        }
    return out


def main():
    d = load()
    x = np.arange(len(SIZES))
    width = 0.34

    fig = plt.figure(figsize=(12.6, 6.4), dpi=190)
    gs = fig.add_gridspec(
        1, 2, width_ratios=[1.55, 1.0], wspace=0.25,
        left=0.075, right=0.975, top=0.81, bottom=0.30,
    )
    fig.suptitle(
        "D-count base experts: native val-dev accuracy and count MAE (E1, seed0)",
        fontsize=16.5, fontweight="bold", y=0.960,
    )
    fig.text(
        0.5, 0.912,
        "Base experts before any cross-capability distillation. Count = exact match (0–10), exist = yes/no; "
        "error bars = 95% Wilson CI; n_count = 88, n_exist = 61.",
        ha="center", va="center", fontsize=10.2, color="#444444",
    )

    ax = fig.add_subplot(gs[0, 0])
    count_acc = [d[s]["count_acc"] for s in SIZES]
    exist_acc = [d[s]["exist_acc"] for s in SIZES]
    count_err = np.array([
        [d[s]["count_acc"] - d[s]["count_ci"][0] for s in SIZES],
        [d[s]["count_ci"][1] - d[s]["count_acc"] for s in SIZES],
    ])
    exist_err = np.array([
        [d[s]["exist_acc"] - d[s]["exist_ci"][0] for s in SIZES],
        [d[s]["exist_ci"][1] - d[s]["exist_acc"] for s in SIZES],
    ])
    b1 = ax.bar(
        x - width / 2, count_acc, width, color=COUNT_COLOR, edgecolor="white",
        label="count exact-match (n=88)", zorder=2,
    )
    b2 = ax.bar(
        x + width / 2, exist_acc, width, color=EXIST_COLOR, edgecolor="white",
        label="exist yes/no (n=61)", zorder=2,
    )
    ax.errorbar(
        x - width / 2, count_acc, yerr=count_err, fmt="none",
        ecolor="#222222", elinewidth=1.2, capsize=3.5, zorder=4,
    )
    ax.errorbar(
        x + width / 2, exist_acc, yerr=exist_err, fmt="none",
        ecolor="#222222", elinewidth=1.2, capsize=3.5, zorder=4,
    )
    for bars, values, cis in [
        (b1, count_acc, [d[s]["count_ci"] for s in SIZES]),
        (b2, exist_acc, [d[s]["exist_ci"] for s in SIZES]),
    ]:
        for bar, v, ci in zip(bars, values, cis):
            ax.text(
                bar.get_x() + bar.get_width() / 2, max(v, ci[1]) + 0.02, f"{v:.3f}",
                ha="center", va="bottom", fontsize=8.8, color="#222222",
            )
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}\n{BACKBONES[s]}" for s in SIZES], fontsize=9.5)
    ax.set_ylim(0.0, 1.12)
    ax.yaxis.set_major_locator(MultipleLocator(0.1))
    ax.set_ylabel("accuracy", fontsize=9.8)
    ax.set_title("A. Native accuracy (higher is better)", fontsize=12.0, fontweight="bold", pad=8)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, frameon=False, fontsize=8.7,
        handlelength=1.4, columnspacing=1.4,
    )
    ax.grid(axis="y", color="#E5E7EB", lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)

    ax2 = fig.add_subplot(gs[0, 1])
    mae = [d[s]["count_mae"] for s in SIZES]
    ax2.bar(x, mae, width=0.58, color=MAE_COLOR, edgecolor="white", zorder=2)
    for i, v in enumerate(mae):
        ax2.text(i, v + 0.018, f"{v:.3f}", ha="center", va="bottom", fontsize=9.2, color="#222222")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{s}\n{BACKBONES[s]}" for s in SIZES], fontsize=9.5)
    ax2.set_ylim(0.0, 0.92)
    ax2.yaxis.set_major_locator(MultipleLocator(0.1))
    ax2.set_ylabel("MAE (count units)", fontsize=9.8)
    ax2.set_title("B. Count error (lower is better)", fontsize=12.0, fontweight="bold", pad=8)
    ax2.grid(axis="y", color="#E5E7EB", lw=0.7, zorder=0)
    ax2.set_axisbelow(True)
    for s in ["top", "right"]:
        ax2.spines[s].set_visible(False)

    footnote = (
        "Data: results/e1/seed0/D-count-{small,medium,large}/train_eval_metrics.json. Single training seed; no cross-capability KD; val-dev only. 95% Wilson intervals reflect\n"
        "binomial sampling noise (not training-seed variance).\n"
        "Readout: D-small count .625 (55/88), D-medium .534 (47/88), D-large .591 (52/88); exist .902/.820/.918. CIs overlap; D-large count accuracy does not exceed D-small;\n"
        "the 'larger teacher is stronger' premise for E2 is not established.\n"
        "These are base-model (E1) numbers, not E2 capacity, E3 topology, E4 controller or E5 composite results."
    )
    fig.text(0.075, 0.145, footnote, ha="left", va="top", fontsize=8.2, color="#333333", linespacing=1.35)

    out_dir = ROOT / "docs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "d_count_base_accuracy.png"
    fig.savefig(out, dpi=190, facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
