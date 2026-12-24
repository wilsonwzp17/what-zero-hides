"""Redraw the two descriptive figures. The numerical checks do not need Matplotlib."""

import csv
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lookup import ROOT, SEEDS, STEPS

INK, MUTED, GRID = "#142B3F", "#53687A", "#DFE6EB"
TEAL, RUST = "#006F69", "#BB4425"
OUT = ROOT / "figures"


def setup(title, subtitle):
    fig, ax = plt.subplots(figsize=(10.5, 4.9))
    fig.subplots_adjust(left=.086, right=.972, top=.774, bottom=.15)
    fig.text(.041, .90, title, fontsize=19, weight="bold", color=INK)
    fig.text(.041, .83, subtitle, fontsize=11, color=MUTED)
    ax.set_ylim(-4, 104)
    ax.set_yticks(range(0, 101, 25), [f"{n}%" for n in range(0, 101, 25)])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8, colors=MUTED, labelsize=11)
    ax.grid(axis="y", color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    return fig, ax


def series(values):
    fig, ax = setup("The same predictions under three scoring rules",
                    "Old-task accuracy after 128 updates on the reverse task. Each line is one of the 24 two-stage runs.")
    ax.set_xlim(-.09, 2.54)
    ax.set_xticks([0, 1, 2], ["Any token", "90 numbers", "4 shown"])
    for seed in SEEDS:
        y = values[f"{seed}A", 128][:3]
        ax.plot(range(3), y, color="#B9C8D2", lw=1.15, alpha=.76, marker="o", ms=3)
    for seed, color, delta, label_y in [(104, RUST, -4.5, 85), (113, TEAL, 6, 100)]:
        y = values[f"{seed}A", 128][:3]
        ax.plot(range(3), y, lw=2.6, color=color, marker="o", ms=8, mec="white", mew=1.5)
        ax.text(1, y[1]+delta, f"{y[1]:.1f}%", ha="center", va="center" if delta > 0 else "top",
                color=color, weight="bold", fontsize=12, bbox=dict(fc="white", ec="none", pad=.6))
        ax.plot([2.017, 2.064], [y[2], label_y], color=color, lw=1.3)
        ax.text(2.078, label_y, f"{seed}A   {y[2]:.1f}%", color=color, weight="bold", va="center", fontsize=11)
    ax.text(.02, 43, "22 of 24 runs\nscored zero", fontsize=11, color=INK, weight="bold", va="bottom",
            bbox=dict(fc="white", ec="none", pad=1))
    ax.annotate("", xy=(0, 2), xytext=(.02, 40), arrowprops=dict(arrowstyle="->", color=INK))
    ax.scatter([0], [0], s=42, c=INK, zorder=5, edgecolors="white")
    fig.savefig(OUT / "restrictions.png", dpi=160, facecolor="white")
    plt.close(fig)


def trajectory(values):
    fig, ax = setup("How the four-answer score changed during training",
                    "Thin lines show individual runs. Heavy lines show the mean across the same 24 example orders.")
    ax.set_xlim(-2, 166)
    steps = (0, *STEPS)
    ax.set_xticks(steps)
    ax.set_xlabel("Updates on the reverse task", color=MUTED, labelpad=8, fontsize=10.5)
    ax.hlines(25, 0, 128, linestyle="--", lw=1.3, color=MUTED)
    for arm, name, color in [("A", "Both stages", TEAL), ("B", "Reverse only", RUST)]:
        paths = []
        for seed in SEEDS:
            run = f"{seed}{arm}"
            y = [values["base" if arm == "B" and u == 0 else run, u][2] for u in steps]
            ax.plot(steps, y, lw=.95, alpha=.16, color=color)
            paths.append(y)
        y = [mean(xs) for xs in zip(*paths)]
        ax.plot(steps, y, color=color, lw=2.9, marker="o", ms=6, mec="white", mew=1)
        ax.text(131, y[-1], f"{name}\n{y[-1]:.1f}%", color=color, va="center", fontsize=11, weight="bold",
                bbox=dict(fc="white", ec="none", pad=1))
    ax.text(1, 17, "Uniform guessing = 25%", color=MUTED, fontsize=10)
    fig.savefig(OUT / "trajectory.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    with (ROOT / "results" / "checkpoints.csv").open(encoding="utf-8", newline="") as f:
        data = {(r["run"], int(r["update"])): [int(r[t]) * 100 / 2048 for t in
                ("any_correct", "number_correct", "four_correct")] for r in csv.DictReader(f)}
    OUT.mkdir(exist_ok=True)
    series(data)
    trajectory(data)
