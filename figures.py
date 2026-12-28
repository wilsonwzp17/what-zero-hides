"""Draw the original and follow-up figures from checked results, without model weights."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
import numpy as np

from lookup import ROOT, SEEDS, STEPS

OUT = ROOT / "figures"
NEW = ROOT / "followup" / "results"
INK, MUTED, GRID = "#122E3D", "#455E6B", "#DDE4E6"
TEAL, ORANGE, BLUE = "#006D68", "#B44713", "#355A96"
PALE = "#BFCED1"
TIMES = np.array([0, *STEPS])
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
    "axes.labelcolor": INK, "axes.labelsize": 9.5, "axes.labelpad": 6,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#89A0AA", "axes.linewidth": .7, "axes.axisbelow": True,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 3,
    "ytick.major.size": 3, "xtick.major.pad": 4, "ytick.major.pad": 4,
    "lines.solid_capstyle": "round", "svg.hashsalt": "lookup", "svg.fonttype": "none",
})


def rows(name, folder=NEW):
    with (folder / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save(fig, name, title):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=320, facecolor="white", metadata={"Title": title})
    svg = OUT / f"{name}.svg"
    fig.savefig(svg, facecolor="white", metadata={"Date": None, "Title": title})
    lines = svg.read_text(encoding="utf-8").splitlines()
    svg.write_text("".join(line.rstrip() + "\n" for line in lines), encoding="utf-8")
    plt.close(fig)


def axis(ax, ylabel, percent=True):
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linewidth=.55, color=GRID)
    if percent:
        ax.set_ylim(-2, 104)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))


def time_axis(ax, ylabel, percent=True):
    axis(ax, ylabel, percent)
    ax.set_xlabel("Reverse updates")
    ax.set_xlim(-2, 130)
    ax.set_xticks([0, 32, 64, 96, 128])


def title(ax, x, y, letter, text):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", va="baseline")
    ax.annotate(text, (x, y), xycoords="axes fraction", xytext=(16, 0), textcoords="offset points",
                fontsize=10.4, fontweight="bold", va="baseline")


def line(ax, y, color, marker="o", style="-", **kw):
    return ax.plot(TIMES, y, color=color, marker=marker, lw=1.8, ls=style,
                   ms=5, mec="white", mew=.65, **kw)[0]


def label(ax, x, y, dx, dy, text, color, ha="left"):
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points",
                ha=ha, va="center", fontsize=9.5, color=color, fontweight="bold",
                bbox={"fc": "white", "ec": "none", "pad": .65},
                arrowprops={"arrowstyle": "-", "lw": .8, "color": color, "shrinkA": 2,
                            "shrinkB": 4}, annotation_clip=False)


def restrictions(old):
    fig, ax = plt.subplots(figsize=(7.45, 3.17))
    fig.subplots_adjust(left=.105, right=.81, bottom=.19, top=.82)
    fig.text(.04, .91, "What changes when fewer answers can win?", size=12.5, weight="bold")
    axis(ax, "Forward accuracy")
    ax.set_xticks(range(3), ["Any token", "90 numbers", "Four readings"])
    ax.set_xlim(-.04, 2.04)
    for seed in SEEDS:
        if seed not in (104, 113):
            ax.plot(range(3), old[f"{seed}A", 128], color=PALE, lw=.82, ms=3, marker="o")
    for key, color, marker, mid, end in [
            ("113A", TEAL, "o", 12, 4), ("104A", ORANGE, "s", 14, -10)]:
        y = old[key, 128]
        ax.plot(range(3), y, color=color, lw=2.1, ms=6.5, marker=marker, mec="white", mew=.8)
        label(ax, 1, y[1], -13, mid, f"{y[1]:.1f}%", color, ha="right")
        label(ax, 2, y[2], 14, end, f"{key}   {y[2]:.1f}%", color)
    save(fig, "restrictions", "The same predictions scored under three different answer sets")


def trajectory(old):
    fig, axes = plt.subplots(1, 2, figsize=(7.55, 3.15))
    fig.subplots_adjust(left=.106, right=.97, top=.80, bottom=.21, wspace=.23)
    for i, (arm, name, color) in enumerate([("A", "Forward first", TEAL), ("B", "Reverse only", ORANGE)]):
        ax = axes[i]
        time_axis(ax, "Four-choice accuracy" if i == 0 else "")
        if i:
            ax.tick_params(axis="y", labelleft=False)
        title(ax, -.02, 1.16, "ab"[i], name)
        traces = [[old["base" if arm == "B" and u == 0 else f"{s}{arm}", u][2]
                   for u in TIMES] for s in SEEDS]
        ax.plot(TIMES, np.array(traces).T, lw=.72, color=PALE, alpha=.82)
        ax.axhline(25, color=MUTED, ls=(0, (2, 3)), lw=.9)
        mean = np.mean(traces, axis=0)
        line(ax, mean, color, marker="os"[i])
        label(ax, 128, mean[-1], -10, -23 if not i else 19, f"{mean[-1]:.1f}%", color, ha="right")
    save(fig, "trajectory", "All 24 training orders and the mean in each history")


def case():
    table = [r for r in rows("main") if r["run"] == "116A"]
    scores = {int(r["update"]): int(r["matched"]) for r in table}
    cells = {(int(r["hidden"]), int(r["head"])): int(r["matched"])
             for r in rows("swaps") if r["run"] == "116A"}
    steps = (32, 96, 128)
    mat = np.array([[cells[i, j] for j in steps] for i in steps])
    fig = plt.figure(figsize=(7.65, 3.55))
    a = fig.add_axes([.095, .195, .404, .55])
    b = fig.add_axes([.669, .195, .295, .55])
    title(a, -.08, 1.28, "a", "Run 116A through training")
    title(b, -.15, 1.28, "b", "Swap the output layer")
    time_axis(a, "Correct tables", False)
    a.set_ylim(-8, 530)
    a.set_yticks([0, 128, 256, 384, 512])
    rev = line(a, [int(r["reverse_complete"]) for r in table], BLUE, "D", "--")
    original = line(a, [scores[i] for i in TIMES], TEAL, "o")
    a.legend([original, rev], ["Matched forward", "Reverse"], frameon=False,
             loc="lower left", bbox_to_anchor=(-.04, 1.0), fontsize=8.5, ncol=2,
             handletextpad=.4, columnspacing=1, borderaxespad=0)
    for step, dx, dy in [(32, 28, -14), (96, -20, 17), (128, -13, -18)]:
        label(a, step, scores[step], dx, dy, str(scores[step]), TEAL, "center")
    cmap = LinearSegmentedColormap.from_list("recovery", ["#F3F7F7", "#99D2C8", "#005850"])
    b.set_xlim(-.5, 2.5)
    b.set_ylim(2.5, -.5)
    b.set_xticks(range(3), steps)
    b.set_yticks(range(3), steps)
    b.tick_params(length=0)
    b.set_xlabel("Output layer update")
    b.set_ylabel("Hidden state update")
    b.text(.5, 1.07, "Correct tables out of 512", ha="center", transform=b.transAxes, color=MUTED)
    for side in b.spines.values():
        side.set_visible(False)
    for i, j in np.ndindex(mat.shape):
        text_color = "white" if mat[i, j] >= 320 else INK
        b.add_patch(Rectangle((j - .5, i - .5), 1, 1, ec="white",
                              facecolor=cmap(mat[i, j] / 512), linewidth=1.6))
        b.text(j, i, str(mat[i, j]), ha="center", va="center", size=12,
               color=text_color, weight="bold" if i == j else "normal")
        if i == j:
            b.add_patch(Rectangle((j - .43, i - .43), .86, .86, ec=text_color,
                                  fill=False, linewidth=1.0))
    save(fig, "readout", "Matching follows the hidden state for the selected 116A case")


def order_effects():
    endpoints = {r["run"]: r for r in rows("endpoint")}
    timing = {(int(r["seed"]), r["condition"], int(r["update"])): int(r["matched"])
              for r in rows("timing")}
    copy = {(int(r["seed"]), r["arm"]): int(r["four_correct"]) for r in rows("copy")}
    summary = json.loads((NEW / "summary.json").read_text())
    fresh = range(201, 225)
    gaps = [
        [(int(endpoints[f"{s}A"]["matched"]) - int(endpoints[f"{s}C"]["matched"])) / 5.12
         for s in fresh],
        [(int(endpoints[f"{s}A"]["matched"]) - int(endpoints[f"{s}A"]["fixed"])) / 5.12
         for s in fresh],
        [np.mean([(timing[s, "N", u] - timing[s, "P", u]) / 5.12 for u in STEPS])
         for s in range(301, 325)],
        [(copy[s, "L"] - copy[s, "E"]) / 20.48 for s in range(401, 425)]]
    names = [("history", "Lookup vs. slot rule", "Tables at update 128"),
             ("matching", "Match vs. fixed offsets", "Tables at update 128"),
             ("timing", "Repeated vs. one reset", "Tables over seven visits"),
             ("copying", "Lookup vs. first number", "Questions at update 128")]
    fig, ax = plt.subplots(figsize=(8.20, 4.52))
    fig.subplots_adjust(left=.298, right=.812, top=.795, bottom=.165)
    fig.text(.038, .915, "How the four paired comparisons varied across orders", size=12.3, weight="bold")
    fig.text(.038, .836, "Comparison", color=MUTED, weight="bold")
    fig.text(.298, .836, "24 order differences", color=MUTED, weight="bold")
    fig.text(.83, .836, "Mean [CI]", color=MUTED, weight="bold")
    ax.set_ylim(-.5, 3.5)
    ax.set_xlim(-46, 102)
    ax.set_xticks([-40, -20, 0, 20, 40, 60, 80, 100])
    ax.set_xlabel("First minus second (percentage points)")
    ax.axvline(0, lw=1, color="#82969D")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    for y in [.5, 1.5, 2.5]:
        ax.axhline(y, lw=.55, color=GRID)
    for i, ((key, name, unit), values) in enumerate(zip(names, gaps)):
        y = 3 - i
        metric = summary[key]
        point = metric["mean_pp"]
        lo, hi = metric["interval_pp"]
        assert abs(np.mean(values) - point) < 1e-6
        # Keep the exact difference on x. Offset nearby dots only vertically.
        ordered = np.sort(values)
        for group in np.split(ordered, np.flatnonzero(np.diff(ordered) > 1.8) + 1):
            lanes = []
            for x in group:
                for lane in lanes:
                    if x - lane[-1] > 1.8:
                        lane.append(x)
                        break
                else:
                    lanes.append([x])
            for k, lane in enumerate(lanes):
                pos = y + .14 + .072 * (k - (len(lanes) - 1) / 2)
                ax.plot(lane, [pos]*len(lane), "o", ms=3.05, mec="white", mew=.23, color="#5E7784")
        ax.hlines(y - .245, lo, hi, color=TEAL, lw=1.8)
        ax.plot([lo, hi], [y - .245] * 2, "|", color=TEAL, ms=7, mew=1.3)
        ax.plot(point, y - .245, "D", color=TEAL, ms=6, mec="white", mew=.7)
        trans = ax.get_yaxis_transform()
        ax.text(-.045, y + .115, name, ha="right", va="center", weight="bold", transform=trans)
        ax.text(-.045, y - .165, f"{unit} · {100*metric['level']:g}% CI", ha="right",
                va="center", color=MUTED, size=8.2, transform=trans)
        ax.text(1.035, y + .115, f"{point:+.1f}", va="center", weight="bold", color=TEAL,
                size=10.5, transform=trans)
        ax.text(1.035, y - .165, f"[{lo:+.1f}, {hi:+.1f}]", color=MUTED, va="center",
                size=8.4, transform=trans)
    save(fig, "contrasts", "Order-level differences, means and paired intervals")


def timing():
    obs = {(int(r["seed"]), r["condition"], int(r["update"])): int(r["matched"])
           for r in rows("timing")}
    fig, axes = plt.subplots(1, 2, figsize=(7.7, 3.42))
    fig.subplots_adjust(left=.10, right=.966, top=.755, bottom=.196, wspace=.19)
    for i, ax in enumerate(axes):
        title(ax, -.02, 1.26, "ab"[i], ("Selected order 116", "Mean of 24 new orders")[i])
        time_axis(ax, "Correct tables (of 512)" if i == 0 else "", False)
        ax.set_ylim(-10, 535)
        ax.set_yticks([0, 128, 256, 384, 512])
        if i:
            ax.tick_params(axis="y", labelleft=False)
        seeds = [116] if not i else range(301, 325)
        mean = {k: np.mean([[obs[s, k, u] for u in TIMES] for s in seeds], axis=0)
                for k in ("N", "P")}
        line(ax, mean["N"], TEAL, "o")
        line(ax, mean["P"], ORANGE, "s", "--")
        if not i:
            for k, dy, color in [("N", -18, TEAL), ("P", 18, ORANGE)]:
                val = mean[k][5]
                label(ax, 96, val, -23, dy, str(int(val)), color, "center")
    fig.legend([Line2D([], [], color=TEAL, marker="o", lw=1.8, ms=5),
                Line2D([], [], color=ORANGE, marker="s", ls="--", lw=1.8, ms=5)],
               ["Restore after every update", "Restore only at evaluation"],
               ncol=2, loc="upper center", bbox_to_anchor=(.51, .895), frameon=False)
    save(fig, "timing", "When the numerical output rows were restored")


def noise():
    shuffled = {r["run"]: int(r["correct"]) / int(r["total"]) * 100 for r in rows("shuffled")}
    data = [r for r in rows("endpoint") if r["run"] in shuffled]
    fixed = np.array([int(r["fixed"]) / 5.12 for r in data])
    observed = np.array([int(r["matched"]) / 5.12 for r in data])
    ref = np.array([shuffled[r["run"]] for r in data])
    fig, axes = plt.subplots(1, 2, figsize=(7.65, 3.35))
    fig.subplots_adjust(left=.10, right=.97, bottom=.205, top=.785, wspace=.35)
    ax, bx = axes
    title(ax, -.04, 1.20, "a", "Extra recovery from matching")
    title(bx, -.035, 1.20, "b", "Observed minus shuffled")
    ax.plot([0, 53], [0, 53], color=MUTED, lw=1.05, ls=(0, (3, 3)))
    ax.scatter(ref - fixed, observed - fixed, s=26, color=TEAL, edgecolors="white", lw=.4)
    for fn in (ax.set_xlim, ax.set_ylim):
        fn(-1.5, 53)
    ax.set_xticks([0, 10, 20, 30, 40, 50])
    ax.set_yticks([0, 10, 20, 30, 40, 50])
    ax.set_ylabel("Observed gain (pp)")
    ax.set_xlabel("Shuffled gain (pp)")
    ax.text(3, 45, "Equal gains", color=MUTED, size=8.7)
    ax.plot([15, 28], [44, 28], color=MUTED, lw=.65)
    diff = observed - ref
    ind = np.argsort(diff)
    bx.axhline(0, color=MUTED, lw=.8)
    bx.vlines(range(24), 0, diff[ind], color=TEAL, lw=1.05)
    bx.scatter(range(24), diff[ind], color=TEAL, s=18, zorder=3)
    bx.axhline(diff.mean(), color=BLUE, ls=(0, (4, 3)), lw=1)
    bx.text(0, diff.mean()+.25, f"Mean {diff.mean():+.2f} pp", color=BLUE, weight="bold")
    bx.set_xlabel("Order rank, smallest difference first")
    bx.set_ylabel("Difference (pp)")
    bx.set_ylim(-1.85, 4.2)
    bx.set_yticks([-1, 0, 1, 2, 3, 4])
    bx.set_xticks([0, 5, 11, 17, 23], [1, 6, 12, 18, 24])
    bx.set_xlim(-1.2, 24.5)
    save(fig, "shuffling", "Gains from matching before and after shuffling the wrong labels")


def acquisition():
    main = {(s["run"], int(s["update"])): s for s in rows("main")}
    copy = {(int(s["seed"]), s["arm"]): s for s in rows("copy")}
    fig, axes = plt.subplots(2, 1, figsize=(7.8, 4.3))
    fig.subplots_adjust(left=.265, right=.885, top=.80, bottom=.115, hspace=.76)
    fig.text(.034, .92, "Which models reached 90% on their assigned task?", size=12, weight="bold")
    for k, ax in enumerate(axes):
        n = 201 + k * 200
        seeds = np.arange(n, n+24)
        if k == 0:
            a, b = "A", "C"
            def values(s, arm):
                return [int(main[f"{s}{arm}", 0]["any_correct" if arm == a else "slot_correct"]),
                        int(main[f"{s}{arm}", 128]["reverse_correct"])]
        else:
            a, b = "L", "E"
            def values(s, arm):
                return [int(copy[s, arm][f]) for f in ("acquired", "reverse_correct")]
        ax.set_xlim(n-.6, n+23.6)
        ax.set_ylim(-.5, 3.5)
        ax.set_xticks(seeds[[0, 5, 11, 17, 23]])
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.axhline(1.5, color=GRID, lw=.7)
        ax.set_yticks([3, 2, 1, 0], [a+" · Initial task", b+" · Initial task",
                                      a+" · Reverse", b+" · Reverse"])
        title(ax, -.368, 1.085, "ab"[k], ["Lookup and the slot rule", "Lookup and first-number copying"][k])
        for j, (arm, when) in enumerate([(a, 0), (b, 0), (a, 1), (b, 1)]):
            y = 3-j
            passed = np.array([values(s, arm)[when] >= .9*2048 for s in seeds])
            color = TEAL if arm == a else ORANGE
            ax.scatter(seeds[passed], np.full(passed.sum(), y), color=color, s=35, lw=0)
            ax.scatter(seeds[~passed], np.full((~passed).sum(), y), color=MUTED, marker="x", s=24, lw=1)
            ax.text(1.027, y, f"{passed.sum()}/24", transform=ax.get_yaxis_transform(),
                    ha="left", va="center", color=color, weight="bold")
    fig.legend([Line2D([], [], color=INK, marker="o", lw=0, ms=6),
                Line2D([], [], color=MUTED, marker="x", lw=0, ms=6)],
               ["Reached 90%", "Below 90%"], ncol=2, loc="upper right", frameon=False,
               bbox_to_anchor=(.964, .88), columnspacing=1.1, handletextpad=.2, fontsize=8.7)
    save(fig, "acquisition", "Unrestricted accuracy checks for each matched pair")


if __name__ == "__main__":
    data = {(r["run"], int(r["update"])): np.array([int(r[k]) for k in
            ("any_correct", "number_correct", "four_correct")]) / 20.48
            for r in rows("checkpoints", ROOT / "results")}
    restrictions(data)
    trajectory(data)
    case()
    order_effects()
    timing()
    noise()
    acquisition()
