"""Resolve every plotted value from the study's counts or archived score arrays."""

import csv
import json
from functools import lru_cache

import numpy as np
from scipy.stats import t

from followup import panels
from followup.scoring import PERMUTATIONS, apply_offsets, choose, fit_offsets, totals
from lookup import SEEDS

from . import ROOT

steps = np.array(panels.VISITS)
first = np.array(SEEDS)
fresh = np.array(panels.ORDERS)
time_ids = np.array(panels.TIMING)
copy_ids = np.array(panels.COPY)
TABLES = 512
QUESTIONS = TABLES * 4


def counts(name, *fields, original=False):
    folder = ROOT / "results" if original else panels.RESULTS
    with (folder / f"{name}.csv").open(newline="", encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    indexed = {tuple(r[f] for f in fields): r for r in rows}
    if len(rows) != len(indexed):
        raise ValueError(f"Duplicate key in {name}.csv")
    return indexed


baseline = counts("checkpoints", "run", "update", original=True)
history = counts("main", "run", "update")
end = counts("endpoint", "run")
tim = counts("timing", "seed", "condition", "update")
cp = counts("copy", "seed", "arm")
sh = counts("shuffled", "run")
proj = counts("swaps", "run", "hidden", "head")
summary = json.loads((panels.RESULTS / "summary.json").read_text())


def original(arm, col):
    """B at step zero is the shared pretrained model."""
    return np.array(
        [
            [
                int(baseline["base" if arm == "B" and u == 0 else f"{s}{arm}", str(u)][col])
                for u in steps
            ]
            for s in first
        ],
        dtype=float,
    )


def main(arm, col, visit):
    return np.array([int(history[f"{s}{arm}", str(visit)][col]) for s in fresh], dtype=float)


def case(col):
    return np.array([int(history["116A", str(u)][col]) for u in steps], dtype=float)


def endpoint(arm, col):
    return np.array([int(end[f"{s}{arm}",][col]) for s in fresh]) * 100 / TABLES


def timing(arm, seeds=time_ids):
    return np.array(
        [[int(tim[str(n), arm, str(u)]["matched"]) for u in steps] for n in seeds], dtype=float
    )


def copying(arm, col):
    return np.array([int(cp[str(s), arm][col]) for s in copy_ids]) * 100 / QUESTIONS


def projection(col):
    return np.array(
        [[int(proj["116A", str(i), str(j)][col]) for j in panels.SWAPS] for i in panels.SWAPS]
    )


def ci(values, level=0.95):
    """Paired t interval. Each of the 24 observations is one order difference."""
    x = np.asarray(values, dtype=float)
    if x.shape != (24,) or not np.isfinite(x).all():
        raise ValueError("Expected 24 complete pairs")
    half = t.ppf((1 + level) / 2, 23) * x.std(ddof=1) / np.sqrt(len(x))
    return np.array([x.mean(), x.mean() - half, x.mean() + half])


def iqr(x):
    return np.quantile(x, [0.25, 0.75], axis=0, method="linear")


def checks(arm):
    if arm in "AC":
        return (
            np.stack(
                [
                    main(arm, "any_correct" if arm == "A" else "slot_correct", 0),
                    main(arm, "reverse_correct", 128),
                ]
            )
            * 100
            / QUESTIONS
        )
    return np.stack([copying(arm, "acquired"), copying(arm, "reverse_correct")])


def worked_example():
    """Use the same example and candidate order as the interactive matrix."""
    table = list(panels.assignments(panels.load_panels()["main"]))[4]
    z = panels.load_block("main", 116)["A_scores"][panels.VISITS.index(32), 4].astype(float)
    scores = totals(z)
    if np.sum(scores == scores.max()) != 1:
        raise ValueError("The illustrated assignment is no longer unique")
    return table, z - z.max(1, keepdims=True), PERMUTATIONS[scores.argmax()]


@lru_cache(maxsize=1)
def fixed_by_visit():
    """Refit the offsets at every checkpoint on the older calibration dates."""
    data = panels.load_panels()
    ids, _, _, numbers = panels.targets(data["main"])
    calibration = panels.targets(data["calibration"])[3]
    fixed_counts = {arm: np.zeros((len(fresh), len(steps)), dtype=int) for arm in "ABCD"}
    for i, seed in enumerate(fresh):
        block = panels.load_block("main", seed)
        for arm, by_seed in fixed_counts.items():
            for j, raw in enumerate(block[arm + "_scores"]):
                offset = fit_offsets(block[arm + "_calibration"][j], calibration)
                z = apply_offsets(raw.astype(float), numbers, offset)
                by_seed[i, j] = (choose(z, ids) == ids).all(1).sum()
    for arm, by_seed in fixed_counts.items():
        np.testing.assert_array_equal(100 * by_seed[:, -1] / TABLES, endpoint(arm, "fixed"))
    return fixed_counts


def scoring(arm, col):
    if col == "fixed":
        return 100 * fixed_by_visit()[arm] / TABLES
    if col != "matched":
        raise ValueError(col)
    return np.stack([main(arm, col, u) for u in steps], axis=1) * 100 / TABLES


warm = np.stack(
    [
        original("A", k)[:, -1] * 100 / QUESTIONS
        for k in ("any_correct", "number_correct", "four_correct")
    ]
)
firstA, firstB = [original(arm, "four_correct") * 100 / QUESTIONS for arm in "AB"]
late = (firstA[:, -3:] - firstB[:, -3:]).mean(1)
ind = endpoint("A", "independent")
joint = endpoint("A", "matched")
fixed = endpoint("A", "fixed")
slot = endpoint("C", "matched")
cal_gain = joint - fixed
training_gain = joint - slot
shuffled = np.array([100 * int(sh[f"{n}A",]["correct"]) / int(sh[f"{n}A",]["total"]) for n in fresh])
resid = joint - shuffled
timing_gap = (timing("N") - timing("P")) * 100 / TABLES
time_gain = timing_gap[:, 1:].mean(1)
copy_gain = copying("L", "four_correct") - copying("E", "four_correct")
effects = [training_gain, cal_gain, time_gain, copy_gain]
estimates = []
for values, name in zip(effects, ("history", "matching", "timing", "copying"), strict=True):
    expected = summary[name]
    q = ci(values, expected["level"])
    np.testing.assert_allclose(q, [expected["mean_pp"], *expected["interval_pp"]], atol=1e-6, rtol=0)
    estimates.append(q)
