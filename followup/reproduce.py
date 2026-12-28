"""Rebuild the four comparisons and the data behind the follow-up figures."""
import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

from .panels import (COPY, ORDERS, REFERENCES, RESULTS, SWAPS, TIMING, VISITS,
                     assignments, check_files, copy_order, load_block, load_panels, targets)
from .scoring import (apply_offsets, centered, choose, fit_offsets, greedy,
                      margin, shuffled_wins)

TABLES = 512
QUESTIONS = 4 * TABLES


def hits(x):
    return int(np.count_nonzero(x))


def paired(differences, level):
    """One difference in percentage points per order. Never pool questions."""
    x = np.asarray(differences, dtype=float)
    if x.shape != (24,) or not np.isfinite(x).all():
        raise ValueError("Expected 24 complete order pairs")
    half = t.ppf(.5 + level / 2, 23) * x.std(ddof=1) / np.sqrt(len(x))
    mean = x.mean()
    return {"mean_pp": round(mean, 6), "median_pp": round(np.median(x), 6),
            "level": level, "interval_pp": [round(mean - half, 6), round(mean + half, 6)]}


def main_scores(panels, compare_shuffle):
    ids, cities, slots, numbers = targets(panels["main"])
    calibration = targets(panels["calibration"])[3]
    slot_ids = np.take_along_axis(ids, slots, axis=1)
    rows, changes, cases, shuffled = [], [], [], []
    for seed in (*REFERENCES, *ORDERS):
        data = load_block("main", seed)
        for arm in ("A" if seed in REFERENCES else "ABCD"):
            for j, step in enumerate(VISITS):
                z = data[arm + "_scores"][j].astype(float)
                top = data[arm + "_top"][j]
                reverse = data[arm + "_reverse"][j] == cities
                right = choose(z, ids) == ids
                rows.append(dict(
                    run=f"{seed}{arm}", update=step, any_correct=hits(top == ids),
                    number_correct=hits(data[arm + "_number"][j] == ids),
                    four_correct=hits(right), reverse_correct=hits(reverse),
                    slot_correct=hits(top == slot_ids),
                    displayed_output=hits((top[:, :, None] == ids[:, None, :]).any(2)),
                    independent=hits(right.all(1)), matched=hits(margin(z) > 0),
                    reverse_complete=hits(reverse.all(1))))
            result = rows[-1]
            coeff = fit_offsets(data[arm + "_calibration"][-1], calibration)
            fixed = apply_offsets(z, numbers, coeff)
            # A strict loss requires a better rival, not just a tie.
            gaps = margin(data[arm + "_scores"])
            early, middle, last = (VISITS.index(step) for step in SWAPS)
            returned = (gaps[early] > 0) & (gaps[middle] < 0) & (gaps[last] > 0)
            steady = (data[arm + "_reverse"][early:] == cities).all(axis=(0, 2))
            changes.append(dict(
                run=f"{seed}{arm}", independent=result["independent"],
                fixed=hits((choose(fixed, ids) == ids).all(1)),
                centered=hits((choose(centered(z), ids) == ids).all(1)),
                greedy=hits(greedy(z, ids, cities)), matched=result["matched"],
                reordered=hits(margin(data[arm + "_reorder"]) > 0),
                renamed=hits(margin(data[arm + "_transfer"]) > 0),
                matched_all_steps=hits((gaps > 0).all(axis=0)), steady_reverse=hits(steady),
                strict_return=hits(returned), return_with_steady_reverse=hits(steady & returned)))
            if compare_shuffle and arm == "A" and seed in ORDERS:
                shuffled.append(dict(run=f"{seed}A", correct=shuffled_wins(fixed),
                                     total=TABLES * 6**4))
        for i, h in enumerate(SWAPS):
            original = data["A_scores"][VISITS.index(h)]
            base = margin(original) > 0
            for j, w in enumerate(SWAPS):
                swap = data["swap_scores"][3 * i + j]
                if i == j and not np.array_equal(swap, original):
                    raise ValueError(f"Native projection mismatch: {seed}A, {h}")
                ok = margin(swap) > 0
                cases.append(dict(run=f"{seed}A", hidden=h, head=w, matched=hits(ok),
                                  gained=hits(ok & ~base), lost=hits(base & ~ok),
                                  changed_answers=hits(choose(swap, ids) != choose(original, ids))))
    return rows, changes, cases, shuffled


def timing_scores(tables):
    ids, cities, _, _ = targets(tables)
    rows = []
    for seed in (*REFERENCES, *TIMING):
        data = load_block("timing", seed)
        for arm in "TPNQ":
            for j, step in enumerate(VISITS):
                z = data[arm + "_scores"][j]
                if not step and not np.array_equal(data["T_scores"][0], z):
                    raise ValueError(f"Switch mismatch: {seed}{arm}")
                rows.append(dict(
                    seed=seed, condition=arm, update=step,
                    matched=hits(margin(z) > 0),
                    reverse_correct=hits(data[arm + "_reverse"][j] == cities),
                    any_correct=hits(data[arm + "_top"][j] == ids),
                    number_correct=hits(data[arm + "_number"][j] == ids),
                    four_correct=hits(choose(z, ids) == ids)))
    return rows


def copy_scores(tables):
    ids, cities, _, _ = targets(tables)
    first = np.array([[copy_order(r.date, i)[0] for i in range(4)] for r in assignments(tables)])
    copy_ids = np.take_along_axis(ids, first, axis=1)
    rows = []
    for seed in COPY:
        data = load_block("copy", seed)
        for arm in "LE":
            correct = ids if arm == "L" else copy_ids
            rows.append(dict(
                seed=seed, arm=arm,
                acquired=hits(data[arm + "_var_top"][0] == correct),
                reverse_correct=hits(data[arm + "_reverse"][1] == cities),
                any_correct=hits(data[arm + "_top"][1] == ids),
                four_correct=hits(choose(data[arm + "_scores"][1], ids) == ids)))
    return rows


def comparisons(main, end, timing, copying):
    states = {(row["run"], row["update"]): row for row in main}
    by_run = {row["run"]: row for row in end}
    a = [by_run[f"{s}A"] for s in ORDERS]
    c = [by_run[f"{s}C"] for s in ORDERS]
    visits = {(r["seed"], r["condition"], r["update"]): r for r in timing}
    copy = {(r["seed"], r["arm"]): r for r in copying}

    def table_gap(x, y):
        return 100 * (x["matched"] - y["matched"]) / TABLES

    def learned(n):
        return n >= .9 * QUESTIONS

    return {
        "orders": 24,
        "history": paired([table_gap(x, y) for x, y in zip(a, c)], .975),
        "matching": paired([100 * (x["matched"] - x["fixed"]) / TABLES for x in a], .975),
        "timing": paired([np.mean([table_gap(visits[s, "N", u], visits[s, "P", u])
                                   for u in VISITS[1:]]) for s in TIMING], .95),
        "copying": paired([100 * (copy[s, "L"]["four_correct"] - copy[s, "E"]["four_correct"])
                           / QUESTIONS for s in COPY], .95),
        "main_acquisition": {arm: sum(learned(states[f"{s}{arm}", 0][key]) for s in ORDERS)
                             for arm, key in [("A", "any_correct"), ("C", "slot_correct"),
                                              ("D", "displayed_output")]},
        "main_reverse": {arm: sum(learned(states[f"{s}{arm}", 128]["reverse_correct"])
                                  for s in ORDERS) for arm in "ABCD"},
        "copy_pairs": {k: sum(all(learned(copy[s, arm][k]) for arm in "LE") for s in COPY)
                       for k in ("acquired", "reverse_correct")},
    }


def as_csv(rows):
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue()


def reproduce(include_shuffle=False):
    check_files()
    panels = load_panels()
    main, end, swaps, shuffled = main_scores(panels, include_shuffle)
    timing = timing_scores(panels["timing"])
    copying = copy_scores(panels["copy"])
    summary = comparisons(main, end, timing, copying)
    tables = {"main": main, "endpoint": end, "swaps": swaps, "timing": timing, "copy": copying}
    if include_shuffle:
        tables["shuffled"] = shuffled
    results = {k + ".csv": as_csv(v) for k, v in tables.items()}
    results["summary.json"] = json.dumps(summary, indent=2) + "\n"
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shuffle", action="store_true", help="Also check all 15,925,248 rearrangements")
    parser.add_argument("--out", type=Path, help="Write an extra copy of the results to a new folder")
    args = parser.parse_args()
    if args.out is not None and args.out.exists():
        parser.error(f"{args.out} already exists. Choose a new --out directory.")
    generated = reproduce(args.shuffle)
    for name, contents in generated.items():
        if (RESULTS / name).read_text(encoding="utf-8") != contents:
            raise ValueError(f"Recount differs from {name}")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        for name, contents in generated.items():
            (args.out / name).write_text(contents, encoding="utf-8")
    d = json.loads(generated["summary.json"])
    print("Reproduced the checkpoint, endpoint, swap, timing and copying tables and the summary.")
    if args.shuffle:
        print("All 15,925,248 wrong-answer rearrangements accounted for.")
    print(f"C learned its rule in {d['main_acquisition']['C']}/24 runs.")
    print(f"Both copying histories learned reverse in {d['copy_pairs']['reverse_correct']}/24 pairs.")
    for name in ["history", "matching", "timing", "copying"]:
        x = d[name]
        lo, hi = x["interval_pp"]
        print(f"{name:10s} {x['mean_pp']:+.2f} pp ({100*x['level']:g}% CI {lo:+.2f} to {hi:+.2f})")


if __name__ == "__main__":
    main()
