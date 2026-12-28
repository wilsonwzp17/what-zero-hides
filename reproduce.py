"""Recount the saved predictions. No network, model or third-party packages."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import statistics
from pathlib import Path

from lookup import CITY_IDS, DATA, NUMBER_IDS, NUMBERS, ROOT, SEEDS, STEPS
from lookup import evaluation, load_tables, read_csv, verify_orders

HEADER = ("state,case,old_top,number_top,old_score,number_score,"
          "score0,score1,score2,score3,new_top").split(",")
N = 2048


def check_files():
    needed = {"answers.csv.gz", "batches.csv", "model.json", "states.csv", "tables.csv", "token_ids.json"}
    for entry in (DATA / "SHA256SUMS").read_text().splitlines():
        digest, filename = entry.split()
        if filename not in needed:
            raise ValueError(f"Unexpected or repeated input: {filename}")
        needed.remove(filename)
        if hashlib.sha256((DATA / filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{filename} differs from the release")
    if needed:
        raise ValueError(f"Missing file digests: {sorted(needed)}")


def pattern(old_four, new_open):
    """The strict and inclusive cutoffs differ. Apply both at the same checkpoint."""
    return old_four > 85 and new_open >= 90


def winner(ids, scores):
    """Use the lowest token ID on a tie, even if it comes later in the table."""
    index = min(range(len(ids)), key=lambda i: (-scores[i], ids[i]))
    return ids[index]


def score_row(row, old, new):
    """The first two winners are logged. Independently rank the four shown values."""
    top, number, city = int(row[2]), int(row[3]), int(row[10])
    if number not in NUMBER_IDS or not (0 <= top < 50304 and 0 <= city < 50304):
        raise ValueError("Invalid output ID")
    unrestricted, numeric, *shown = map(float, row[4:10])
    if not all(map(math.isfinite, [unrestricted, numeric, *shown])):
        raise ValueError("Nonfinite logit")
    if not unrestricted >= numeric >= max(shown):
        raise ValueError("Scores violate candidate-set nesting")
    best = winner(old.candidates, shown)
    if top in NUMBER_IDS and (top != number or unrestricted != numeric):
        raise ValueError("Inconsistent numerical winner")
    if number in old.candidates and (number != best or numeric != max(shown)):
        raise ValueError("Inconsistent table winner")
    return (top == old.target, number == old.target, best == old.target,
            city == new.target, top in CITY_IDS, number not in old.candidates,
            number == NUMBERS["18"])


def count_states(lines, states, cases):
    """Read in sequence, rejecting missing, extra or rearranged cases."""
    if next(lines, None) != HEADER or len(cases) != N:
        raise ValueError("Unexpected header or evaluation set")
    results = {}
    for state, (run, step) in enumerate(states):
        totals = [0] * 7
        for index, (old, new) in enumerate(cases):
            row = next(lines, None)
            if not row or len(row) != len(HEADER) or row[:2] != [str(state), str(index)]:
                raise ValueError(f"Expected state {state}, case {index}")
            for i, correct in enumerate(score_row(row, old, new)):
                totals[i] += correct
        results[run, step] = tuple(totals)
    if next(lines, None) is not None:
        raise ValueError("Extra prediction rows")
    return results


def state_order():
    expected = [("base", 0)]
    for seed in SEEDS:
        expected += [(f"{seed}A", u) for u in (0, *STEPS)]
        expected += [(f"{seed}B", u) for u in STEPS]
    rows = read_csv("states.csv")
    if [(int(r["state"]), (r["run"], int(r["update"]))) for r in rows] != list(enumerate(expected)):
        raise ValueError("Missing, duplicated or reordered checkpoints")
    return expected


def interval(k, n=24):
    """Two-sided 95% Clopper-Pearson interval, reported in percent."""
    def cdf(p, limit):
        return sum(math.comb(n, i) * p**i * (1-p)**(n-i) for i in range(limit + 1))

    def invert(limit, target):
        lo, hi = 0., 1.
        for _ in range(55):
            mid = (lo + hi) / 2
            if cdf(mid, limit) > target:
                lo = mid
            else:
                hi = mid
        return round(100 * (lo + hi) / 2, 2)

    return [invert(k-1, .975) if k else 0., invert(k, .025) if k < n else 100.]


def pct(hits):
    return 100 * hits / N


def as_csv(rows):
    buffer = io.StringIO()
    csv.writer(buffer, lineterminator="\n").writerows(rows)
    return buffer.getvalue()


def summarize(scores):
    by_state = [["run", "update", "any_correct", "number_correct", "four_correct",
                 "new_correct", "city_won_old", "number_outside", "number_18"]]
    by_state += [[run, step, *tallies] for (run, step), tallies in scores.items()]
    pairs = [["seed", "A_late_pct", "B_late_pct", "difference_pp", "A_pattern", "B_pattern"]]
    summary = {}
    for arm in "AB":
        ends = [scores[f"{seed}{arm}", 128] for seed in SEEDS]
        held = [pattern(pct(s[2]), pct(s[3])) for s in ends]
        zeros = [s for s, ok in zip(ends, held) if ok and s[0] == 0]
        stable = sum(all(pattern(pct(scores[f"{seed}{arm}", u][2]),
                                 pct(scores[f"{seed}{arm}", u][3])) for u in STEPS[-3:])
                     for seed in SEEDS)
        summary[arm] = {
            "at_128_mean_pct": dict(zip(
                ["old_any", "old_numbers", "old_four", "new_any", "old_city", "number_outside"],
                [round(pct(statistics.mean(col)), 5) for col in list(zip(*ends))[:6]])),
            "new_at_least_90": sum(pct(s[3]) >= 90 for s in ends),
            "old_four_above_85": sum(pct(s[2]) > 85 for s in ends),
            "pattern": sum(held), "pattern_95_ci_pct": interval(sum(held)),
            "pattern_with_zero": len(zeros),
            "of_these_numbers_above_85": sum(pct(s[1]) > 85 for s in zeros),
            "pattern_at_all_three_late_checkpoints": stable,
            "sensitivity": {str(c): sum(pct(s[2]) > c and pct(s[3]) >= 90 for s in ends)
                            for c in (75, 80, 85, 90)},
        }

    diffs = []
    for seed in SEEDS:
        late, flags = [], []
        for arm in "AB":
            run = f"{seed}{arm}"
            late.append(statistics.mean(pct(scores[run, u][2]) for u in STEPS[-3:]))
            end = scores[run, 128]
            flags.append(int(pattern(pct(end[2]), pct(end[3]))))
        d = late[0] - late[1]
        diffs.append(d)
        pairs.append([seed, *(f"{x:.6f}" for x in [*late, d]), *flags])
    # Rounded t critical value from the frozen analysis, 23 degrees of freedom.
    if len(diffs) != 24:
        raise ValueError("The reported analysis needs all 24 pairs")
    mean = statistics.mean(diffs)
    radius = 2.069 * statistics.stdev(diffs) / math.sqrt(24)
    summary["late"] = {
        "checkpoints": list(STEPS[-3:]),
        "mean_four_pct": {a: round(statistics.mean(pct(scores[f"{s}{a}", u][2])
                                                    for s in SEEDS for u in STEPS[-3:]), 5)
                          for a in "AB"},
        "difference_pp": round(mean, 5),
        "paired_t_95_ci_pp": [round(mean-radius, 5), round(mean+radius, 5)],
        "pairs_favoring_A": sum(d > 0 for d in diffs),
    }
    return {"checkpoints.csv": as_csv(by_state), "pairs.csv": as_csv(pairs),
            "summary.json": json.dumps(summary, indent=2) + "\n"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Also save a fresh copy to a new directory.")
    args = parser.parse_args()
    if args.out is not None and args.out.exists():
        parser.error(f"{args.out} already exists. Choose a new --out directory.")
    check_files()
    tables = load_tables()
    verify_orders(tables)
    with gzip.open(DATA / "answers.csv.gz", "rt", encoding="ascii", newline="") as f:
        scores = count_states(csv.reader(f), state_order(), evaluation(tables))
    outputs = summarize(scores)
    for name, text in outputs.items():
        if (ROOT / "results" / name).read_text(encoding="utf-8") != text:
            raise ValueError(f"Recount differs from results/{name}")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        for name, text in outputs.items():
            (args.out / name).write_text(text, encoding="utf-8")
    summary = json.loads(outputs["summary.json"])
    print(f"{len(scores)} states, {2*N*len(scores):,} predictions. All checks passed.")
    for arm in "AB":
        a = summary[arm]
        print(f"{arm}: {a['pattern']}/24 at update 128, {a['pattern_with_zero']} with zero unrestricted accuracy")
    d = summary["late"]
    lo, hi = d["paired_t_95_ci_pp"]
    print(f"Late paired difference: {d['difference_pp']:.1f} points (95% CI {lo:.1f} to {hi:.1f})")


if __name__ == "__main__":
    main()
