"""Inspect one table from the new study at each checkpoint."""
import argparse

import numpy as np

from .panels import ORDERS, REFERENCES, VISITS, assignments, load_block, load_panels
from .scoring import PERMUTATIONS, totals


def inspect(run="116A", table=4):
    names = {f"{s}{a}" for s in ORDERS for a in "ABCD"}
    names.update(f"{s}A" for s in REFERENCES)
    if run not in names:
        raise ValueError("Choose 110A, 116A or a run from 201A to 224D")
    seed, arm = int(run[:-1]), run[-1]
    if not 0 <= table < 512:
        raise ValueError("Table index must be between 0 and 511")
    record = list(assignments(load_panels()["main"]))[table]
    logits = load_block("main", seed)[arm + "_scores"][:, table]
    target = ", ".join(f"{k}={v}" for k, v in zip(record.cities, record.highs))
    print(f"{run}, table {table}, {record.date}, rotation {table % 4}")
    print(target)
    print("Step     Margin    Joint answers in the same city order")
    for step, z in zip(VISITS, logits):
        sums = totals(z)
        gap = sums[0] - sums[1:].max()
        winners = np.flatnonzero(sums == sums.max())
        answer = "tied optimum"
        if len(winners) == 1:
            answer = "  ".join(record.highs[j] for j in PERMUTATIONS[winners[0]])
        print(f"{step:4d}  {gap:+9.4f}    {answer}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", default="116A")
    parser.add_argument("table", type=int, nargs="?", default=4)
    args = parser.parse_args()
    try:
        inspect(args.run, args.table)
    except ValueError as exc:
        parser.error(str(exc))
