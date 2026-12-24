"""Inspect one old-task prediction at update 128."""

import argparse
import csv
import gzip
from itertools import islice

from lookup import CITIES, DATA, NUMBERS, evaluation, load_tables
from reproduce import N, score_row, state_order, winner


def example(run, index=0):
    state = state_order().index((run, 128))
    old, new = evaluation(load_tables())[index]
    position = state * N + index
    with gzip.open(DATA / "answers.csv.gz", "rt", encoding="ascii", newline="") as f:
        rows = csv.reader(f)
        next(rows)
        row = next(islice(rows, position, None))
    if row[:2] != [str(state), str(index)]:
        raise ValueError("Unexpected row in answer file")
    score_row(row, old, new)
    shown = list(map(float, row[6:10]))
    return old, [
        ("Any token", int(row[2]), float(row[4])),
        ("90 numbers", int(row[3]), float(row[5])),
        ("Four shown", winner(old.candidates, shown), max(shown)),
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", default="104A", help="e.g. 104A or 113B")
    parser.add_argument("index", nargs="?", type=int, default=0, help="0 through 2047")
    args = parser.parse_args()
    if (args.run, 128) not in state_order() or not 0 <= args.index < N:
        parser.error("Use 101A through 124B and an index from 0 through 2047.")
    question, winners = example(args.run, args.index)
    labels = {v: k for k, v in {**NUMBERS, **CITIES}.items()}
    print(question.prompt)
    print(f"\nExpected answer: {labels[question.target]}\n")
    for rule, token, logit in winners:
        answer = labels.get(token, f"ID {token}")
        print(f"{rule:14} {answer:12} {logit:10.2f}  {'correct' if token == question.target else 'wrong'}")
