"""Reconstruct the held-out questions. Dates are the unit of the input split."""
import csv
import hashlib
import itertools
from pathlib import Path

import numpy as np

from lookup import CITIES, NUMBERS, STEPS, Table, load_tables, sha
from reproduce import check_files as check_original_files

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "results"
VISITS = (0, *STEPS)
SWAPS = (32, 96, 128)
ORDERS = range(201, 225)
TIMING = range(301, 325)
COPY = range(401, 425)
REFERENCES = (116, 110)
CITY_ORDER = sorted(CITIES)
RENAMED = dict(zip(CITY_ORDER, ("Boston", "Phoenix", "Austin", "Houston")))
PERMS = tuple(itertools.permutations(range(4)))
DERANGEMENTS = tuple(p for p in PERMS if all(i != j for i, j in enumerate(p)))


def check_files():
    # Token IDs and the calibration dates come from the original study.
    check_original_files()
    files = {"tables.csv", "states.csv", "batches.csv"}
    for group, seeds in [("main", (*REFERENCES, *ORDERS)),
                         ("timing", (*REFERENCES, *TIMING)), ("copy", COPY)]:
        files.update(f"{group}/{s}.npz" for s in seeds)
    for line in (DATA / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        if name not in files:
            raise ValueError(f"Unexpected or duplicate input: {name}")
        files.remove(name)
        with (DATA / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Data changed: {name}")
    if files:
        raise ValueError(f"Missing hashes: {sorted(files)}")


def field_order(date, tag, choices):
    return choices[int(sha(f"{tag}|{date}"), 16) % len(choices)]


def copy_order(date, query):
    """Every entry occurs in every slot once over the four queries."""
    order = field_order(date, "wzh-copy-order", PERMS)
    start = field_order(date, "wzh-copy-query", PERMS)[query]
    return order[start:] + order[:start]


def load_panels():
    original = load_tables()
    seen = {r.date for tables in original.values() for r in tables}
    readings = {frozenset(r.highs) for tables in original.values() for r in tables}
    panels = {name: [] for name in ("main", "timing", "copy")}
    with (DATA / "tables.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            date = row["date"]
            cities = tuple(row[f"city{i}"] for i in range(4))
            high = tuple(row[f"high{i}"] for i in range(4))
            if date in seen or frozenset(high) in readings or date[:4] not in {"2018", "2019"}:
                raise ValueError(f"Repeated or invalid date or reading set: {date}")
            if sorted(cities) != CITY_ORDER or len(set(high)) != 4 or not set(high) <= NUMBERS.keys():
                raise ValueError(f"Invalid panel row: {date}")
            seen.add(date)
            readings.add(frozenset(high))
            panels[row["panel"]].append(Table(date, cities, high))
    if any(len(tables) != 128 for tables in panels.values()):
        raise ValueError("Expected 128 dates in each panel")
    panels["calibration"] = original["evaluation"]
    return panels


def assignments(tables, layout="common"):
    """Return all 512 tables in the exact order used by each score array."""
    if layout not in ("common", "reorder", "transfer"):
        raise ValueError(layout)
    for row in tables:
        for shift in range(4):
            cities = row.cities
            high = row.highs[shift:] + row.highs[:shift]
            if layout == "reorder":
                order = field_order(row.date, "wzh-reorder-v1", DERANGEMENTS)
                cities = tuple(cities[i] for i in order)
                high = tuple(high[i] for i in order)
            if layout == "transfer":
                cities = tuple(RENAMED[c] for c in cities)
            yield Table(row.date, cities, high)


def targets(tables):
    rows = list(assignments(tables))
    readings = np.array([[NUMBERS[v] for v in r.highs] for r in rows])
    cities = np.array([[CITIES[c] for c in r.cities] for r in rows])
    slots = np.array([[CITY_ORDER.index(c) for c in r.cities] for r in rows])
    values = np.array([[int(v) - 10 for v in r.highs] for r in rows])
    return readings, cities, slots, values


def load_block(group, seed):
    with np.load(DATA / group / f"{seed}.npz", allow_pickle=False) as data:
        return {name: data[name] for name in data.files}
