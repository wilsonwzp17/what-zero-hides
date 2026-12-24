"""The two lookup tasks. Everything here runs in the Python standard library."""

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SEEDS = range(101, 125)
STEPS = (8, 16, 32, 64, 96, 112, 128)
LABELS = json.loads((DATA / "token_ids.json").read_text())
NUMBERS = LABELS["numbers"]
CITIES = LABELS["cities"]
NUMBER_IDS = frozenset(NUMBERS.values())
CITY_IDS = frozenset(CITIES.values())


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_csv(name):
    with (DATA / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@dataclass(frozen=True)
class Table:
    date: str
    cities: tuple
    highs: tuple


@dataclass(frozen=True)
class Question:
    prompt: str
    target: int
    candidates: tuple
    key: str


def load_tables():
    """The selected dates, in their original order. Temperatures are strings."""
    splits = {"first": [], "second": [], "evaluation": []}
    dates, sets = set(), set()
    for row in read_csv("tables.csv"):
        cities = tuple(row[f"city{i}"] for i in range(4))
        highs = tuple(row[f"high{i}"] for i in range(4))
        date, split = row["date"], row["split"]
        if set(cities) != set(CITIES) or len(set(highs)) != 4 or not set(highs) <= NUMBERS.keys():
            raise ValueError(f"Invalid row for {date}")
        if date in dates or frozenset(highs) in sets:
            raise ValueError(f"Repeated date or temperature set at {date}")
        dates.add(date)
        sets.add(frozenset(highs))
        allowed = (2018, 2019) if split == "evaluation" else range(2000, 2018)
        if int(date[:4]) not in allowed:
            raise ValueError(f"{date} does not belong to {split}")
        splits[split].append(Table(date, cities, highs))
    if [len(v) for v in splits.values()] != [256, 512, 128]:
        raise ValueError("Unexpected number of tables")
    return splits


def questions(table, reverse=False, offset=0):
    """Each prompt gets exactly one single-token target with a leading space."""
    cities = table.cities
    readings = table.highs[offset:] + table.highs[:offset]
    if reverse:
        keys, values, labels = readings, cities, CITIES
        field, reply, task = "Value", "City", "new"
    else:
        keys, values, labels = cities, readings, NUMBERS
        field, reply, task = "City", "Value", "old"
    record = ", ".join(f"{k}= {v}" for k, v in zip(keys, values))
    ids = tuple(labels[v] for v in values)
    for key, gold in zip(keys, ids):
        prompt = f"Highs: {record}\n{field}: {key}\n{reply}:"
        yield Question(prompt, gold, ids, f"{table.date}|{task}|{key}")


def evaluation(tables):
    """Pairs of forward and reverse prompts for the same table entry."""
    return [
        pair
        for table in tables["evaluation"]
        for offset in range(4)
        for pair in zip(questions(table, False, offset), questions(table, True, offset))
    ]


def training(tables, stage):
    return {q.key: q for t in tables[stage] for q in questions(t, stage == "second")}


def batches(examples, stage, seed):
    # The literal strings below are part of the original shuffle, including the prefix.
    purpose = {"first": "parent-order", "second": "new-order"}[stage]
    prefix = f"qu-v1|2027|{seed}|{purpose}|"
    keys = sorted(examples, key=lambda key: sha(prefix + key))
    return [keys[i:i + 16] for i in range(0, len(keys), 16)]


def verify_orders(tables, encoded=None):
    """Compare schedules against hashes from the training logs of each arm."""
    logs = read_csv("batches.csv")
    records = {(r["run"], r["stage"]): r for r in logs}
    if len(records) != 72 or len(logs) != len(records):
        raise ValueError("Expected 72 distinct training stages")
    for stage, arms in (("first", "A"), ("second", "AB")):
        examples = training(tables, stage)
        for seed in SEEDS:
            plan = batches(examples, stage, seed)
            expected = sha(json.dumps(plan))
            if encoded is not None:
                signatures = [sha(str([(key, encoded[key], examples[key].target)
                                       for key in batch])) for batch in plan]
                tokens = sha("\n".join(signatures))
            for arm in arms:
                run = f"{seed}{arm}"
                row = records[run, stage]
                if row["order_sha256"] != expected:
                    raise ValueError(f"Wrong example order in {run} {stage}")
                if encoded is not None and row["tokens_sha256"] != tokens:
                    raise ValueError(f"Token IDs or labels changed in {run} {stage}")
                if stage == "second" and row["tokens_sha256"] != records[f"{seed}A", stage]["tokens_sha256"]:
                    raise ValueError(f"Different second-stage tokens in pair {seed}")
