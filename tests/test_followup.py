"""Small cases that distinguish matching, accuracy, and calibration."""
import csv
import io
import unittest
from contextlib import redirect_stdout
from itertools import permutations

import numpy as np
from scipy.optimize import linear_sum_assignment

from followup.example import inspect
from followup.panels import (COPY, DATA, ORDERS, REFERENCES, RESULTS, SWAPS, TIMING, VISITS,
                             assignments, copy_order, load_block, load_panels, targets)
from followup.reproduce import paired, reproduce
from followup.scoring import (apply_offsets, choose, fit_offsets, loss_and_gradient,
                              margin, shuffled_wins, totals)


class Scoring(unittest.TestCase):
    def test_shared_preference(self):
        z = np.eye(4) + [6, 0, 0, 0]
        self.assertEqual(z.argmax(1).tolist(), [0, 0, 0, 0])
        self.assertEqual(margin(z), 2)
        self.assertEqual(margin(z + np.arange(4)[:, None]), 2)

    def test_strict_ties(self):
        z = np.zeros((1, 4, 4))
        self.assertEqual(margin(z)[0], 0)
        self.assertEqual(shuffled_wins(z), 0)
        np.testing.assert_array_equal(choose(z, np.array([[5, 9, 7, 3]])), [[3, 3, 3, 3]])

    def test_wrong_permutation(self):
        z = np.eye(4)[[1, 0, 2, 3]]
        self.assertEqual(len(set(z.argmax(1))), 4)
        self.assertLess(margin(z), 0)

    def test_independent_assignment_solver(self):
        rng = np.random.default_rng(8)
        for z in rng.normal(size=(100, 4, 4)):
            i, j = rng.permutation(4), rng.permutation(4)
            r, c = linear_sum_assignment(z[i][:, j], maximize=True)
            self.assertAlmostEqual(z[i[r], j[c]].sum(), totals(z).max())
            self.assertEqual(np.array_equal(i[r], j[c]), margin(z) > 0)

    def test_shuffle_against_brute_force(self):
        z = np.random.default_rng(11).normal(size=(4, 4))
        orders = np.array(list(permutations(range(3))))
        grid = np.indices((6, 6, 6, 6)).reshape(4, -1)
        all_scores = np.tile(z, (1296, 1, 1))
        for i in range(4):
            others = np.delete(np.arange(4), i)
            all_scores[:, i, others] = z[i, others[orders[grid[i]]]]
        self.assertEqual(shuffled_wins(z[None]), int((margin(all_scores) > 0).sum()))

    def test_gradient(self):
        rng = np.random.default_rng(12)
        x = rng.normal(size=94)
        z = rng.normal(size=(5, 4, 4))
        numbers = np.tile(np.arange(4), (5, 1))
        _, derivative = loss_and_gradient(x, z, numbers)
        for j in (0, 1, 2, 3, 12, 90, 91, 92, 93):
            h = np.zeros(94)
            h[j] = 1e-5
            a = loss_and_gradient(x+h, z, numbers)[0]
            b = loss_and_gradient(x-h, z, numbers)[0]
            self.assertAlmostEqual(derivative[j], (a-b)/2e-5, places=8)

    def test_offset_fit(self):
        z = np.random.default_rng(13).normal(size=(8, 4, 4))
        k = np.tile(np.arange(4), (8, 1))
        x = fit_offsets(z, k)
        self.assertTrue((x[4:90] == 0).all())
        np.testing.assert_allclose(margin(apply_offsets(z, k, x)), margin(z), atol=1e-12)
        with self.assertRaises(ValueError):
            fit_offsets(z, np.zeros_like(k))

    def test_missing_order(self):
        with self.assertRaises(ValueError):
            paired(np.ones(23), .975)


class FollowUp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = load_panels()

    def test_offline_recount(self):
        for name, text in reproduce(include_shuffle=True).items():
            with self.subTest(result=name):
                self.assertEqual(text, (RESULTS / name).read_text(encoding="utf-8"))

    def test_relabeling(self):
        for a, b in zip(assignments(self.tables["main"]),
                        assignments(self.tables["main"], "reorder"), strict=True):
            self.assertEqual(dict(zip(a.cities, a.highs)), dict(zip(b.cities, b.highs)))
            self.assertTrue(all(x != y for x, y in zip(a.cities, b.cities)))

    def test_copy_balance(self):
        for day in self.tables["copy"]:
            orders = [copy_order(day.date, i) for i in range(4)]
            for column in zip(*orders):
                self.assertEqual(sorted(column), list(range(4)))

    def test_matched_training(self):
        with (DATA / "batches.csv").open() as f:
            batches = {(r["run"], r["stage"]): (r["order_sha256"], r["tokens_sha256"])
                       for r in csv.DictReader(f)}
        with (DATA / "states.csv").open() as f:
            states = {(r["run"], int(r["update"])): r["weights_sha256"] for r in csv.DictReader(f)}
        for seeds, arms in [(ORDERS, "ABCD"), ((*REFERENCES, *TIMING), "TN"), (COPY, "LE")]:
            for s in seeds:
                self.assertEqual(len({batches[f"{s}{a}", "second"] for a in arms}), 1)
                self.assertEqual(len({batches[f"{s}{a}", "first"][0] for a in arms if a != "B"}), 1)
        for s in (*REFERENCES, *TIMING):
            self.assertEqual(states[f"{s}T", 0], states[f"{s}N", 0])
        for s in REFERENCES:
            for u in VISITS:
                self.assertEqual(states[f"{s}A", u], states[f"{s}T", u])

    def test_borderline_swaps(self):
        with (RESULTS / "near_ties.csv").open() as f:
            cases = {(r["run"], int(r["hidden"]), int(r["head"]), int(r["table"])): r
                     for r in csv.DictReader(f)}
        counts = np.zeros(3, dtype=int)
        observed = set()
        for s in ORDERS:
            data = load_block("main", s)
            for j, h in enumerate(SWAPS):
                base = margin(data["A_scores"][VISITS.index(h)])
                for k, w in enumerate(SWAPS):
                    swap = margin(data["swap_scores"][3*j+k])
                    for i in np.flatnonzero((base > 0) != (swap > 0)):
                        key = (f"{s}A", h, w, i)
                        self.assertEqual(base[i], float(cases[key]["native_gap32"]))
                        self.assertEqual(swap[i], float(cases[key]["swap_gap32"]))
                        observed.add(key)
        for key, row in cases.items():
            a = (float(row["native_gap32"]) > 0) != (float(row["swap_gap32"]) > 0)
            b = (float(row["native_gap64"]) > 0) != (float(row["swap_gap64"]) > 0)
            self.assertEqual(key in observed, a)
            self.assertTrue(a or b)
            counts += [a, b, a and b]
        self.assertEqual(counts.tolist(), [9, 4, 3])
        with (RESULTS / "precision.csv").open() as f:
            records = list(csv.DictReader(f))
        self.assertEqual(len(records), 26 * 9)
        for row in records:
            key = row["run"], int(row["hidden"]), int(row["head"])
            examples = [r for k, r in cases.items() if k[:3] == key]
            flips = [(float(r["native_gap32"]) > 0) != (float(r["swap_gap32"]) > 0)
                     for r in examples]
            precise = [(float(r["native_gap64"]) > 0) != (float(r["swap_gap64"]) > 0)
                       for r in examples]
            self.assertEqual(int(row["flips32"]), sum(flips))
            self.assertEqual(int(row["flips64"]), sum(precise))
            self.assertEqual(int(row["overlap"]), sum(a and b for a, b in zip(flips, precise)))

    def test_reference(self):
        x = load_block("main", 116)
        a = x["A_scores"]
        self.assertEqual((margin(a) > 0).sum(1).tolist(), [512, 512, 461, 494, 121, 53, 491, 500])
        for j, k in enumerate([3, 5, 7]):
            np.testing.assert_array_equal(a[k], x["swap_scores"][4*j])
        self.assertEqual(int((x["A_top"][-1] == targets(self.tables["main"])[0]).sum()), 0)

    def test_timing_baseline(self):
        x = load_block("timing", 116)
        for k in "PNQ":
            np.testing.assert_array_equal(x["T_scores"][0], x[k+"_scores"][0])
        for arm, count in zip("TPNQ", [51, 55, 495, 495]):
            self.assertEqual(int((margin(x[arm+"_scores"][5]) > 0).sum()), count)

    def test_worked_example(self):
        out = io.StringIO()
        with redirect_stdout(out):
            inspect()
        self.assertIn("-1.8982    84  29  47  22", out.getvalue())
        for run, index in [("110B", 0), ("", 0), ("0201A", 0), ("201A", 512), ("116A", -1)]:
            with self.subTest(run=run, table=index), self.assertRaises(ValueError):
                inspect(run, index)
