"""Small failure cases for the public recount. Run with python3 -m unittest discover -s tests."""

import csv
import gzip
import unittest
from unittest.mock import patch

import lookup
import reproduce as study
from example import example


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = lookup.load_tables()
        cls.cases = lookup.evaluation(cls.tables)
        cls.old, cls.new = cls.cases[0]
        # Case 0 of 104A at update 128, a deliberately difficult unrestricted answer.
        cls.row = ["0", "0", "16335", "1283", "1389.60266", "1349.59131", "1346.96338",
                   "1335.12378", "1336.59741", "1326.81738", "16335"]

    def test_score_restrictions(self):
        self.assertEqual(self.old.target, 6705)
        self.assertEqual(self.new.target, 16335)
        self.assertEqual(study.score_row(self.row, self.old, self.new),
                         (False, False, True, True, True, True, True))

    def test_lower_id_wins_exact_tie(self):
        self.assertEqual(study.winner((30, 20, 10, 40), (5., 5., 3., 0.)), 20)

    def test_readme_example(self):
        q, outcomes = example("104A")
        self.assertEqual(q.target, lookup.NUMBERS["64"])
        self.assertEqual([t for _, t, _ in outcomes],
                         [lookup.CITIES["Seattle"], lookup.NUMBERS["18"], q.target])
        self.assertEqual([round(score, 2) for _, _, score in outcomes], [1389.60, 1349.59, 1346.96])

    def test_corrupt_row(self):
        for index, value in ((2, "-1"), (3, "16335"), (5, "1400"), (6, "nan"),
                             (7, "inf"), (10, "50304"), (3, "7543")):
            with self.subTest(index=index, value=value), self.assertRaises(ValueError):
                bad = self.row.copy()
                bad[index] = value
                study.score_row(bad, self.old, self.new)

    def test_missing_duplicate_or_unplanned_row(self):
        changed = self.row.copy()
        changed[1] = "9"
        for body in ([], [self.row, self.row], [changed]):
            with self.subTest(body=body), patch.object(study, "N", 1), self.assertRaises(ValueError):
                study.count_states(iter([study.HEADER, *body]), [("demo", 0)], self.cases[:1])

    def test_boundaries(self):
        self.assertFalse(study.pattern(85., 100.))
        self.assertTrue(study.pattern(85.001, 90.))
        self.assertFalse(study.pattern(99., 89.99))
        self.assertEqual(study.interval(0), [0., 14.25])
        self.assertEqual(study.interval(13), [32.82, 74.45])

    def test_every_order(self):
        lookup.verify_orders(self.tables)
        rows = lookup.read_csv("batches.csv")
        rows[2]["tokens_sha256"] = "different"
        with patch.object(lookup, "read_csv", return_value=rows), self.assertRaises(ValueError):
            lookup.verify_orders(self.tables)

    def test_disjoint_dates_and_reading_sets(self):
        rows = lookup.read_csv("tables.csv")
        rows[-1].update({f"high{i}": rows[0][f"high{i}"] for i in range(4)})
        with patch.object(lookup, "read_csv", return_value=rows), self.assertRaises(ValueError):
            lookup.load_tables()

    def test_full_recount(self):
        study.check_files()
        with gzip.open(lookup.DATA / "answers.csv.gz", "rt", newline="") as f:
            scores = study.count_states(csv.reader(f), study.state_order(), self.cases)
        self.assertEqual(scores["104A", 128][:3], (0, 224, 1911))
        self.assertEqual(scores["113A", 128][:3], (0, 1782, 2026))
        self.assertFalse(any("18" in t.highs for t in self.tables["evaluation"]))
        self.assertEqual(scores["104A", 128][-1], 1798)
        for filename, text in study.summarize(scores).items():
            self.assertEqual(text, (lookup.ROOT / "results" / filename).read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
