"""Run with python -m unittest -v test_project. No training or network required."""
import unittest
from collections import Counter
from itertools import combinations

from metrics import classification_metrics, threshold_predictions
from split_data import make_split


class ProjectTests(unittest.TestCase):
    def test_report_counts(self):
        result = classification_metrics([0] * 607 + [1] * 593,
                                        [0] * 543 + [1] * 64 + [0] * 60 + [1] * 533)
        self.assertAlmostEqual(result["accuracy"], 1076 / 1200)
        self.assertAlmostEqual(result["negative_recall"], 543 / 607)
        self.assertAlmostEqual(result["macro_f1"], 0.89665949)

    def test_threshold(self):
        self.assertEqual(threshold_predictions([0.8, 0.2, 0.5], 0.5), [0, 1, 0])
        for threshold in (0, 1, -0.1, float("nan")):
            with self.assertRaises(ValueError):
                threshold_predictions([0.5], threshold)

    def test_grouping(self):
        rows = [{"text": str(i), "label": i % 2} for i in range(100)]
        rows += [{"text": "1", "label": 0}, {"text": "4", "label": 0}]
        split = make_split(rows, 42)
        self.assertEqual(split, make_split(rows, 42))
        groups = [{r["text"] for r in part} for part in split.values()]
        self.assertTrue(all(groups))
        for a, b in combinations(groups, 2):
            self.assertFalse(a & b)
        self.assertEqual(Counter((r["text"], r["label"]) for r in rows),
                         Counter((r["text"], r["label"]) for part in split.values() for r in part))
