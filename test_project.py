"""Run with python -m unittest -v test_project. No training or network required."""
import unittest
from collections import Counter
from itertools import combinations

from metrics import classification_metrics, threshold_predictions
from split_data import make_split


class ProjectTests(unittest.TestCase):
    def test_paired_counts(self):
        from compare import compare_rows
        self.assertEqual(compare_rows([0, 0, 1, 1], [0, 1, 1, 0], [0, 0, 0, 0]),
                         {"both_correct": 1, "rbt3_only": 1, "baseline_only": 1, "both_wrong": 1})
        with self.assertRaises(ValueError):
            compare_rows([1, 0], [1], [1, 0])

    def test_label_conflict_preserved(self):
        from compare import split_stats
        result = split_stats(["a", "a", "b"], [1, 0, 0])
        self.assertEqual((result["rows"], result["unique_texts"], result["conflicts"]), (3, 2, 1))

    def test_published_results(self):
        """Check the published numbers without downloading the dataset."""
        import json
        from pathlib import Path
        result = json.loads(Path(__file__).with_name('results.json').read_text('utf-8'))
        self.assertFalse(any(result['exact_text_intersections'].values()))
        winner = max(result['validation'], key=lambda row: row['eval_accuracy'])
        self.assertEqual(winner['step'], result['training']['best_step'])
        self.assertEqual(winner['correct'], result['validation_thresholds']['0.50']['correct'])
        for group, split in [('grouped_test', 'test'), ('validation_thresholds', 'validation')]:
            for stats in result[group].values():
                (a, b), (c, d) = stats['confusion_matrix']
                self.assertEqual(a + b, result['split_stats'][split]['negative'])
                self.assertEqual(c + d, result['split_stats'][split]['positive'])
                self.assertEqual(a + d, stats['correct'])
                self.assertAlmostEqual(stats['accuracy'], (a + d) / (a + b + c + d))
                self.assertAlmostEqual(stats['macro_f1'], a / (2*a+b+c) + d / (2*d+b+c))
        for model, counts in result['paired_test'].items():
            self.assertEqual(sum(counts.values()), result['split_stats']['test']['rows'])
            self.assertEqual(counts['both_correct'] + counts['baseline_only'],
                             result['grouped_test'][model]['correct'])
            self.assertEqual(counts['both_correct'] + counts['rbt3_only'],
                             result['grouped_test']['rbt3']['correct'])

    def test_historical_selection_metrics(self):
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
