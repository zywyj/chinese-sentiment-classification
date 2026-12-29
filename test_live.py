"""Unit checks for the local UI and the published exploratory results."""
import json
import unittest
from pathlib import Path
from server import parse_input, analyze
from study import ranked

ROOT = Path(__file__).resolve().parent


class LiveTests(unittest.TestCase):
    def test_csv(self):
        self.assertEqual(parse_input({'csv':'\ufefftext,tag\n"好,坏",a\n"甲\n乙",b'}),['好,坏','甲\n乙'])
        self.assertEqual(parse_input({'text':' 简单 '}),[' 简单 '])

    def test_invalid(self):
        for payload in ({'text':' '},{'csv':'text\n'},{'csv':'wrong\nhi'},
                        {'csv':'text\nhi,there'},{'text':'x'*4001},{'csv':'text\n'+'z\n'*501}):
            with self.assertRaises(ValueError):
                parse_input(payload)

    def test_preserve_input_order(self):
        class Mock:
            def lengths(self, texts): return [5, 202]
            def scores(self, texts): return [.5,.907]
        result = analyze(Mock(),['a','b'])
        self.assertEqual([x['index'] for x in result],[1,2])
        self.assertEqual(result[1]['tokens'],202)

    def test_ties(self):
        row=ranked([0,1,0],[.6,.6,.3],1)
        self.assertTrue(row['boundary_tied'])
        self.assertEqual(row['hits'],1)
        self.assertRaises(ValueError,ranked,[0],[.5],2)

    def test_study(self):
        d=json.loads((ROOT/'study.json').read_text('utf8'))
        primary=json.loads((ROOT/'results.json').read_text('utf8'))
        for key, values in d['lengths'].items():
            paired = values['vs_128']
            self.assertEqual(sum(paired.values()),d['test_size'])
            self.assertEqual(paired['rbt3_only']-paired['baseline_only'],
                             values['correct']-primary['grouped_test']['rbt3']['correct'])
            self.assertEqual(sum(g['correct'] for g in d['by_length'][key].values()),values['correct'])
        for budgets in d['top_k'].values():
            for k, v in budgets.items():
                self.assertAlmostEqual(v['hits']/int(k),v['precision'])
                self.assertAlmostEqual(v['hits']/980,v['recall'])
        self.assertEqual(d['lengths']['rbt128']['confusion_matrix'],
                         primary['grouped_test']['rbt3']['confusion_matrix'])
