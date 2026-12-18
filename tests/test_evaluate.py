from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from causalmix import CausalMix, Suite, report
from causalmix.evaluate import edit_metrics, evaluate, main, read_jsonl


NODES = ['x', 'y', 'z']
OLD = dict(nodes=NODES, directed_edges=[['x', 'y'], ['x', 'z']])
NEW = dict(nodes=NODES, directed_edges=[['x', 'y'], ['y', 'z']])


class Evaluation(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        data = root / 'data'
        data.mkdir()
        (data / 'graphs.jsonl').write_text('{"graph":"asia"}\n')
        for path, target in [('targets', OLD), ('modified/targets', NEW)]:
            (root / path).mkdir(parents=True)
            (root / path / 'asia.json').write_text(json.dumps(target))
        base = dict(graph='asia', labels='original', world='original', encoding='raw')
        table = dict(base, N=500, M=32)
        indexes = dict(instances=[table, dict(table, world='modified')],
                       controls=[dict(base, arm='names', N=0, M=0)],
                       single_regime=[dict(base, regime='observational-only', N=500, M=0)])
        for name, rows in indexes.items():
            (data / f'{name}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        self.suite = Suite(root)
        self.cases = list(self.suite.cases(lite=True, regime='combined'))
        self.rows = [dict(case_id=c.id, replicate=1,
                          prediction=report(NODES, c.target()['directed_edges'], 'test'))
                     for c in self.cases]

    def test_context_counts_as_zero(self):
        row = self.rows[0]
        ctx = dict(row, prediction=None, status='CTX')
        result = evaluate(self.cases, [ctx, self.rows[1]])
        self.assertEqual(result['conditions'][self.cases[0].condition]['directed_f1'], 0)
        self.assertEqual(result['context_exceeded_cases'], 1)
        self.assertEqual(result['invalid'], 0)
        for bad in [dict(row, status='CTX'), dict(ctx, status='skipped')]:
            with self.assertRaises(ValueError):
                evaluate(self.cases[:1], [bad])
        with self.assertRaisesRegex(ValueError, 'across replicates'):
            evaluate(self.cases[:1], [ctx, dict(row, replicate=2)], 2)

    def test_indexes(self):
        self.assertEqual(len(list(self.suite.cases())), 4)
        self.assertEqual(next(self.suite.cases(arm='names')).id, 'asia/original/original/names/none/raw')
        self.suite.prompt = lambda graph, arm, **kw: kw
        obs = next(self.suite.cases(regime='observational-only'))
        self.assertEqual(obs.prompt()['M'], 0)
        self.assertNotIn('M', next(self.suite.cases(arm='names')).prompt())
        with self.assertRaises(ValueError):
            CausalMix.from_simulator(self.suite.root).cases()
        with self.assertRaises(ValueError):
            list(self.suite.cases(graph='missing'))

    def test_pairs(self):
        result = evaluate(self.cases, reversed(self.rows))
        delta = result['modified_minus_original'][self.cases[1].condition]
        self.assertEqual(delta['introduced_recall'], 1)
        self.assertEqual(delta['obsolete_retention'], -1)
        self.assertEqual(delta['unchanged_recall'], 0)
        self.assertEqual(delta['directed_f1'], 0)
        pred = report(NODES, [['z','x']], 'test')
        self.assertEqual(edit_metrics(pred, OLD, NEW)['spurious_count'], 1)
        self.assertIsNone(edit_metrics(pred, OLD, OLD)['introduced_recall'])

    def test_invalid_attempt(self):
        rows = self.rows + [dict(r, replicate=2, prediction=None) for r in self.rows]
        result = evaluate(self.cases, rows, replicates=2)
        self.assertEqual(result['invalid'], 2)
        scores = result['conditions'][self.cases[1].condition]
        self.assertEqual(scores['directed_f1'], .5)
        self.assertEqual(scores['shd'], 1)
        self.assertEqual(scores['introduced_recall'], .5)
        self.assertEqual(scores['acyclic'], 1)

    def test_cli_options_before_prediction_file(self):
        predictions = self.suite.root / 'predictions.jsonl'
        predictions.write_text(''.join(json.dumps(row) + '\n' for row in self.rows))
        argv = ['evaluate', str(self.suite.root), '--regime', 'combined', str(predictions)]
        with patch('sys.argv', argv), redirect_stdout(StringIO()) as output:
            main()
        self.assertEqual(json.loads(output.getvalue()), evaluate(self.cases, self.rows))

    def test_validation(self):
        first, second = self.rows
        for rows in ([first], [first, first], [first, dict(second, case_id='unknown')],
                     [first, dict(second, replicate=True)], [first, dict(second, replicate=2)],
                     [first, dict(second, prediction='invalid')], [first, {}]):
            with self.assertRaises(ValueError):
                evaluate(self.cases, rows)
        for line in ['{"case_id":"x","case_id":"x"}', 'NaN', '']:
            with self.assertRaises(ValueError):
                list(read_jsonl([line]))
