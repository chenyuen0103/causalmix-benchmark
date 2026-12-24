import json
import runpy
import tempfile
import unittest
from pathlib import Path

from causalmix import Suite
from causalmix.paper import LABELS, read_archive, summarize


class PaperResultsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / 'data').mkdir()
        (root / 'paper').mkdir()
        self.path = root / 'paper/model_scores.jsonl'
        graphs = [dict(graph=str(i), label=str(i), variables=50) for i in range(31)]
        (root / 'data/graphs.jsonl').write_text(''.join(json.dumps(g)+'\n' for g in graphs))
        self.suite = Suite(root)
        self.rows = [dict(model=m, graph=g['graph'], status='complete', N=500, M=32,
                          directed_f1=.5, metadata_directed_f1=.25, shd=2,
                          valid=2, metadata_valid=3, responses=3, metadata_responses=3)
                     for m in LABELS for g in graphs]

    def read(self):
        self.path.write_text(''.join(json.dumps(r)+'\n' for r in self.rows))
        return read_archive(self.suite)

    def test_aggregate_unrounded_pairs(self):
        self.rows[0].update(N=600, M=8, directed_f1=0, valid=0)
        self.rows[1].update(N=0, M=2)
        self.rows[2].update(N=300, M=0)
        scores = summarize(self.read())
        self.assertEqual(len(scores), 7)
        self.assertEqual(scores['GPT-6-Astra'], dict(
            graphs=31, full_budget_graphs=28, metadata_f1_pct=25,
            tables_f1_pct=48.39, gain_pp=23.39, tables_shd=2,
            metadata_valid=93, tables_valid=60))

    def test_reduced_open_weight_scores_only_count_at_paper_budgets(self):
        self.rows[-1].update(N=43, M=2, directed_f1=1, valid=3)
        archive = self.read()
        figure = dict(graphs=[dict(name=str(i), group=i % 3) for i in range(31)],
                      rows=[dict(name=name, llm=True) for name in LABELS.values()])
        build = runpy.run_path(str(Path(__file__).resolve().parents[1]/'site/build.py'))
        build['fill_model_scores'](figure, self.suite, archive)
        self.assertEqual(figure['rows'][-1]['groups'][0], [6/11, 11, 5/11, 10])
        self.assertEqual(figure['rows'][0]['groups'][0], [.5, 11, .5, 11])

    def test_incomplete_or_duplicate(self):
        self.rows.pop(0)
        with self.assertRaises(ValueError):
            self.read()
        self.rows.append(self.rows[0])
        with self.assertRaises(ValueError):
            self.read()

    def test_invalid_archive(self):
        original = self.rows[0]
        for field, value in [('status', 'CTX'), ('N', 600), ('M', -1),
                             ('metadata_valid', 4), ('responses', 2),
                             ('directed_f1', 1.5), ('metadata_directed_f1', None),
                             ('shd', float('nan'))]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.rows[0] = {**original, field: value}
                self.read()
