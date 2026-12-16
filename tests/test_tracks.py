import unittest
from types import SimpleNamespace
from causalmix.benchmark import LITE
from causalmix import tracks


class TrackTests(unittest.TestCase):
    def test_lite(self):
        rows = [SimpleNamespace(graph=g, world='original', N=500, M=32) for g in LITE]
        suite = SimpleNamespace(cases=lambda **kw: rows, graphs=LITE)
        self.assertEqual(len(tracks.select(suite, 'lite')), 5)
        with self.assertRaises(ValueError):
            tracks.select(suite, 'full')
        rows[0].N = 100
        with self.assertRaises(ValueError):
            tracks.select(suite, 'lite')

    def test_edited_score(self):
        cases = [SimpleNamespace(world=w,condition=w) for w in ('original','modified')]
        scores = {'conditions': {'original': {'introduced_recall':0.1},
                                 'modified': {'introduced_recall':0.7,'directed_f1':0.8}}}
        self.assertEqual(tracks.summarize('adaptation', cases, scores)['value'],70)
