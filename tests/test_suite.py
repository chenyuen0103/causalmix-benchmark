import unittest
from causalmix import report, score

NODES = ['x','y','z']
TARGET = dict(nodes=NODES,directed_edges=[['x','y'],['y','z']])


class Scoring(unittest.TestCase):
    def test_exact(self):
        self.assertEqual(score(report(NODES,TARGET['directed_edges'],'test'),TARGET)['directed_f1'],1)

    def test_reversal(self):
        result = score(report(NODES,[['y','x'],['y','z']],'test'),TARGET)
        self.assertEqual((result['shd'],result['skeleton_f1'],result['directed_f1']),(1,1,.5))

    def test_invalid(self):
        partial = report(NODES,[['x','y']],'test')
        partial['unresolved_pairs'] = [['x','z']]
        for pred in [None,{},partial,report(NODES,[['x','y']]*2,'test'),
                     report(NODES,[['x','other']],'test')]:
            result = score(pred,TARGET)
            self.assertEqual((result['valid'],result['directed_f1'],result['shd']),(False,0,2))

    def test_cycle(self):
        result = score(report(NODES,[['x','y'],['y','z'],['z','x']],'test'),TARGET)
        self.assertTrue(result['valid'])
        self.assertFalse(result['acyclic'])
        self.assertEqual(result['directed_f1'],.8)
