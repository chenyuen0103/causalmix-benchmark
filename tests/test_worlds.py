import unittest
from causalmix.worlds import anonymize, edits, resample


class Worlds(unittest.TestCase):
    def test_label_replacements(self):
        packet = dict(nodes=['smoking','age'],cardinalities={'smoking':2},
                      metadata=dict(states={'smoking':['yes','no']},
                                    variable_types={'age':'continuous','smoking':'categorical'}),
                      interventions={'age':[[1,9.5]]},intervention_specs={'age':dict(target='age')})
        masked = anonymize(packet)
        self.assertEqual(masked['nodes'],['V0001','V0002'])
        self.assertEqual(masked['metadata']['states'],{'V0001':['S001','S002']})
        self.assertEqual(masked['intervention_specs']['V0002']['target'],'V0002')
        self.assertEqual(masked['interventions']['V0002'],[[1,9.5]])
        self.assertEqual(packet['nodes'],['smoking','age'])

    def test_intervention_preserved(self):
        nodes = ['a','b','c']
        original = dict(nodes=nodes,directed_edges=[['a','c']])
        cards = dict.fromkeys(nodes,2)
        plan, target = edits('test', original, cards)
        self.assertEqual(target['directed_edges'],[['b','c']])
        raw = dict(nodes=nodes,cardinalities=cards,data=[[0,1,0]],
                   interventions={n:[[0,1,0]] for n in nodes})
        params = {'a':dict(parents=[]),'b':dict(parents=[]),
                  'c':dict(parents=['a'],cpt=[[1,0],[0,1]])}
        changed = resample(raw,target,plan,params)
        self.assertEqual(changed['data'],[[0,1,1]])
        self.assertEqual(changed['interventions']['c'],[[0,1,0]])
