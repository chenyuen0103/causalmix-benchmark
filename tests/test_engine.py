"""Small known mechanisms test the simulator without downloading the suite."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from causalmix.engine import sample


def gaussian(parents, coeff, sd, discrete=()):
    return dict(kind='gaussian', parents=list(discrete) + parents,
                discrete_parents=list(discrete), continuous_parents=parents,
                coefficients=coeff, sd=sd)


class Engine(unittest.TestCase):
    def write(self, group, obj):
        folder = self.root / group
        folder.mkdir(parents=True, exist_ok=True)
        (folder/'toy.json').write_text(json.dumps(obj))

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        # Deliberately use a display order different from the topological order.
        self.nodes = ['z', 'b', 'a', 'y', 'x', 'c']
        specs = {n:dict(low=-2., high=2., observation_mean=0., observation_sd=1.)
                 for n in ('x','y','z')}
        specs['y'].update(observation_mean=10., observation_sd=2.)
        self.packet = dict(nodes=self.nodes, metadata={'evidence_availability':'no rows'},
                           cardinalities={'a':2,'b':2,'c':2}, intervention_specs=specs)
        self.write('metadata', self.packet)
        self.models = {
            'a':dict(kind='categorical', parents=[], cpt=[0.5,0.5000001]),
            'b':dict(kind='categorical', parents=[], cpt=[0.5,0.5]),
            'c':dict(kind='categorical', parents=['a'], cpt=[[1.,0.],[0.,1.]]),
            'x':gaussian([], [[0.]], [1.]),
            'y':gaussian([], [[10.]], [2.]),
            'z':gaussian(['x'], [[0.,1.,2.,3.],[1.]*4], [0.]*4, ['a','b']),
        }
        self.write('models', self.models)
        common = [['a','z'],['b','z']]
        self.write('targets', dict(nodes=self.nodes, directed_edges=common+[['x','z'],['a','c']]))
        self.write('modified/targets',
                   dict(nodes=self.nodes, directed_edges=common+[['y','z'],['b','c']]))
        self.write('edits', dict(changes=[dict(removed=['x','z'], added=['y','z']),
                                         dict(removed=['a','c'], added=['b','c'])]))

    def draw(self, N=113, M=47, **kwargs):
        return sample(self.root, 'toy', N=N, M=M, **kwargs)

    def test_prefix_and_replay(self):
        # Cross the 8192-row batch boundary for observations and interventions.
        full = self.draw(8193,1367,seed=12)
        self.assertEqual(full,self.draw(8193,1367,seed=12))
        self.assertNotEqual(full['data'][0],self.draw(seed=13)['data'][0])
        for N,M in [(0,19),(11,0),(1,1366),(8192,3)]:
            short = self.draw(N,M,seed=12)
            self.assertEqual(short['data'],full['data'][:N])
            for node in self.nodes:
                self.assertEqual(short['interventions'][node],full['interventions'][node][:M])

    def test_pair_and_regimes(self):
        first = self.draw()
        second = self.draw(world='modified')
        self.assertNotIn('evidence_availability',first['metadata'])
        self.assertNotIn('changes',second)
        self.assertNotIn('mechanisms',second)
        self.assertNotEqual(first['data'],second['data'])
        for packet,modified in [(first,False),(second,True)]:
            for target,rows in [(None,packet['data']), *packet['interventions'].items()]:
                for z,b,a,y,x,c in rows:
                    if target!='z':
                        parent = (y-10.)/2. if modified else x
                        self.assertAlmostEqual(z,a+2*b+parent)
                    if target!='c':
                        self.assertEqual(c,b if modified else a)
                    self.assertIsInstance(a,int)
                    self.assertIsInstance(z,float)
                    if target in ('x','y','z'):
                        self.assertLessEqual(abs(dict(x=x,y=y,z=z)[target]),2.)
        for target in self.nodes:
            rows = first['interventions'][target]
            others = second['interventions'][target]
            for a,b in zip(rows,others):
                for n in {'x','y','a','b',target}:
                    j = self.nodes.index(n)
                    self.assertEqual(a[j],b[j])
        self.assertTrue(any(r[5]!=r[2] for r in first['interventions']['c']))

    def test_invalid_requests(self):
        for kw in [dict(seed=-1),dict(N=-1),dict(M=0.5),dict(N=True),dict(N=0,M=0),
                   dict(world='unknown')]:
            with self.assertRaises(ValueError):
                self.draw(**kw)
        self.models['z']['sd'] = [1.]
        self.write('models',self.models)
        with self.assertRaisesRegex(ValueError,'Gaussian'):
            self.draw()
        self.models['z']['sd'] = [0.]*4
        self.models['a']['cpt'] = [0.4,0.4]
        self.write('models',self.models)
        with self.assertRaisesRegex(ValueError,'probability'):
            self.draw()
