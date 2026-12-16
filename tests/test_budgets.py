import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from causalmix import Suite, encode
from causalmix.budgets import resolve


class Budgets(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        def save(path, obj):
            file = root/path
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(json.dumps(obj))
        save('data/graphs.jsonl', {'graph':'demo'})
        self.source = dict(nodes=['x'],metadata={'states':{}},cardinalities={},
                           data=[[1.2],[-1234.56]],interventions={'x':[[2.5],[77.0]]})
        save('tables/raw/demo.json',self.source)
        save('metadata/demo.json',dict(self.source,data=[],interventions={'x':[]}))
        save('conditions/demo.json',{'prompts':{arm:{'template':'demo'}
             for arm in ['tables','metadata','packed','histogram','dictionary']}})
        (root/'prompts').mkdir()
        (root/'prompts/demo.txt').write_text('System\n\nRead fields.\n\nReturn JSON.')
        self.suite = Suite(root)

    def test_prefix_before_encoding(self):
        for n,m in [(0,1),(1,0),(1,1)]:
            expected = dict(self.source,data=self.source['data'][:n],
                            interventions={'x':self.source['interventions']['x'][:m]})
            for encoding in ('raw','packed','histogram','dictionary'):
                result = self.suite.prompt('demo',N=n,M=m,encoding=encoding)['messages']
                self.assertEqual(json.loads(result[1]['content']),encode(expected,encoding))
                if n==0:
                    self.assertIn('Only interventional samples',result[0]['content'])
                if m==0:
                    self.assertIn('Only observational samples',result[0]['content'])

    def test_zero_and_defaults(self):
        self.assertEqual(self.suite.prompt('demo',N=0,M=0,encoding='packed'),
                         self.suite.prompt('demo',arm='metadata'))
        self.assertEqual(resolve('tables','raw',False,None,0)[2],(500,0))
        self.assertEqual(resolve('tables','raw',False,0,None)[2],(0,32))
        self.assertEqual(self.suite.prompt('demo',N=500,M=32),self.suite.prompt('demo'))

    def test_reject_invalid_requests(self):
        for kwargs in [dict(N=-1),dict(M=33),dict(N=501),dict(M=-1),
                       dict(N=True),dict(M=1.5),dict(N=1,paper=True),
                       dict(M=1,arm='names'),dict(M=1,arm='metadata')]:
            with self.assertRaises(ValueError):
                self.suite.prompt('demo',**kwargs)
