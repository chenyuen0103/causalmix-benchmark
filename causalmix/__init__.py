"""Offline access to CausalMix-v1. Only prompt() output belongs in model input."""
import hashlib
import json
from pathlib import Path
from statistics import mean

from . import budgets
from .encoding import ENCODINGS, encode, decode
from .worlds import anonymize
from .protocol import output_schema
from .scoring import score_graph as _diagnostics


def report(nodes, edges, rule):
    """Construct a complete response for a method returning a list of edges."""
    return dict(nodes=nodes, directed_edges=edges, point_selection_rule=rule,
                unresolved_pairs=[], evidence_notes=[], limitations=[])


def score(prediction, target):
    """Apply the paper's empty-graph penalty to all format violations."""
    result = _diagnostics(prediction, target, target['nodes'])
    valid = result['output_contract_valid']
    return dict(valid=valid, acyclic=result['dag_valid'] if valid else None,
                directed_f1=result['directed_f1'] if valid else 0.,
                skeleton_f1=result['skeleton_f1'] if valid else 0.,
                shd=result['shd'] if valid else len(target['directed_edges']))


def messages(system, user):
    return dict(messages=[dict(role='system', content=system),
                          dict(role='user', content=user)],
                schema=output_schema(json.loads(user)['nodes']))


class Suite:
    def __init__(self, root):
        self.root = Path(root)
        rows = (self.root/'data/graphs.jsonl').read_text().splitlines()
        self.graphs = {r['graph']:r for r in map(json.loads,rows)}

    def _path(self, graph, group, encoding, paper, labels, world):
        if labels not in ('original','anonymous') or world not in ('original','modified'):
            raise ValueError('Unknown label or graph condition')
        if paper and (labels!='original' or world!='original'):
            raise ValueError('Paper replay uses original graphs and labels')
        if graph not in self.graphs or group not in (
                'names', 'tables', 'metadata', 'targets', 'conditions'):
            raise ValueError('Unknown graph or group')
        if encoding not in ENCODINGS or (encoding!='raw' and (group!='tables' or paper)):
            raise ValueError('Compact encodings apply only to non-archived tables')
        folder = self.root
        if group!='conditions' and labels=='anonymous':
            folder = folder/'anonymous'
        if group in ('tables','targets') and world=='modified':
            folder = folder/'modified'
        folder = folder/group
        if paper and group in ('tables','metadata'):
            folder = self.root/'paper'/group
        elif group=='tables':
            folder = folder/('raw' if world=='modified' else encoding)
        return folder/f'{graph}.json'

    def _input(self, graph, group, encoding, paper, labels, world, budget):
        stored = 'raw' if budget else encoding
        path = self._path(graph,group,stored,paper,labels,world)
        if budget or (world=='modified' and encoding!='raw'):
            packet = json.loads(path.read_bytes())
            if budget:
                packet = budgets.select(packet,*budget)
            return encode(packet,encoding)
        return path

    def load(self, graph, group='tables', *, encoding='raw', paper=False,
             labels='original', world='original', N=None, M=None):
        """Load up to N observations and M samples per target. (0, 0) gives metadata."""
        group, encoding, budget = budgets.resolve(group,encoding,paper,N,M)
        value = self._input(graph,group,encoding,paper,labels,world,budget)
        return json.loads(value.read_bytes()) if isinstance(value,Path) else value

    def prompt(self, graph, arm='tables', *, encoding='raw', paper=False,
               labels='original', world='original', N=None, M=None):
        """Build a prompt using frozen prefixes and a matching evidence description."""
        if arm not in ('names','metadata','tables'):
            raise ValueError('Unknown prompt arm')
        arm, encoding, budget = budgets.resolve(arm,encoding,paper,N,M)
        value = self._input(graph,arm,encoding,paper,labels,world,budget)
        key = encoding if encoding!='raw' else arm
        setting = self.load(graph,'conditions')['prompts'][key]
        system = (self.root/'prompts'/(setting['template']+'.txt')).read_text().removesuffix('\n')
        if budget:
            system = budgets.instructions(system,*budget)
        if isinstance(value,Path):
            user = value.read_text().removesuffix('\n')
        else:
            user = json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)
        return messages(system, user)

    def cases(self, *, lite=False, graph=None, world=None, labels=None,
              encoding=None, arm=None, regime=None):
        """Iterate frozen evaluation cases in snapshot index order."""
        from .benchmark import cases
        if getattr(self, '_fresh', False):
            raise ValueError('Use a frozen suite for indexed benchmark cases')
        return cases(self, lite=lite, graph=graph, world=world, labels=labels,
                     encoding=encoding, arm=arm, regime=regime)

    def simulate(self, output, networks=None, replicates=3):
        from .simulate import prepare
        sources = json.loads((self.root/'simulation/sources.json').read_bytes())
        return prepare(output, networks if networks is not None else list(sources),
                       replicates, sources=sources)

    def paired_prompt(self, packet):
        system = (self.root/'simulation/system.txt').read_text().rstrip('\n')
        return messages(system, json.dumps(packet, sort_keys=True, separators=(',',':')))

    def verify(self):
        for line in (self.root/'SHA256SUMS').read_text().splitlines():
            expected, path = line.split('  ',1)
            if hashlib.sha256((self.root/path).read_bytes()).hexdigest()!=expected:
                raise ValueError(f'Checksum mismatch for {path}')
        from .validation import verify_indexes
        if verify_indexes(self):
            return dict(graphs=5, cases=90)
        full = []
        for name, row in self.graphs.items():
            if (row['N'],row['M']) != (500,32):
                raise ValueError(f'Unexpected benchmark budget for {name}')
            target = self.load(name,'targets')
            nodes = target['nodes']
            for arm in ('metadata','tables'):
                packet = self.load(name,arm)
                n,m = (row['N'],row['M']) if arm=='tables' else (0,0)
                blocks = packet['interventions']
                if (packet['nodes']!=nodes or len(packet['data'])!=n
                        or set(blocks)!=set(nodes) or any(len(b)!=m for b in blocks.values())
                        or any(len(r)!=len(nodes) for b in [packet['data'],*blocks.values()] for r in b)):
                    raise ValueError(f'Invalid dimensions for {name} {arm}')
            del packet, blocks
            reference = json.loads((self.root/f'paper/references/{name}.json').read_bytes())
            records = reference['astra_tables']
            archived = self.load(name, paper=True)
            if len(archived['data'])!=reference['N'] or any(
                    len(b)!=reference['M'] for b in archived['interventions'].values()):
                raise ValueError(f'Paper budget mismatch for {name}')
            values = []
            for r in records:
                pred = report(nodes,r['directed_edges'],'archived') if r['valid'] else None
                f1 = score(pred,target)['directed_f1']
                if abs(f1-r['f1'])>1e-9:
                    raise ValueError(f'Prediction mismatch for {name}')
                values.append(f1)
            if len(records)!=3 or abs(mean(values)-reference['scores']['astra_tables'])>1e-9:
                raise ValueError(f'Mean mismatch for {name}')
            if (reference['N'],reference['M'])==(500,32):
                full.append(reference['scores'])
        if len(self.graphs)!=31 or len(full)!=21:
            raise ValueError('Incomplete v1 inventory')
        return {key:round(mean(r[key] for r in full)*100,2)
                for key in ['astra_metadata','gies','astra_tables']}


from .suite import CausalMix
