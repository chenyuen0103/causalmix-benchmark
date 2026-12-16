"""Portable release checks using only a frozen snapshot and the installed package."""
import json
from .benchmark import LITE
from .evaluate import evaluate, read_jsonl
from .encoding import ENCODINGS, decode


def verify_indexes(suite):
    root = suite.root
    def read(name):
        return json.loads((root/name).read_bytes())
    def rows(name):
        with (root/name).open() as stream:
            return list(read_jsonl(stream))

    lite = set(suite.graphs) == LITE
    size = 5 if lite else 31
    if len(suite.graphs) != size or len(rows('data/graphs.jsonl')) != size:
        raise ValueError('Unexpected graph inventory')
    expected = set()
    for graph in suite.graphs:
        for labels in ('original','anonymous'):
            for world in ('original','modified'):
                for enc in ENCODINGS if world=='original' else ('raw',):
                    expected.add((graph,world,labels,'tables','combined',enc,500,32))
            for arm in ('metadata','names'):
                expected.add((graph,'original',labels,arm,'none','raw',0,0))
                control = suite.load(graph, arm, labels=labels)
                if control['nodes'] != suite.load(graph,'targets',labels=labels)['nodes']:
                    raise ValueError(f'Control node mismatch for {graph}')
                if (arm=='names' and set(control)!={'nodes'}) or (arm=='metadata' and
                        (control['data'] or any(control['interventions'].values()))):
                    raise ValueError(f'Unexpected data in {arm} for {graph}')
            for regime,n,m in [('observational-only',500,0),('interventional-only',0,32)]:
                expected.add((graph,'original',labels,'tables',regime,'raw',n,m))
    for index in ('instances','controls','single_regime'):
        for r in rows(f'data/{index}.jsonl'):
            g,w,l = r['graph'],r['world'],r['labels']
            arm = r['arm'] if index=='controls' else 'tables'
            enc = 'raw' if index=='controls' else r['encoding']
            single = index=='single_regime'
            regime = r['regime'] if single else ('none' if index=='controls' else 'combined')
            key = (g,w,l,arm,regime,enc,r['N'],r['M'])
            if key not in expected:
                raise ValueError(f'Unexpected or duplicate case {key}')
            expected.remove(key)
            prompts = suite.load(g, 'conditions')['prompts']
            template = prompts[arm if enc=='raw' else enc]['template']
            for field,path in [('base_template' if single else 'template',root/'prompts'/f'{template}.txt'),
                               ('source_packet' if single else 'packet',suite._path(g,arm,enc,False,l,w)),
                               ('target',suite._path(g,'targets','raw',False,l,w))]:
                if root/r[field]!=path or not path.is_file():
                    raise ValueError(f'{field} mismatch for {key}')
    if expected:
        raise ValueError(f'Missing {len(expected)} cases')
    cases = list(suite.cases())
    if len(cases)!=18*size:
        raise ValueError('Case count mismatch')
    catalog = [dict(case_id=c.id,graph=c.graph,world=c.world,labels=c.labels,arm=c.arm,
                    regime=c.regime,encoding=c.encoding,N=c.N,M=c.M) for c in cases if c.graph in LITE]
    if len(catalog)!=90 or catalog!=rows('data/lite.jsonl'):
        raise ValueError('Lite catalog mismatch')
    result = evaluate(suite.cases(lite=True,labels='original',encoding='raw',regime='combined'),
                      rows('references/hc_bic_lite.jsonl'))
    expected_scores = read('references/hc_bic_lite.json')
    # The original Lite reference predates context accounting. HC-BIC uses no LLM.
    expected_scores.setdefault('context_exceeded_cases', 0)
    if result != expected_scores:
        raise ValueError('HC-BIC reference scores differ')
    if lite:
        for c in cases:
            packet = json.loads(c.prompt()['messages'][1]['content'])
            if c.encoding!='raw':
                packet = decode(packet,c.encoding)
            if (packet['nodes']!=c.target()['nodes'] or len(packet.get('data',[]))!=c.N
                    or any(len(v)!=c.M for v in packet.get('interventions',{}).values())
                    or (c.M and set(packet['interventions'])!=set(packet['nodes']))):
                raise ValueError(f'Invalid Lite prompt {c.id}')
    return lite
