"""Render an offline benchmark page from aggregate results and an original toy system."""
from pathlib import Path
from statistics import mean
import json
import sys
from causalmix import Suite, report, score
from causalmix.paper import LABELS, full_budget, read_archive
from causalmix.evaluate import edit_metrics

HERE = Path(__file__).resolve().parent
NODES = ['Sun', 'Timer', 'Heat', 'Pump', 'Water', 'Growth']
EDGES = [(1, 3), (2, 3), (0, 2), (3, 4), (2, 5), (4, 5), (0, 5)]


def toy():
    def edges(mask):
        return [[NODES[a], NODES[b]] for i, (a, b) in enumerate(EDGES) if mask & (1 << i)]
    before = dict(nodes=NODES, directed_edges=edges(126))
    after = dict(nodes=NODES, directed_edges=edges(125))
    metrics = []
    for mask in range(128):
        pred = report(NODES, edges(mask), 'Demo')
        edit = edit_metrics(pred, before, after)
        metrics.append([round(score(pred, after)['directed_f1']*100, 1),
                        edit['introduced_recall'], edit['obsolete_retention']])
    return dict(names=NODES, edges=EDGES, metrics=metrics)


def figure2(root):
    """Verify the three excerpts against v1. Sample values are illustrative."""
    examples = [
        dict(graph='asia', title='Asia', nodes=['tub', 'bronc', 'dysp'],
             names=['Tuberculosis', 'Bronchitis', 'Dyspnea'], labels=['T', 'B', 'D'],
             types=['categorical'] * 3, meta='Binary variables · 0 = yes, 1 = no',
             rows=[[0, 1, 1], [1, 0, 1]]),
        dict(graph='healthcare', title='Healthcare', nodes=['C', 'H', 'D'],
             types=['categorical', 'categorical', 'continuous'],
             meta='C: 0 = none, 1 = mild, 2 = severe<br>H: 0 = none, 1 = any · D: continuous',
             rows=[[1, 0, 0.74], [2, 1, 2.36]]),
        dict(graph='magic-irri', title='MAGIC-IRRI', nodes=['AMY', 'FT', 'HT'],
             types=['continuous'] * 3, meta='All three variables take continuous values.',
             rows=[[21.52, 93.14, 98.07], [18.34, 91.78, 95.61]])
    ]
    # Full-graph mean directed F1 from the paper (metadata, metadata + tables).
    scores = {
        'asia': {'GPT-6-Astra': [1.0, 1.0], 'GPT-6-Luna': [1.0, 0.9803921568627451]},
        'healthcare': {'GPT-6-Astra': [0.35353535353535354, 0.9666666666666667], 'GPT-6-Luna': [0.1717171717171717, 0.563081798375916]},
        'magic-irri': {'GPT-6-Astra': [0.09842564276815041, 0.298476423586169], 'GPT-6-Luna': [0.04938695018434365, 0.10065873496000538]},
    }
    for example in examples:
        example['results'] = scores[example['graph']]
        nodes = example['nodes']
        graph = example['graph'] + '.json'
        target = json.loads((root/'targets'/graph).read_text())
        metadata = json.loads((root/'metadata'/graph).read_text())
        excerpt = [e for e in target['directed_edges'] if set(e) <= set(nodes)]
        if excerpt != [nodes[1:]] or [metadata['metadata']['variable_types'][v] for v in nodes] != example['types']:
            raise ValueError('Unexpected Figure 2 excerpt for ' + graph)
    # Table 3 study, original labels. Metadata, observations, interventions, both.
    sample_study = {
        'GPT-6-Astra': [0.2974756729838874, 0.6106965119185245, 0.732295513566412, 0.7064141566265705],
        'GPT-6-Luna': [0.44869894533931287, 0.4407526967515419, 0.46163079116379574, 0.47926025291849567],
    }
    # Equal-graph E1 means on the five study topologies, names then metadata.
    # The E4 warning changes the prompt, so keep its baseline separate.
    label_study = {
        'GPT-6-Astra': [0.594633578981405, 0.6648651737291289],
        'GPT-6-Luna': [0.5113315758935671, 0.5620620770989455],
    }
    return dict(examples=examples, labelStudy=label_study, sampleStudy=sample_study,
                scores=list(excerpt_scores()))


def excerpt_scores():
    """Each excerpt has the same topology, so the nine scores are shared."""
    nodes = ['left', 'right', 'child']
    target = dict(nodes=nodes, directed_edges=[nodes[1:]])
    for t in range(3):
        for b in range(3):
            edges = [[node, nodes[2]][::1 if state == 1 else -1]
                     for node, state in zip(nodes, (t, b)) if state]
            result = score(report(nodes, edges, 'Figure 2'), target)
            assert result['valid']
            yield result


def fill_model_scores(figure, suite, archive):
    """Paper means use all scores. Fixed means assign zero to budget reductions."""
    graph_ids = {g['label']: key for key, g in suite.graphs.items()}
    by_name = {r['name']: r for r in figure['rows'] if r['llm']}
    for model, records in archive.items():
        groups = []
        for group in range(3):
            rows = [records[graph_ids[g['name']]] for g in figure['graphs'] if g['group'] == group]
            full = [r for r in rows if full_budget(r)]
            groups.append([mean(r['directed_f1'] for r in rows), len(rows),
                           sum(r['directed_f1'] for r in full) / len(rows), len(full)])
        by_name[LABELS[model]]['groups'] = groups


def results(root, archive):
    methods = sorted(archive)
    full = {m: {g: r for g, r in archive[m].items() if full_budget(r)} for m in methods}
    gies = {r['graph']:r['gies'] for r in map(json.loads,(root/'paper/results.jsonl').read_text().splitlines())
            if r['gies'] is not None}
    summaries = json.loads((HERE/'baselines.json').read_text())
    refs = json.loads((root/'references/hc_bic_lite.json').read_text())['conditions']
    if set(summaries['overall']['graphs']) != set(archive['gpt-6-astra']):
        raise ValueError('Baseline graph set differs from the paper archive')
    boards = []
    for key, size in [('overall',31), ('lite',5), ('shared',8), ('full',21)]:
        cohort = ['gpt-6-astra','gpt-6-luna'] if key=='full' else methods
        shared = set.intersection(*(set(full[m]) for m in cohort))
        graphs = summaries[key]['graphs']
        if (len(methods)!=7 or len(set(graphs))!=size or len(graphs)!=size
                or (key!='overall' and not set(graphs)<=gies.keys())
                or (key=='lite' and not set(graphs)<=shared)
                or (key in ('shared','full') and set(graphs)!=shared)):
            raise ValueError('Unexpected graph set for '+key)
        board = []
        for m in cohort:
            cells = [full[m][g] for g in graphs if g in full[m]]
            if any(r['responses']!=3 for r in cells):
                raise ValueError('Incomplete graph')
            name = m.split('/')[-1].replace('gpt-6-astra','GPT-6-Astra').replace('gpt-6-luna','GPT-6-Luna')
            board.append([name,sum(r['directed_f1'] for r in cells)/size,
                          f"{sum(r['valid'] for r in cells)}/{len(cells)*3}",size,len(cells)])
        if key!='overall':
            board.append(['GIES',mean(gies[g] for g in graphs),None,size])
        for name, result in summaries[key]['methods'].items():
            if key=='lite' and name=='HC-BIC':
                if abs(result['directed_f1']-refs['original/original/tables/combined/raw']['directed_f1'])>1e-9:
                    raise ValueError('Lite reference mismatch')
            board.append([name,result['directed_f1'],None,result['graphs']])
        boards.append(dict(graphs=graphs, failed=summaries[key].get('failed',size-summaries[key]['methods']['ENCO']['graphs']), nonconverged=summaries[key]['nonconverged'],
                           rows=sorted(board,key=lambda row:(row[3]!=size,-row[1],row[0]))))
    edited = refs['modified/original/tables/combined/raw']
    if edited['graphs']!=5:
        raise ValueError('Incomplete adaptation reference')
    boards.append(dict(graphs=boards[1]['graphs'],rows=[['HC-BIC',edited['directed_f1'],
                       edited['introduced_recall'],edited['obsolete_retention'],edited['unchanged_recall']]]))
    return boards


if __name__=='__main__':
    suite = Suite(Path(sys.argv[1]))
    archive = read_archive(suite)
    boards = results(suite.root, archive)
    figure = json.loads((HERE/'figure1.json').read_text())
    fill_model_scores(figure, suite, archive)
    sizes = [sum(g['group']==i for g in figure['graphs']) for i in range(3)]
    if sizes != [7,13,11] or len(figure['rows']) != 11:
        raise ValueError('Unexpected Figure 1 inventory')
    overall = {r[0]:r for r in boards[0]['rows']}
    for row in figure['rows']:
        ref, = [r for name,r in overall.items() if name.startswith(row['name'])]
        groups = row['groups']
        weights = sizes if row['llm'] else [g[1] for g in groups]
        weighted = sum(g[-2]*n for g,n in zip(groups,weights))/sum(weights)
        if abs(ref[1]-weighted)>1e-9 or sum(g[-1] for g in groups)!=ref[-1]:
            raise ValueError('Figure 1 fixed-budget mismatch for '+row['name'])
    payload = json.dumps(dict(excerpts=figure2(Path(sys.argv[1])),toy=toy(),boards=boards,figure=figure),allow_nan=False).replace('<',r'\u003c')
    Path(sys.argv[2]).write_text((HERE/'page.template').read_text().replace('__PAYLOAD__',payload))
