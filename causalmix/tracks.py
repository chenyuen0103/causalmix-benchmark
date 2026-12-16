"""Named frozen evaluation tracks for the CausalMix-v1 leaderboard."""
from .benchmark import LITE

TRACKS = ('lite', 'full', 'anonymous', 'adaptation', 'packed', 'histogram', 'dictionary')


def select(suite, track):
    if track not in TRACKS:
        raise ValueError('Unknown track')
    cases = list(suite.cases(lite=track=='lite', regime='combined', arm='tables',
                             world=None if track=='adaptation' else 'original',
                             labels='anonymous' if track=='anonymous' else 'original',
                             encoding=track if track in TRACKS[4:] else 'raw'))
    names = LITE if track=='lite' else set(suite.graphs)
    worlds = {'original', 'modified'} if track=='adaptation' else {'original'}
    if (len(names) != (5 if track=='lite' else 31) or
            {(c.graph,c.world) for c in cases} != {(g,w) for g in names for w in worlds} or
            any((c.N,c.M)!=(500,32) for c in cases)):
        raise ValueError('Track requires the complete frozen case set at (500,32)')
    return cases


def summarize(track, cases, result):
    world = 'modified' if track=='adaptation' else 'original'
    metric = 'introduced_recall' if track=='adaptation' else 'directed_f1'
    condition = next(c.condition for c in cases if c.world==world)
    coverage = {}
    if track=='full':
        coverage = dict(graphs_processed=len(cases)-result['context_exceeded_cases'],
                        graphs_total=len(cases))
    return dict(**coverage, task_id=track, metric=metric, value=100*result['conditions'][condition][metric],
                unit='percent', condition=condition)
