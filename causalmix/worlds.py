"""Generate paired graph edits and label controls for the full-budget suite."""
import hashlib
from graphlib import TopologicalSorter, CycleError
import math
import numpy as np


def anonymize(packet):
    """Rename every node-bearing field and mask state text without changing codes."""
    ids = {n:f'V{i:04d}' for i,n in enumerate(packet['nodes'],1)}
    result = dict(packet, nodes=list(ids.values()))
    if 'directed_edges' in packet:
        result['directed_edges'] = [[ids[a],ids[b]] for a,b in packet['directed_edges']]
    for field in ('cardinalities','variable_types','interventions'):
        if field in packet:
            result[field] = {ids[n]:v for n,v in packet[field].items()}
    if 'metadata' in packet:
        meta = packet['metadata']
        result['metadata'] = dict(meta,
            variable_types={ids[n]:v for n,v in meta['variable_types'].items()},
            states={ids[n]:[f'S{i:03d}' for i in range(1,len(levels)+1)]
                    for n,levels in meta['states'].items()})
    if 'intervention_specs' in packet:
        result['intervention_specs'] = {
            ids[n]:dict(spec,target=ids[n]) for n,spec in packet['intervention_specs'].items()}
    return result


def _order(nodes, edges):
    parents = {n:[] for n in nodes}
    for a,b in sorted(edges):
        parents[b].append(a)
    return tuple(TopologicalSorter(parents).static_order())


def edits(name, target, cards):
    """Substitute one parent at a time, retaining its type and categorical arity."""
    seed = int.from_bytes(hashlib.sha256(('causalmix-v1-edit-'+name).encode()).digest()[:8],'big')
    rng = np.random.default_rng(seed)
    nodes = target['nodes']
    old = set(map(tuple,target['directed_edges']))
    current = old.copy()
    candidates = sorted(old)
    rng.shuffle(candidates)
    goal = math.ceil(len(old)/10)
    changes = []
    for a,b in candidates:
        replacements = [n for n in nodes if cards.get(n)==cards.get(a) and n!=b
                        and (n,b) not in old and (n,b) not in current]
        rng.shuffle(replacements)
        for new in replacements:
            trial = (current-{(a,b)}) | {(new,b)}
            try:
                _order(nodes,trial)
            except CycleError:
                continue
            changes.append(dict(removed=[a,b],added=[new,b]))
            current = trial
            break
        if len(changes)==goal:
            break
    if len(changes)!=goal:
        raise ValueError(f'{name} has only {len(changes)} eligible edits for {goal} requested')
    return dict(seed=seed,changes=changes),dict(nodes=nodes,directed_edges=[list(e) for e in sorted(current)])


def resample(packet, target, plan, mechanisms):
    """Sample edited nodes and descendants using the original local distributions.

    Input mechanisms have parent-first categorical probability tensors or
    conditional Gaussian parameters. Preserve original target assignments.
    """
    nodes = packet['nodes']
    index = {n:i for i,n in enumerate(nodes)}
    changes = {(a,b):item['added'][0] for item in plan['changes'] for a,b in [item['removed']]}
    affected = {child for _,child in changes}
    edges = target['directed_edges']
    blocks = [packet['data'],*(packet['interventions'][n] for n in nodes)]
    values = np.asarray([row for block in blocks for row in block],dtype=float)
    regimes = np.repeat(np.arange(-1,len(nodes)),[len(block) for block in blocks])
    cards = packet['cardinalities']
    for child in _order(nodes,edges):
        spec = mechanisms[child]
        parents = {p:changes.get((p,child),p) for p in spec['parents']}
        if child not in affected and affected.isdisjoint(parents.values()):
            continue
        affected.add(child)
        i = index[child]
        rng = np.random.default_rng([plan['seed'],i])
        active = regimes!=i
        def column(p):
            return values[active,index[parents[p]]]
        if child in cards:
            table = np.asarray(spec['cpt'])
            probs = table[tuple(column(p).astype(int) for p in spec['parents'])]
            probs = probs/probs.sum(axis=-1,keepdims=True)
            draw = rng.random(active.sum())[:,None]
            sample = (draw>probs.cumsum(axis=-1)).sum(axis=-1).clip(max=cards[child]-1)
        else:
            config = np.zeros(active.sum(),dtype=int)
            stride = 1
            for p in spec['discrete_parents']:
                config += stride*column(p).astype(int)
                stride *= cards[p]
            coeff = np.asarray(spec['coefficients'])[:,config]
            sample = coeff[0].copy()
            for j,p in enumerate(spec['continuous_parents'],1):
                x = column(p)
                if p!=parents[p]:
                    stats = packet['intervention_specs']
                    old,new = stats[p],stats[parents[p]]
                    x = old['observation_mean'] + (x-new['observation_mean'])*(
                        old['observation_sd']/new['observation_sd'])
                sample += x*coeff[j]
            sample += rng.normal(size=len(sample))*np.asarray(spec['sd'])[config]
        values[active,i] = sample
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite modified data')
    if len(cards)==len(nodes):
        rows = values.astype(int).tolist()
    else:
        rows = [[int(x) if n in cards else x for n,x in zip(nodes,row)] for row in values.tolist()]
    offsets = np.cumsum([len(block) for block in blocks])
    return dict(packet,data=rows[:offsets[0]],interventions={
        n:rows[offsets[i]:offsets[i+1]] for i,n in enumerate(nodes)})
