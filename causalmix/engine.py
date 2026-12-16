"""Fresh, paired simulation from the CausalMix-v1 network parameters.

For a fixed graph and seed, each node has separate observation, intervention
and assignment streams. Within intervention noise, target j receives draws
j, j+d, j+2d, ... in the frozen column order. Budgets and graph edits never
change the stream keys or the indexing of existing samples.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .worlds import _order


def _stream(graph, seed, node, role):
    key = json.dumps(['causalmix-v1', graph, seed, node, role], separators=(',', ':'))
    digest = hashlib.sha256(key.encode()).digest()
    return np.random.Generator(np.random.Philox(key=int.from_bytes(digest[:16], 'big')))


def _prepare(models, cards):
    """Compile categorical CDFs and Gaussian parameters once for all batches."""
    for node, local in models.items():
        if node in cards:
            table = np.asarray(local.pop('cpt'), dtype=float)
            shape = tuple(cards[p] for p in local['parents']) + (cards[node],)
            total = table.sum(axis=-1, keepdims=True)
            if (table.shape != shape or (table < 0).any() or
                    not np.allclose(total, 1, rtol=0, atol=1e-6)):
                raise ValueError(f'Invalid probability table for {node}')
            cdf = np.cumsum(table / total, axis=-1)
            cdf[..., -1] = 1.
            local['cdf'] = cdf
        else:
            local['coefficients'] = np.asarray(local['coefficients'], dtype=float)
            local['sd'] = np.asarray(local['sd'], dtype=float)
            discrete, continuous = local['discrete_parents'], local['continuous_parents']
            configs = math.prod(cards[p] for p in discrete)
            coeff, sd = local['coefficients'], local['sd']
            if (sorted(discrete + continuous) != sorted(local['parents']) or
                    coeff.shape != (len(continuous) + 1, configs) or sd.shape != (configs,) or
                    not np.isfinite(coeff).all() or not np.isfinite(sd).all() or (sd < 0).any()):
                raise ValueError(f'Invalid conditional Gaussian parameters for {node}')


def _gaussian(local, parents, columns, cards, specs, rng, count):
    # In bnlearn's conditional Gaussian arrays the first discrete parent
    # changes fastest. Its state index selects a column of coefficients.
    config = np.zeros(count, dtype=np.intp)
    stride = 1
    for p in local['discrete_parents']:
        config += stride * columns[parents[p]]
        stride *= cards[p]
    coeff = local['coefficients']
    values = coeff[0, config]
    for j, p in enumerate(local['continuous_parents'], 1):
        x = columns[parents[p]]
        if p != parents[p]:
            # The original coefficient expects inputs in the old parent's units.
            old, new = specs[p], specs[parents[p]]
            if old['observation_sd'] <= 0 or new['observation_sd'] <= 0:
                raise ValueError('A continuous parent replacement needs positive source scales')
            x = old['observation_mean'] + (x - new['observation_mean']) * (
                old['observation_sd'] / new['observation_sd'])
        values += coeff[j, config] * x
    values += rng.standard_normal(count) * local['sd'][config]
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite sample from a Gaussian mechanism')
    return values


def sample(root, graph, *, N=500, M=32, seed=0, world='original'):
    """Draw N observations and M perfect interventions per target.

    Return a model-facing packet with original labels. Apply anonymization
    and compact encodings after sampling. The frozen metadata supplies
    assignment bounds, including when the observational budget is zero.
    """
    if not isinstance(graph, str) or not graph or Path(graph).name != graph:
        raise ValueError('Expected a graph identifier')
    if world not in ('original', 'modified'):
        raise ValueError('Unknown graph condition')
    for key, value in [('N', N), ('M', M), ('seed', seed)]:
        if type(value) is not int or value < 0:
            raise ValueError(f'{key} must be a nonnegative integer')
    if N == M == 0:
        raise ValueError('Use the metadata-only arm for a zero sample budget')

    def read(group):
        return json.loads((Path(root) / group / f'{graph}.json').read_bytes())

    packet = read('metadata')
    models = read('models')
    nodes = packet['nodes']
    cards = packet['cardinalities']
    specs = packet.get('intervention_specs', {})
    indices = {n: i for i, n in enumerate(nodes)}
    if set(nodes) != set(models):
        raise ValueError('Model nodes differ from the public schema')
    changes = {}
    if world == 'modified':
        for edit in read('edits')['changes']:
            old, child = edit['removed']
            new, dest = edit['added']
            if dest != child or cards.get(old) != cards.get(new):
                raise ValueError('Incompatible parent substitution')
            changes[old, child] = new
    parents = {n: {p: changes.get((p, n), p) for p in models[n]['parents']} for n in nodes}
    edges = [(p, n) for n in nodes for p in parents[n].values()]
    target = read('modified/targets' if world == 'modified' else 'targets')
    if target['nodes'] != nodes or sorted(edges) != sorted(map(tuple, target['directed_edges'])):
        raise ValueError('Mechanisms and scoring target disagree')
    order = _order(nodes, edges)
    _prepare(models, cards)

    packet['metadata'].pop('evidence_availability', None)
    packet['data'] = []
    packet['interventions'] = {n: [] for n in nodes}
    assignments = {n: _stream(graph, seed, n, 'assignment') for n in nodes} if M else {}
    for role, size, width in [('observations', N, 1), ('interventions', M, len(nodes))]:
        if not size:
            continue
        streams = {n: _stream(graph, seed, n, role) for n in nodes}
        # Bound temporary columns to roughly two million cells, even when
        # a large graph has thousands of requested samples per target.
        batch = max(1, min(8192 // width, 2_000_000 // (width * len(nodes))))
        for start in range(0, size, batch):
            length = min(size - start, batch)
            count = length * width
            columns = {}
            for node in order:
                local = models[node]
                rng = streams[node]
                if node in cards:
                    inputs = tuple(columns[p] for p in parents[node].values())
                    cdf = local['cdf'][inputs]
                    draw = rng.random(count)
                    values = (draw[:, None] >= cdf).sum(axis=1)
                else:
                    values = _gaussian(local, parents[node], columns, cards, specs, rng, count)
                if role == 'interventions':
                    # Consume all mechanism draws first, including the one
                    # bypassed by each intervention, to preserve stream offsets.
                    assignment = assignments[node]
                    if node in cards:
                        assigned = assignment.integers(cards[node], size=length)
                    else:
                        bounds = specs[node]
                        assigned = assignment.uniform(bounds['low'], bounds['high'], size=length)
                    values[indices[node]::width] = assigned
                columns[node] = values
            # Convert each column separately to retain integer category codes
            # in mixed systems, then deinterleave the target-specific rows.
            rows = list(map(list, zip(*(columns[n].tolist() for n in nodes))))
            if role == 'observations':
                packet['data'].extend(rows)
            else:
                for j, target_node in enumerate(nodes):
                    packet['interventions'][target_node].extend(rows[j::width])
    return packet
