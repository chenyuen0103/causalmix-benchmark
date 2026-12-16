"""Standalone v1 copy of evidence-reconciliation-v1 likelihood.py.

Standard greedy discrete interventional BIC comparator, without LLMs.

This is DAG-space hill climbing, not GIES or ENCO. Scores maximize the
truncated-factorization categorical MLE likelihood minus half the BIC penalty.
Only public nodes, data, interventions, and cardinalities are accessed.
"""
from __future__ import annotations

import itertools
import math
import time
from typing import Any

import numpy as np


ALGORITHM = 'greedy_interventional_bic'
SCORE_TOLERANCE = 1e-12


def _matrix(raw: Any, width: int, cardinalities: list[int]) -> np.ndarray:
    array = np.asarray(raw)
    if array.ndim == 1 and array.size == 0:
        return np.empty((0, width), dtype=np.int64)
    if array.ndim != 2 or array.shape[1] != width:
        raise ValueError('Every data matrix must have one column per public node')
    if array.dtype.kind not in 'iu':
        raise ValueError('Complete categorical data must use integer state codes')
    if any(np.any(array[:, i] < 0) or np.any(array[:, i] >= card)
           for i, card in enumerate(cardinalities)):
        raise ValueError('Categorical state code is outside its declared support')
    return array.astype(np.int64, copy=False)


def _local_score(data: np.ndarray, child: int, parents: tuple[int, ...],
                 cardinalities: list[int]) -> dict[str, Any]:
    """Compute a local score on already filtered/validated mechanism samples."""
    n = len(data)
    configurations = math.prod(cardinalities[p] for p in parents)
    parameters = configurations * (cardinalities[child] - 1)
    if n == 0:
        return dict(status='no_evidence', effective_n=0, log_likelihood=None,
                    penalty=None, score=None, parameters=parameters,
                    parent_configurations=configurations,
                    observed_parent_configurations=0)
    if parents:
        _, parent_ids, parent_counts = np.unique(
            data[:, parents], axis=0, return_inverse=True, return_counts=True)
    else:
        parent_ids = np.zeros(n, dtype=np.int64)
        parent_counts = np.asarray([n], dtype=np.int64)
    # Only occupied cells are materialized, but the BIC dimension uses the
    # full declared support, including unobserved parent configurations.
    cells, counts = np.unique(np.column_stack((parent_ids, data[:, child])),
                             axis=0, return_counts=True)
    likelihood = float(np.sum(counts * (np.log(counts) - np.log(parent_counts[cells[:, 0]]))))
    penalty = .5 * parameters * math.log(n)
    return dict(status='ok', effective_n=n, log_likelihood=likelihood,
                penalty=penalty, score=likelihood - penalty, parameters=parameters,
                parent_configurations=configurations,
                observed_parent_configurations=len(parent_counts))


def _has_path(children: dict[str, set[str]], start: str, goal: str,
              skip: tuple[str, str] | None = None) -> bool:
    todo, visited = [start], set()
    while todo:
        node = todo.pop()
        if node == goal:
            return True
        if node in visited:
            continue
        visited.add(node)
        todo.extend(v for v in children[node] if (node, v) != skip and v not in visited)
    return False


def run_likelihood_search(public: dict, max_parents: int = 3,
                          max_steps: int = 200) -> dict[str, Any]:
    """Fit a deterministic greedy DAG using public samples and known targets.

    Every node's local data pool excludes regimes targeting that node. Missing
    effective mechanism data makes the fit explicitly unavailable; no zero-data
    score, truth-based orientation, or silently completed graph is introduced.
    """
    wall_start, cpu_start = time.perf_counter(), time.process_time()
    for name, value in [('max_parents', max_parents), ('max_steps', max_steps)]:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(name + ' must be a nonnegative integer')
    raw_nodes = public['nodes']
    if (not isinstance(raw_nodes, (list, tuple)) or not raw_nodes
            or any(not isinstance(node, str) or not node for node in raw_nodes)
            or len(set(raw_nodes)) != len(raw_nodes)):
        raise ValueError('nodes must be distinct nonempty strings')
    columns, nodes = list(raw_nodes), sorted(raw_nodes)
    index = {node: i for i, node in enumerate(columns)}
    raw_cards = public.get('cardinalities')
    if isinstance(raw_cards, dict):
        if set(raw_cards) != set(columns):
            raise ValueError('Declare cardinalities for every public node exactly')
        raw_cards = [raw_cards[n] for n in columns]
    if (not isinstance(raw_cards, (list, tuple)) or len(raw_cards) != len(columns)
            or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in raw_cards)):
        raise ValueError('cardinalities must be declared positive integers')
    cards = list(raw_cards)
    obs = _matrix(public.get('data', []), len(nodes), cards)
    interventions = public.get('interventions', {})
    if not isinstance(interventions, dict) or set(interventions) - set(nodes):
        raise ValueError('interventions must map known target names to matrices')
    regimes = {node: _matrix(interventions.get(node, []), len(nodes), cards) for node in nodes}
    effective = {}
    sources = {}
    for node in nodes:
        blocks = [obs] + [regimes[target] for target in nodes if target != node]
        effective[node] = np.concatenate(blocks, axis=0)
        sources[node] = {'observational': len(obs), 'interventions': {
            target: len(regimes[target]) for target in nodes if target != node},
            'excluded_target_rows': len(regimes[node])}
    effective_n = {node: len(effective[node]) for node in nodes}
    settings = dict(max_parents=max_parents, max_steps=max_steps,
        initialization='empty_dag', score='categorical_MLE_loglik_minus_half_BIC',
        penalty='0.5 * product(parent_cardinalities) * (child_cardinality - 1) * log(effective_n_child)',
        score_tolerance=SCORE_TOLERANCE,
        tie_break='first canonical (operation add/delete/reverse, source ID, target ID) within 1e-12',
        known_single_targets=True, non_target_mechanisms_assumed_invariant=True,
        declared_cardinalities={n: cards[index[n]] for n in nodes})
    counts = dict(local_score_requests=0, local_score_computations=0, local_score_cache_hits=0,
                  local_rows_scored=0, candidate_moves_considered=0,
                  eligible_move_evaluations=0, cycle_checks=0, accepted_moves=0,
                  search_passes=0)
    result = dict(algorithm=ALGORITHM, nodes=nodes, effective_n=effective_n,
                  source_rows=sources, settings=settings, counts=counts, moves=[])

    def finish():
        result['cost'] = dict(wall_seconds=time.perf_counter() - wall_start,
                              cpu_seconds=time.process_time() - cpu_start, api_usd=0.,
                              operation_unit='local categorical likelihood score; not CI attempts')
        return result

    unavailable = [node for node in nodes if effective_n[node] == 0]
    if unavailable:
        # No fitted DAG is claimed. Retain all candidates if a consumer needs
        # a conservative skeleton diagnostic for this unavailable attempt.
        pairs = [list(p) for p in itertools.combinations(nodes, 2)]
        result.update(status='unavailable', stopped_reason='no_evidence_for_mechanism',
                      no_evidence_nodes=unavailable, dag=None, directed_edges=None,
                      skeleton=pairs, unresolved_pairs=pairs, search_complete=False,
                      score=None, initial_score=None, local_scores={})
        return finish()

    cache: dict[tuple[str, tuple[str, ...]], dict] = {}

    def score(node: str, parent_set: set[str]):
        counts['local_score_requests'] += 1
        key = node, tuple(sorted(parent_set))
        if key in cache:
            counts['local_score_cache_hits'] += 1
        else:
            counts['local_score_computations'] += 1
            counts['local_rows_scored'] += effective_n[node]
            cache[key] = _local_score(effective[node], index[node],
                                      tuple(index[p] for p in key[1]), cards)
        return cache[key]

    parents = {node: set() for node in nodes}
    children = {node: set() for node in nodes}
    local = {node: score(node, parents[node]) for node in nodes}
    initial = sum(s['score'] for s in local.values())
    total = initial
    stop_reason = 'max_steps'
    for step in range(max_steps):
        counts['search_passes'] += 1
        best = None
        best_delta = SCORE_TOLERANCE
        for operation in ('add', 'delete', 'reverse'):
            for source in nodes:
                for target in nodes:
                    if source == target:
                        continue
                    exists = source in parents[target]
                    if (operation == 'add' and (exists or target in parents[source])) or (operation != 'add' and not exists):
                        continue
                    counts['candidate_moves_considered'] += 1
                    replacements = {}
                    if operation == 'add':
                        if len(parents[target]) >= max_parents:
                            continue
                        counts['cycle_checks'] += 1
                        if _has_path(children, target, source):
                            continue
                        replacements[target] = score(target, parents[target] | {source})
                    elif operation == 'delete':
                        replacements[target] = score(target, parents[target] - {source})
                    else:
                        if len(parents[source]) >= max_parents:
                            continue
                        counts['cycle_checks'] += 1
                        if _has_path(children, source, target, skip=(source, target)):
                            continue
                        replacements[target] = score(target, parents[target] - {source})
                        replacements[source] = score(source, parents[source] | {target})
                    counts['eligible_move_evaluations'] += 1
                    change = sum(value['score'] - local[node]['score'] for node, value in replacements.items())
                    if change > best_delta + (SCORE_TOLERANCE if best is not None else 0.):
                        best_delta = change
                        best = operation, source, target, replacements
        if best is None:
            stop_reason = 'local_optimum'
            break
        operation, source, target, replacements = best
        if operation in ('delete', 'reverse'):
            parents[target].remove(source)
            children[source].remove(target)
        if operation == 'add':
            parents[target].add(source)
            children[source].add(target)
        elif operation == 'reverse':
            parents[source].add(target)
            children[target].add(source)
        previous = total
        local.update(replacements)
        total = sum(s['score'] for s in local.values())
        counts['accepted_moves'] += 1
        result['moves'].append(dict(step=step + 1, operation=operation, source=source,
                                    target=target, delta=total - previous, score=total))
    edges = [[source, target] for source in nodes for target in sorted(children[source])]
    pairs = sorted({tuple(sorted(edge)) for edge in edges})
    result.update(status='ok', stopped_reason=stop_reason, no_evidence_nodes=[],
                  dag=edges, directed_edges=edges, skeleton=[list(p) for p in pairs],
                  unresolved_pairs=[], search_complete=stop_reason == 'local_optimum',
                  score=total, initial_score=initial,
                  local_scores={node: dict(local[node], parents=sorted(parents[node])) for node in nodes})
    return finish()
