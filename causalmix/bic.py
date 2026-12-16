"""Versioned, public-data-only BIC initializer for categorical/typed bnlearn data.

Standalone v1 extraction of bic-astra-bnlearn-v1/bic.py.
Categorical fits delegate to the local copy of evidence-reconciliation-v1 search.
They therefore retain its exact score, search order, and tie handling. This
adapter never reads an oracle, graph structure, evaluation score, or state
labels to select parents. Historical fit reuse belongs to the study runner.

The typed extension is a conditional linear Gaussian DAG-space hill climb,
NOT a reproduction of bnlearn's implementation or ENCO. Continuous -> categorical
arcs are forbidden. Categorical children use the historical multinomial score.
For a continuous child, each categorical-parent configuration has its own
intercept, continuous-parent coefficients, and residual variance. If q is the
FULL declared categorical-parent support and p is the continuous-parent count,
k = q*(p+2), and score = sum_strata(loglik_MLE) - 0.5*k*log(n_child).
Gaussian variances use RSS/n_stratum, not an unbiased variance estimate. Rows
targeting the child are excluded before ALL local scoring and preprocessing.

Unobserved configurations contribute zero likelihood but retain their full
parameter penalty, as in the categorical baseline. Each occupied Gaussian
stratum must have n_stratum > p+1, full design rank, and positive finite residual
variance. Otherwise that parent set is explicitly inadmissible; a bad empty
parent set makes the entire fit unavailable. No imputation, discretization,
variance flooring, silent rank reduction, or gold-based pruning occurs. These
checks restrict the searchable model class in sparse/degenerate samples and
are recorded in settings and diagnostics; BIC regularity is not guaranteed.

Search starts empty and considers all legal add/delete/reverse moves, with the
historical max-parent limit, maximum accepted steps, and deterministic ties.
Public protocol: nodes, data, interventions, cardinalities; optional explicit
variable_types/states either at top level or in metadata. Continuous nodes
have no categorical cardinality. Missing variable_types means all categorical.

Score-family reference: https://www.bnlearn.com/documentation/man/network.scores.html
"""
from __future__ import annotations

from collections import Counter
import itertools
import math
import time
from typing import Any

import numpy as np


VERSION = 'bic-bnlearn-typed-v1'
from . import likelihood as historical
from .data import validate_public

SCORE_TOLERANCE = historical.SCORE_TOLERANCE
# A normalized residual smaller than floating-point roundoff is numerically
# indistinguishable from a deterministic mechanism. This is NOT a variance floor.
RELATIVE_SSE_TOLERANCE = (64 * np.finfo(np.float64).eps) ** 2


def _schema(public: dict) -> tuple[list[str], dict[str, str], dict[str, int]]:
    raw_nodes = public['nodes']
    if (not isinstance(raw_nodes, (list, tuple)) or not raw_nodes
            or any(not isinstance(n, str) or not n for n in raw_nodes)
            or len(set(raw_nodes)) != len(raw_nodes)):
        raise ValueError('nodes must be distinct nonempty strings')
    nodes = list(raw_nodes)
    metadata = public.get('metadata', {})
    if not isinstance(metadata, dict):
        raise ValueError('metadata must be a mapping')
    types = public.get('variable_types', metadata.get('variable_types'))
    if types is None:
        types = {n: 'categorical' for n in nodes}
    if (not isinstance(types, dict) or set(types) != set(nodes)
            or set(types.values()) - {'categorical', 'continuous'}):
        raise ValueError('variable_types must declare categorical or continuous for every node')
    if ('variable_types' in public and 'variable_types' in metadata
            and public['variable_types'] != metadata['variable_types']):
        raise ValueError('Conflicting top-level and metadata variable_types')
    categorical = {n for n in nodes if types[n] == 'categorical'}
    cards = public.get('cardinalities')
    states = public.get('states', metadata.get('states'))
    if cards is None and isinstance(states, dict):
        cards = {n: len(v) for n, v in states.items()}
    if isinstance(cards, (list, tuple)) and len(cards) == len(nodes):
        cards = dict(zip(nodes, cards))
    if cards is None and not categorical:
        cards = {}
    if (not isinstance(cards, dict) or set(cards) != categorical
            or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in cards.values())):
        raise ValueError('Declare positive integer cardinalities for exactly the categorical nodes')
    if states is not None:
        if (not isinstance(states, dict) or set(states) != categorical
                or any(not isinstance(states[n], (list, tuple)) or len(states[n]) != cards[n]
                       for n in categorical)):
            raise ValueError('Declared states must match categorical cardinalities')
    return nodes, dict(types), dict(cards)


def _matrix(raw: Any, nodes: list[str], cards: dict[str, int]) -> np.ndarray:
    array = np.asarray(raw)
    if array.ndim == 1 and array.size == 0:
        return np.empty((0, len(nodes)), dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != len(nodes) or array.dtype.kind not in 'fiu':
        raise ValueError('Every data matrix must contain numeric rows in public node order')
    array = array.astype(np.float64, copy=False)
    if not np.isfinite(array).all():
        raise ValueError('All values must be finite; missing values are unsupported')
    for j, node in enumerate(nodes):
        if node in cards and (np.any(array[:, j] != np.floor(array[:, j]))
                or np.any(array[:, j] < 0) or np.any(array[:, j] >= cards[node])):
            raise ValueError('Categorical state code is noninteger or outside declared support')
    return array


def local_score(data: np.ndarray, child: int, parents: tuple[int, ...],
                types: list[str], cardinalities: list[int]) -> dict[str, Any]:
    """Score validated, already target-filtered rows; zero cards denote continuous.

    This function never pools or filters regimes. Use ``fit`` for public packets.
    Inadmissible local fits have score=None, never NaN/Infinity JSON values.
    """
    if types[child] == 'categorical':
        if any(types[p] == 'continuous' for p in parents):
            return dict(status='inadmissible', reason='continuous_parent_of_categorical',
                        score=None, effective_n=len(data))
        # The historical primitive only uses the selected categorical columns;
        # casting the entire mixed matrix would corrupt continuous observations.
        used = (*parents, child)
        categorical = data[:, used].astype(np.int64)
        return historical._local_score(categorical, len(parents), tuple(range(len(parents))),
                                       [cardinalities[p] for p in used])
    n = len(data)
    discrete = tuple(p for p in parents if types[p] == 'categorical')
    continuous = tuple(p for p in parents if types[p] == 'continuous')
    q = math.prod(cardinalities[p] for p in discrete)
    p = len(continuous)
    result = dict(status='ok', effective_n=n, parameters=q * (p + 2),
                  parent_configurations=q, continuous_parents=p,
                  log_likelihood=None, penalty=None, score=None,
                  observed_parent_configurations=0, strata=[])
    if not n:
        result.update(status='no_evidence', reason='no_evidence_for_mechanism')
        return result
    if discrete:
        configurations, group = np.unique(data[:, discrete], axis=0, return_inverse=True)
    else:
        configurations, group = np.empty((1, 0)), np.zeros(n, dtype=np.int64)
    result['observed_parent_configurations'] = len(configurations)
    result['unobserved_parent_configurations'] = q - len(configurations)
    loglik = 0.0
    for i, configuration in enumerate(configurations):
        rows = data[group == i]
        size = len(rows)
        stratum = dict(configuration=configuration.astype(int).tolist(), effective_n=size)
        result['strata'].append(stratum)
        reason = None
        if size <= p + 1:
            reason = 'insufficient_gaussian_stratum_rows'
        else:
            y = rows[:, child]
            centered_y = y - y.mean()
            y_scale = float(np.max(np.abs(centered_y)))
            if not math.isfinite(y_scale) or y_scale == 0.0:
                reason = 'nonpositive_gaussian_residual_variance'
            else:
                # Center/scale the regression for numerical conditioning only.
                # Recover RSS in original units; no score Jacobian is omitted.
                normalized_y = centered_y / y_scale
                design = np.ones((size, p + 1), dtype=np.float64)
                if continuous:
                    x = rows[:, continuous]
                    centered_x = x - x.mean(axis=0)
                    x_scale = np.max(np.abs(centered_x), axis=0)
                    if np.any(x_scale == 0) or not np.isfinite(x_scale).all():
                        reason = 'rank_deficient_gaussian_stratum'
                    else:
                        design[:, 1:] = centered_x / x_scale
                if reason is None:
                    coefficients, _, rank, _ = np.linalg.lstsq(design, normalized_y, rcond=None)
                    stratum['design_rank'] = int(rank)
                    if rank != p + 1:
                        reason = 'rank_deficient_gaussian_stratum'
                    else:
                        residual = normalized_y - design @ coefficients
                        normalized_rss = float(residual @ residual)
                        if normalized_rss <= RELATIVE_SSE_TOLERANCE * size:
                            reason = 'nonpositive_gaussian_residual_variance'
                        else:
                            # Log-domain evaluation avoids overflow/underflow of
                            # y_scale**2 for finite but very small/large units.
                            log_variance = math.log(normalized_rss / size) + 2 * math.log(y_scale)
                            value = -.5 * size * (math.log(2 * math.pi) + 1 + log_variance)
                            if not math.isfinite(value):
                                reason = 'nonfinite_gaussian_likelihood'
                            else:
                                stratum.update(log_residual_variance=log_variance, log_likelihood=value)
                                loglik += value
        if reason:
            stratum.update(status='inadmissible', reason=reason)
            result.update(status='inadmissible', reason=reason)
            return result
        stratum['status'] = 'ok'
    penalty = .5 * result['parameters'] * math.log(n)
    result.update(log_likelihood=loglik, penalty=penalty, score=loglik - penalty)
    return result


def fit(public: dict, max_parents: int = 3, max_steps: int = 200) -> dict[str, Any]:
    """Fit from public numerical samples and return a JSON-serializable record."""
    for name, value in [('max_parents', max_parents), ('max_steps', max_steps)]:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(name + ' must be a nonnegative integer')
    public = validate_public(public)
    columns, types, cards = _schema(public)
    if all(t == 'categorical' for t in types.values()):
        # Do not rewrite scores, counts, timings, settings, or accepted moves.
        numeric = dict(nodes=columns, cardinalities=cards, data=public.get('data', []),
                       interventions=public.get('interventions', {}))
        return historical.run_likelihood_search(numeric, max_parents=max_parents, max_steps=max_steps)
    wall_start, cpu_start = time.perf_counter(), time.process_time()
    nodes = sorted(columns)
    index = {n: i for i, n in enumerate(columns)}
    kind_list = [types[n] for n in columns]
    card_list = [cards.get(n, 0) for n in columns]
    obs = _matrix(public.get('data', []), columns, cards)
    interventions = public.get('interventions', {})
    if not isinstance(interventions, dict) or set(interventions) - set(nodes):
        raise ValueError('interventions must map known single-target node names to matrices')
    regimes = {n: _matrix(interventions.get(n, []), columns, cards) for n in nodes}
    effective, sources = {}, {}
    for node in nodes:
        effective[node] = np.concatenate([obs] + [regimes[t] for t in nodes if t != node])
        sources[node] = dict(observational=len(obs), interventions={t: len(regimes[t]) for t in nodes if t != node},
                             excluded_target_rows=len(regimes[node]))
    effective_n = {n: len(effective[n]) for n in nodes}
    counts = dict(local_score_requests=0, local_score_computations=0, local_score_cache_hits=0,
                  local_rows_scored=0, candidate_moves_considered=0, eligible_move_evaluations=0,
                  cycle_checks=0, accepted_moves=0, search_passes=0, type_forbidden_moves=0,
                  inadmissible_local_scores=0, inadmissible_move_evaluations=0)
    settings = dict(max_parents=max_parents, max_steps=max_steps, initialization='empty_dag',
        score='conditional_linear_Gaussian_MLE_loglik_minus_half_BIC',
        categorical_penalty='0.5 * full_parent_cardinality_product * (child_cardinality - 1) * log(effective_n_child)',
        continuous_penalty='0.5 * full_categorical_parent_cardinality_product * (continuous_parent_count + 2) * log(effective_n_child)',
        gaussian_variance_estimator='RSS / stratum_n', continuous_to_categorical='forbidden',
        empty_strata='zero likelihood contribution; full declared support parameter penalty',
        occupied_strata='require n > continuous_parent_count + 1, full design rank, positive finite residual variance',
        inadmissible_local_fits='reject affected candidate; unavailable if empty-parent mechanism invalid',
        relative_sse_tolerance=RELATIVE_SSE_TOLERANCE, variance_floor=None,
        score_tolerance=SCORE_TOLERANCE,
        tie_break='first canonical (operation add/delete/reverse, source ID, target ID) within 1e-12',
        known_single_targets=True, non_target_mechanisms_assumed_invariant=True,
        candidate_screening='none; all type-legal ordered pairs',
        declared_cardinalities=cards, variable_types=types)
    result = dict(algorithm='greedy_interventional_conditional_gaussian_bic', adapter_version=VERSION,
                  nodes=nodes, effective_n=effective_n, source_rows=sources,
                  settings=settings, counts=counts, moves=[])
    rejected = Counter()

    def finish():
        result['inadmissible_local_score_reasons'] = dict(sorted(rejected.items()))
        result['cost'] = dict(wall_seconds=time.perf_counter() - wall_start,
                             cpu_seconds=time.process_time() - cpu_start, api_usd=0.,
                             operation_unit='local categorical or conditional Gaussian likelihood score; not CI attempts')
        return result

    def unavailable(affected, reason, local):
        pairs = [list(pair) for pair in itertools.combinations(nodes, 2)]
        result.update(status='unavailable', stopped_reason=reason, no_evidence_nodes=affected,
                      dag=None, directed_edges=None, skeleton=pairs, unresolved_pairs=pairs,
                      search_complete=False, score=None, initial_score=None, local_scores=local)
        return finish()

    missing = [n for n in nodes if effective_n[n] == 0]
    if missing:
        return unavailable(missing, 'no_evidence_for_mechanism', {})
    cache = {}

    def score(node, parent_set):
        counts['local_score_requests'] += 1
        key = node, tuple(sorted(parent_set))
        if key in cache:
            counts['local_score_cache_hits'] += 1
        else:
            counts['local_score_computations'] += 1
            counts['local_rows_scored'] += effective_n[node]
            cached = local_score(effective[node], index[node], tuple(index[p] for p in key[1]), kind_list, card_list)
            if cached['status'] != 'ok':
                counts['inadmissible_local_scores'] += 1
                rejected[cached['reason']] += 1
            cache[key] = cached
        return cache[key]

    parents, children = ({n: set() for n in nodes} for _ in range(2))
    local = {n: score(n, set()) for n in nodes}
    failed = [n for n in nodes if local[n]['status'] != 'ok']
    if failed:
        result['inadmissible_root_nodes'] = failed
        return unavailable([], 'inadmissible_empty_parent_mechanism', local)
    initial = total = sum(s['score'] for s in local.values())
    stop_reason = 'max_steps'
    for step in range(max_steps):
        counts['search_passes'] += 1
        best, best_delta = None, SCORE_TOLERANCE
        for operation in ('add', 'delete', 'reverse'):
            for source in nodes:
                for target in nodes:
                    if source == target:
                        continue
                    exists = source in parents[target]
                    if ((operation == 'add' and (exists or target in parents[source]))
                            or (operation != 'add' and not exists)):
                        continue
                    counts['candidate_moves_considered'] += 1
                    if ((operation == 'add' and types[source] == 'continuous' and types[target] == 'categorical')
                            or (operation == 'reverse' and types[target] == 'continuous' and types[source] == 'categorical')):
                        counts['type_forbidden_moves'] += 1
                        continue
                    replacements = {}
                    if operation == 'add':
                        if len(parents[target]) >= max_parents:
                            continue
                        counts['cycle_checks'] += 1
                        if historical._has_path(children, target, source):
                            continue
                        replacements[target] = score(target, parents[target] | {source})
                    elif operation == 'delete':
                        replacements[target] = score(target, parents[target] - {source})
                    else:
                        if len(parents[source]) >= max_parents:
                            continue
                        counts['cycle_checks'] += 1
                        if historical._has_path(children, source, target, skip=(source, target)):
                            continue
                        replacements[target] = score(target, parents[target] - {source})
                        replacements[source] = score(source, parents[source] | {target})
                    if any(v['status'] != 'ok' for v in replacements.values()):
                        counts['inadmissible_move_evaluations'] += 1
                        continue
                    counts['eligible_move_evaluations'] += 1
                    change = sum(v['score'] - local[n]['score'] for n, v in replacements.items())
                    if change > best_delta + (SCORE_TOLERANCE if best is not None else 0.):
                        best_delta, best = change, (operation, source, target, replacements)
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
    edges = [[s, t] for s in nodes for t in sorted(children[s])]
    pairs = sorted({tuple(sorted(e)) for e in edges})
    result.update(status='ok', stopped_reason=stop_reason, no_evidence_nodes=[], dag=edges,
                  directed_edges=edges, skeleton=[list(p) for p in pairs], unresolved_pairs=[],
                  search_complete=stop_reason == 'local_optimum', score=total, initial_score=initial,
                  local_scores={n: dict(local[n], parents=sorted(parents[n])) for n in nodes})
    return finish()


run_likelihood_search = fit
