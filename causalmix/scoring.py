"""Common native-graph scores for every method in regime-study-v1.

Cycles and exact duplicate records never cause graph projection. Duplicates are
set-deduplicated and diagnosed. A retained unresolved pair without a provisional
edge contributes one prediction but zero directed true-positive credit. Dropping
an orientation therefore cannot improve directed F1. Point-edge scores are only
a diagnostic. Malformed graphs and failed attempts receive zero F1 and p*(p-1) SHD.
This module deliberately does not import or change the frozen v3 scorer.
"""
from __future__ import annotations

from itertools import combinations


CONTRACT = "directed-graph-scores-with-separate-acyclicity-v1"
AMBIGUOUS_PAIR_POLICY = "missing_provisional_orientation_counts_one_prediction_with_zero_direction_credit"
_FIELDS = {"nodes", "directed_edges", "unresolved_pairs", "point_selection_rule",
           "evidence_notes", "limitations"}


def _pairs(values, nodes, field, undirected=False):
    if not isinstance(values, list):
        raise ValueError(f"{field} must be a list")
    unique, duplicates = set(), 0
    for pair in values:
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                or any(not isinstance(n, str) or n not in nodes for n in pair)
                or pair[0] == pair[1]):
            raise ValueError(f"Malformed, unknown-node, or self-loop pair in {field}")
        key = tuple(sorted(pair)) if undirected else tuple(pair)
        duplicates += int(key in unique)
        unique.add(key)
    return unique, duplicates


def _dag(edges, nodes):
    children = {n: [] for n in nodes}
    indegree = dict.fromkeys(nodes, 0)
    for source, target in edges:
        children[source].append(target)
        indegree[target] += 1
    ready = [n for n in nodes if indegree[n] == 0]
    visited = 0
    while ready:
        node = ready.pop()
        visited += 1
        for child in children[node]:
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
    return visited == len(nodes)


def _truth(oracle, nodes):
    if (not isinstance(nodes, list) or not nodes
            or any(not isinstance(n, str) or not n for n in nodes)
            or len(set(nodes)) != len(nodes)):
        raise ValueError("Public nodes must be unique nonempty strings")
    if (not isinstance(oracle, dict) or not isinstance(oracle.get("nodes"), list)
            or len(oracle["nodes"]) != len(nodes)
            or any(not isinstance(n, str) for n in oracle["nodes"])
            or set(oracle["nodes"]) != set(nodes)):
        raise ValueError("Oracle nodes must match public nodes")
    truth, duplicates = _pairs(oracle.get("directed_edges", oracle.get("edges")), nodes,
                               "oracle.directed_edges")
    if duplicates or not _dag(truth, nodes):
        raise ValueError("Oracle must be a duplicate-free DAG")
    if "edges" in oracle and "directed_edges" in oracle:
        other, count = _pairs(oracle["edges"], nodes, "oracle.edges")
        if other != truth or count:
            raise ValueError("Oracle edge fields disagree or contain duplicates")
    return truth


def _prf(predicted, truth):
    tp = len(predicted & truth)
    return {
        "precision": tp / len(predicted) if predicted else float(not truth),
        "recall": tp / len(truth) if truth else 1.0,
        "f1": 2 * tp / (len(predicted) + len(truth)) if predicted or truth else 1.0,
        "true_positives": tp, "false_positives": len(predicted - truth),
        "false_negatives": len(truth - predicted),
    }


def _directed_with_unoriented(predicted, truth, unoriented):
    """Charge one prediction per unoriented candidate without inventing an arc."""
    tp = len(predicted & truth)
    prediction_count = len(predicted) + len(unoriented)
    return {
        "precision": tp / prediction_count if prediction_count else float(not truth),
        "recall": tp / len(truth) if truth else 1.0,
        "f1": 2 * tp / (prediction_count + len(truth)) if prediction_count or truth else 1.0,
        "true_positives": tp,
        "false_positives": len(predicted - truth) + len(unoriented),
        "false_negatives": len(truth - predicted),
    }


def _shd(predicted, truth, nodes):
    distance = 0
    for x, y in combinations(nodes, 2):
        pair = {(x, y), (y, x)}
        got, wanted = predicted & pair, truth & pair
        distance += (1 if len(got) == len(wanted) == 1 and got != wanted
                     else len(got ^ wanted))
    return distance


def _schema_errors(report, nodes):
    if not isinstance(report, dict):
        return ["Output must be an object"]
    errors = []
    if set(report) != _FIELDS:
        errors.append("Fields do not match the shared output schema")
    declared = report.get("nodes")
    if (not isinstance(declared, list) or len(declared) != len(nodes)
            or any(not isinstance(n, str) for n in declared)
            or set(declared) != set(nodes)):
        errors.append("Output nodes must preserve public nodes exactly once")
    for field in ("directed_edges", "unresolved_pairs"):
        value = report.get(field)
        if (not isinstance(value, list) or any(
                not isinstance(pair, list) or len(pair) != 2
                or any(not isinstance(n, str) or n not in nodes for n in pair)
                for pair in value)):
            errors.append(f"Invalid schema for {field}")
    if not isinstance(report.get("point_selection_rule"), str) or not report["point_selection_rule"].strip():
        errors.append("Missing point selection rule")
    for field in ("evidence_notes", "limitations"):
        if not isinstance(report.get(field), list) or any(not isinstance(v, str) for v in report[field]):
            errors.append(f"{field} must be a list of strings")
    return errors


def score_graph(report, oracle, nodes, failure=None):
    """Score one attempt; schema and DAG validity never filter graph accuracy.

    Public ``nodes`` and the oracle are trusted evaluation inputs. Invalid oracle
    data raises rather than being mislabeled as a model failure. A report's node
    declaration is a schema diagnostic: parseable edges in public node labels are
    scored even if prose/schema fields are missing. Missing unresolved_pairs is
    a schema error and interpreted as no declared unresolved pairs. Explicitly
    malformed unresolved_pairs, unknown edge endpoints and self-loops invalidate
    the whole graph. ``failure`` records an external execution failure.
    """
    truth = _truth(oracle, nodes)
    schema_errors = _schema_errors(report, nodes)
    predicted, unresolved = set(), set()
    duplicate_edges = duplicate_pairs = 0
    parse_error = None
    try:
        if not isinstance(report, dict):
            raise ValueError("Missing or non-object graph output")
        predicted, duplicate_edges = _pairs(
            report.get("directed_edges", report.get("direct_edges")), nodes, "directed_edges")
        if "directed_edges" in report and "direct_edges" in report:
            alias, _ = _pairs(report["direct_edges"], nodes, "direct_edges")
            if alias != predicted:
                raise ValueError("Conflicting directed edge fields")
        unresolved, duplicate_pairs = _pairs(
            report.get("unresolved_pairs", []), nodes, "unresolved_pairs", undirected=True)
    except (ValueError, TypeError, KeyError) as exc:
        parse_error = str(exc)

    parseable = parse_error is None
    point_skeleton = {tuple(sorted(e)) for e in predicted}
    missing = unresolved - point_skeleton if parseable else set()
    skeleton = point_skeleton | unresolved
    true_skeleton = {tuple(sorted(e)) for e in truth}
    total_pairs = len(nodes) * (len(nodes) - 1) // 2
    failed = failure is not None or not parseable
    result = {f"directed_{k}": v for k, v in _directed_with_unoriented(predicted, truth, missing).items()}
    result.update({f"skeleton_{k}": v for k, v in _prf(skeleton, true_skeleton).items()})
    point = _prf(predicted, truth)
    result.update({f"point_edges_directed_{k}": v for k, v in point.items()})
    result.update(
        metric_contract=CONTRACT, ambiguous_pair_policy=AMBIGUOUS_PAIR_POLICY,
        # An unoriented true adjacency already costs one missing edge in point
        # SHD; an unoriented false adjacency adds one. No direction is selected.
        shd=_shd(predicted, truth, nodes) + len(missing - true_skeleton),
        point_edges_shd=_shd(predicted, truth, nodes),
        graph_parseable=parseable, dag_valid=_dag(predicted, nodes) if parseable else False,
        schema_valid=not schema_errors, schema_errors=schema_errors,
        duplicates_valid=duplicate_edges + duplicate_pairs == 0,
        duplicate_directed_edge_count=duplicate_edges, duplicate_unresolved_pair_count=duplicate_pairs,
        complete_orientation=parseable and not missing,
        missing_provisional_orientation=bool(missing),
        missing_provisional_pair_count=len(missing),
        missing_provisional_pairs=[list(pair) for pair in sorted(missing)],
        unresolved_pair_count=len(unresolved),
        unresolved_pair_rate=len(unresolved) / total_pairs if total_pairs else 0.0,
        predicted_edge_count=len(predicted), evaluated_prediction_count=len(predicted) + len(missing),
        true_edge_count=len(truth), candidate_pair_count=len(skeleton), total_pair_count=total_pairs,
        primary_candidate_skeleton=[list(e) for e in sorted(skeleton)],
        primary_directed_edges=[list(e) for e in sorted(predicted)],
        primary_unoriented_pairs=[list(pair) for pair in sorted(missing)],
        graph_projection_applied=False, failed=failed, execution_failed=failure is not None,
        graph_invalid=not parseable, failure_reason=str(failure) if failure is not None else parse_error,
        all_attempt_denominator=True, valid=not failed,
    )
    # Acyclicity is an outcome metric, not an eligibility filter for edge scores.
    result["is_acyclic"] = bool(result["dag_valid"])
    result["acyclicity"] = int(result["is_acyclic"])
    result["output_contract_valid"] = bool(
        not failed and result["schema_valid"]
        and result["duplicates_valid"] and result["complete_orientation"])
    if failed:
        for prefix in ("directed", "skeleton", "point_edges_directed"):
            for metric in ("precision", "recall", "f1"):
                result[f"{prefix}_{metric}"] = 0.0
        result.update(shd=len(nodes) * (len(nodes) - 1),
                      point_edges_shd=len(nodes) * (len(nodes) - 1))
        # This is a penalty, not a fabricated complete-graph prediction. Counts
        # on failed attempts are deliberately null to prohibit misleading micro-F1.
        for prefix in ("directed", "skeleton", "point_edges_directed"):
            for metric in ("true_positives", "false_positives", "false_negatives"):
                result[f"{prefix}_{metric}"] = None
        result["failure_penalty_applied"] = True
    else:
        result["failure_penalty_applied"] = False
    return result
