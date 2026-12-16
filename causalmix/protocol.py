"""Directed-graph contract with acyclicity evaluated as a separate metric.

Node membership is always validated locally, including when the provider
schema omits large enums. Cycles do not make an otherwise well-formed graph
unscoreable; the scorer reports acyclicity independently.
"""

VERSION = "directed-graph-acyclicity-separate-v1"


def is_acyclic(edges, nodes):
    """Return whether the supplied directed edges form an acyclic graph."""
    children = {node: [] for node in nodes}
    indegree = {node: 0 for node in nodes}
    for parent, child in edges:
        children[parent].append(child)
        indegree[child] += 1
    ready = [node for node in nodes if indegree[node] == 0]
    visited = 0
    while ready:
        node = ready.pop()
        visited += 1
        for child in children[node]:
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
    return visited == len(nodes)


def output_schema(nodes):
    node = {'type': 'string'}
    if len(nodes) <= 76:
        node['enum'] = list(nodes)
    pairs = {'type': 'array', 'items': {'type': 'array', 'items': node,
                                      'minItems': 2, 'maxItems': 2}}
    strings = {'type': 'array', 'items': {'type': 'string'}}
    properties = dict(nodes={'type': 'array', 'items': node}, directed_edges=pairs,
        unresolved_pairs=pairs, point_selection_rule={'type': 'string'},
        evidence_notes=strings, limitations=strings)
    return dict(type='object', properties=properties, required=list(properties),
                additionalProperties=False)


def validate_output(report, nodes):
    """Raise on malformed directed graphs or omitted unresolved candidates.

    This validates structure, not truth, confidence, or correctness of prose.
    A provisional orientation is still a scored point prediction.
    """
    schema = output_schema(nodes)
    if not isinstance(report, dict) or set(report) != set(schema['required']):
        raise ValueError('Output fields do not match shared contract')
    if (not isinstance(report['nodes'], list) or len(report['nodes']) != len(nodes)
            or any(not isinstance(n, str) for n in report['nodes'])
            or set(report['nodes']) != set(nodes)):
        raise ValueError('Output must preserve every node exactly once')
    if not isinstance(report['point_selection_rule'], str) or not report['point_selection_rule'].strip():
        raise ValueError('Declare the point-estimate selection rule')
    for field in ['evidence_notes', 'limitations']:
        if not isinstance(report[field], list) or any(not isinstance(v, str) for v in report[field]):
            raise ValueError(field + ' must be a list of strings')
    pairs = {}
    for field in ['directed_edges', 'unresolved_pairs']:
        if not isinstance(report[field], list):
            raise ValueError(field + ' must be a list')
        unique = set()
        for pair in report[field]:
            if (not isinstance(pair, list) or len(pair) != 2
                    or any(not isinstance(n, str) or n not in nodes for n in pair)
                    or pair[0] == pair[1]):
                raise ValueError('Invalid edge/pair in ' + field)
            key = tuple(pair) if field == 'directed_edges' else tuple(sorted(pair))
            if key in unique:
                raise ValueError('Duplicate edge/pair in ' + field)
            unique.add(key)
        pairs[field] = unique
    skeleton = {tuple(sorted(p)) for p in pairs['directed_edges']}
    if not pairs['unresolved_pairs'].issubset(skeleton):
        raise ValueError('Every retained unresolved candidate needs a provisional DAG orientation')
    return {'valid': True, 'primary_candidate_skeleton': [list(p) for p in sorted(skeleton)]}
