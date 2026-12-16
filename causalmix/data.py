"""Validate the public, complete-row, known-single-target data contract.

Validation returns a detached copy and does not normalize rows, names, state
order, targets, or metadata. Unknown fields are rejected rather than silently
projecting away a possible private oracle. Missing interventions are permitted
for observational-only fits; missing mechanism evidence is handled by BIC.
"""
from __future__ import annotations

import copy
import math


VERSION = "public-raw-v1"
PUBLIC_KEYS = frozenset({"nodes", "cardinalities", "data", "interventions", "metadata",
                         "variable_types", "states", "intervention_specs"})
METADATA_KEYS = frozenset({"states", "variable_types", "assumptions", "intervention_policy", "sampling"})
_NESTED_KEYS = {
    "assumptions": {"acyclicity", "causal_markov", "causal_sufficiency", "faithfulness", "interventions", "selection"},
    "intervention_policy": {"type", "target_known", "assignment", "columns", "other_mechanisms", "regimes_pooled", "target_mechanism"},
}


def _finite_number(value):
    return type(value) in (int, float) and (type(value) is int or math.isfinite(value))


def _json_data(value, ancestors=None):
    """Check JSON primitives directly, even when called without the JSON loader.

    Exact builtin types exclude object subclasses with custom comparisons or
    serialization behavior. Cycle checks avoid recursing into Python graphs
    that cannot be represented by a saved public JSON artifact.
    """
    kind = type(value)
    if value is None or kind in (str, bool, int):
        return
    if kind is float:
        if not math.isfinite(value):
            raise ValueError("Public values must be finite JSON data")
        return
    if kind not in (dict, list):
        raise ValueError("Public values must use builtin JSON types")
    ancestors = set() if ancestors is None else ancestors
    if id(value) in ancestors:
        raise ValueError("Public values cannot contain circular references")
    if len(ancestors) >= 64:
        raise ValueError("Public data exceeds supported JSON nesting depth")
    ancestors.add(id(value))
    try:
        if kind is dict and any(type(key) is not str for key in value):
            raise ValueError("Public JSON object keys must be strings")
        for item in value.values() if kind is dict else value:
            _json_data(item, ancestors)
    finally:
        ancestors.remove(id(value))


def schema(public):
    """Return node order, explicit types, and categorical cardinalities."""
    nodes = public.get("nodes")
    if (not isinstance(nodes, list) or not nodes
            or any(type(node) is not str or not node for node in nodes)
            or len(set(nodes)) != len(nodes)):
        raise ValueError("nodes must be distinct nonempty strings")
    metadata = public.get("metadata", {})
    types = public.get("variable_types", metadata.get("variable_types"))
    if types is None:
        types = {node: "categorical" for node in nodes}
    if (not isinstance(types, dict) or set(types) != set(nodes)
            or any(type(value) is not str or value not in ("categorical", "continuous") for value in types.values())):
        raise ValueError("variable_types must declare categorical or continuous for every node")
    for field in ("variable_types", "states"):
        if field in public and field in metadata and public[field] != metadata[field]:
            raise ValueError("Conflicting top-level and metadata " + field)
    categorical = {node for node in nodes if types[node] == "categorical"}
    cards = public.get("cardinalities")
    if isinstance(cards, list) and len(cards) == len(nodes):
        cards = dict(zip(nodes, cards))
    if (not isinstance(cards, dict) or set(cards) != categorical
            or any(type(value) is not int or value < 1 for value in cards.values())):
        raise ValueError("Declare positive integer cardinalities for exactly the categorical nodes")
    states = public.get("states", metadata.get("states"))
    if states is not None:
        if not isinstance(states, dict) or set(states) != categorical:
            raise ValueError("states must describe exactly the categorical nodes")
        for node, labels in states.items():
            if (not isinstance(labels, list) or len(labels) != cards[node]
                    or any(type(label) is not str for label in labels)
                    or len(set(labels)) != len(labels)):
                raise ValueError("states must contain unique strings matching cardinalities")
    return list(nodes), dict(types), dict(cards)


def _rows(rows, nodes, cards):
    if not isinstance(rows, list):
        raise ValueError("Every data matrix must be a list of numeric rows")
    for row in rows:
        if not isinstance(row, list) or len(row) != len(nodes):
            raise ValueError("Every row must follow public node order and width")
        for node, value in zip(nodes, row):
            if node in cards:
                if type(value) is not int or not 0 <= value < cards[node]:
                    raise ValueError("Categorical state codes must be bounded integers")
            elif not _finite_number(value):
                raise ValueError("Continuous values must be finite numbers")
            # The numerical backend uses float64 for continuous regressions.
            if node not in cards:
                try:
                    if not math.isfinite(float(value)):
                        raise ValueError("Continuous values must be finite in float64")
                except OverflowError as exc:
                    raise ValueError("Continuous values must be finite in float64") from exc


def validate_public(public):
    """Reject private/unknown fields and invalid types; return a deep copy."""
    _json_data(public)
    if (not isinstance(public, dict) or set(public) - PUBLIC_KEYS
            or not {"nodes", "cardinalities", "data"} <= set(public)):
        raise ValueError("Unexpected or missing public fields; possible private/oracle data")
    metadata = public.get("metadata", {})
    if not isinstance(metadata, dict) or set(metadata) - METADATA_KEYS:
        raise ValueError("Unexpected public metadata fields")
    for field, allowed in _NESTED_KEYS.items():
        if field not in metadata:
            continue
        values = metadata[field]
        if (not isinstance(values, dict) or set(values) - allowed
                or any(not (type(value) in (str, bool) or _finite_number(value)) for value in values.values())):
            raise ValueError("Unexpected public " + field + " fields or values")
    if "sampling" in metadata and type(metadata["sampling"]) is not str:
        raise ValueError("sampling must be public descriptive text")
    policy = metadata.get("intervention_policy", {})
    if "target_known" in policy and policy["target_known"] is not True:
        raise ValueError("Only known-target interventions are supported")
    if "regimes_pooled" in policy and policy["regimes_pooled"] is not False:
        raise ValueError("Intervention regimes must remain separate")
    nodes, types, cards = schema(public)
    interventions = public.get("interventions", {})
    if not isinstance(interventions, dict) or set(interventions) - set(nodes):
        raise ValueError("interventions must map known single-target node names to matrices")
    _rows(public["data"], nodes, cards)
    for rows in interventions.values():
        _rows(rows, nodes, cards)
    if "intervention_specs" in public:
        specs = public["intervention_specs"]
        if not isinstance(specs, dict) or set(specs) != set(interventions):
            raise ValueError("intervention_specs must match supplied intervention targets")
        for node, spec in specs.items():
            if (not isinstance(spec, dict)
                    or set(spec) - {"target", "kind", "low", "high", "observation_mean", "observation_sd"}
                    or spec.get("target") != node):
                raise ValueError("Unexpected intervention specification")
            expected = "uniform_categorical" if types[node] == "categorical" else "uniform_continuous"
            if spec.get("kind") != expected:
                raise ValueError("Intervention kind differs from target type")
            numeric = {"low", "high", "observation_mean", "observation_sd"}
            if any(not _finite_number(spec[key]) for key in numeric & set(spec)):
                raise ValueError("Intervention specification values must be finite numbers")
            if types[node] == "continuous" and (not numeric <= set(spec)
                    or spec["low"] >= spec["high"] or spec["observation_sd"] <= 0):
                raise ValueError("Invalid continuous intervention bounds")
    return copy.deepcopy(public)
