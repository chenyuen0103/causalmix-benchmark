"""Offline paired SCM generation. Private provenance never enters public packets.

All numerical distributions and seed derivations are part of VERSION. This module
reads existing local topology/label files only; it never calls a model or network.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np

VERSION = "knowing-to-learning-generator-v1"
PANEL = ('asia', 'sachs', 'child', 'alarm', 'magic-niab')
CANONICAL_SETTINGS = ((500, 0), (0, 32), (500, 32))
MODIFIED_SETTINGS = ((500, 32),)
SPECIFICATION = {
    "categorical": "additive logits; intercept Normal(0,0.35); each parent matrix iid Normal(0,1), doubly centered and scaled to RMS Uniform(0.7,1.3)/sqrt(indegree); softmax inverse-CDF sampling",
    "continuous": "linear Gaussian; intercept Uniform(-0.5,0.5); independent equiprobable coefficient sign and magnitude Uniform(0.4,0.9)/sqrt(indegree); noise sd Uniform(0.8,1.2)",
    "interventions": "independent hard random assignments: uniform categorical codes, continuous Uniform(-2,2); fixed across worlds; incoming mechanism replaced",
    "transfer": "same-cardinality effect copied exactly; otherwise interpolate each child-logit column on equally spaced parent-state coordinates [0,1], then double-center; Gaussian coefficient copied exactly",
    "sampling": "PCG64 generators, separate hashed streams per replicate/regime/node; same exogenous draws across worlds; prefix nesting",
    "rounding": "continuous values rounded to four decimals after full latent-precision simulation; categorical values integer codes",
    "edits": "ceil(0.1*original edges), minimum one; seeded original-edge and replacement-node permutations; prefer matching cardinalities among acyclic eligible substitutions; never re-add original edges or remove added edges",
}


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def seed(*parts):
    return int.from_bytes(hashlib.sha256(encoded([VERSION, *parts])).digest()[:8], "big")


def rng(*parts):
    return np.random.Generator(np.random.PCG64(seed(*parts)))


def write(path, value):
    """Idempotent immutable output: refuse to replace different existing bytes."""
    path = Path(path)
    content = encoded(value) + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Existing artifact differs: {path}")
    else:
        with path.open("xb") as stream:
            stream.write(content)
    return hashlib.sha256(content).hexdigest()


def topological(nodes, edges):
    parents = {n: set() for n in nodes}
    for a, b in edges:
        if a == b or a not in parents or b not in parents:
            raise ValueError("Invalid edge endpoint")
        parents[b].add(a)
    result = []
    while len(result) < len(nodes):
        ready = [n for n in nodes if n not in result and not parents[n].difference(result)]
        if not ready:
            raise ValueError("Cyclic graph")
        result.extend(ready)
    return result


def topology_stats(nodes, edges):
    edges = set(map(tuple, edges))
    parents = {n: sorted(a for a, b in edges if b == n) for n in nodes}
    colliders = []
    for child, ps in parents.items():
        for i, a in enumerate(ps):
            for b in ps[i + 1:]:
                if (a, b) not in edges and (b, a) not in edges:
                    colliders.append([a, child, b])
    order = topological(nodes, edges)
    depths = {}
    for n in order:
        depths[n] = 1 + max((depths[p] for p in parents[n]), default=-1)
    return {"nodes": len(nodes), "edges": len(edges), "max_indegree": max(map(len, parents.values())),
            "indegrees": {n: len(ps) for n, ps in parents.items()},
            "v_structures": colliders, "longest_path": max(depths.values())}


def modify_graph(source, replicate):
    nodes, cards = source["nodes"], source["cards"]
    original = set(map(tuple, source["edges"]))
    current = set(original)
    random = rng(source["network"], replicate, "edits")
    candidates = sorted(original)
    random.shuffle(candidates)
    goal = max(1, math.ceil(len(original) / 10))
    substitutions, failures = [], []
    for old, child in candidates:
        replacements = list(nodes)
        random.shuffle(replacements)
        replacements.sort(key=lambda n: cards.get(n) != cards.get(old))
        for new in replacements:
            if new in (old, child) or (new, child) in original or (new, child) in current:
                continue
            trial = current - {(old, child)} | {(new, child)}
            try:
                topological(nodes, trial)
            except ValueError:
                continue
            current = trial
            substitutions.append({"removed": [old, child], "added": [new, child],
                                  "matched_cardinality": cards.get(old) == cards.get(new)})
            break
        else:
            failures.append({"edge": [old, child], "reason": "no eligible acyclic replacement"})
        if len(substitutions) == goal:
            break
    return sorted(current), {"requested": goal, "realized": len(substitutions),
                            "substitutions": substitutions, "failures": failures,
                            "canonical_stats": topology_stats(nodes, original),
                            "modified_stats": topology_stats(nodes, current)}


def mechanisms(source, replicate):
    params = {}
    for node in source["nodes"]:
        random = rng(source["network"], replicate, "mechanisms", node)
        parents = sorted(a for a, b in source["edges"] if b == node)
        scale = math.sqrt(max(1, len(parents)))
        if source["types"][node] == "categorical":
            card = source["cards"][node]
            effects = {}
            for parent in parents:
                matrix = random.normal(size=(source["cards"][parent], card))
                matrix = matrix - matrix.mean(0) - matrix.mean(1)[:, None] + matrix.mean()
                matrix *= random.uniform(0.7, 1.3) / (np.sqrt(np.mean(matrix ** 2)) * scale)
                effects[parent] = matrix.tolist()
            params[node] = {"intercept": random.normal(0, 0.35, card).tolist(), "effects": effects}
        else:
            params[node] = {"intercept": float(random.uniform(-0.5, 0.5)),
                            "noise_sd": float(random.uniform(0.8, 1.2)),
                            "effects": {p: float(random.choice([-1, 1]) * random.uniform(0.4, 0.9) / scale) for p in parents}}
    return params


def transfer_mechanisms(source, params, edits):
    modified = copy.deepcopy(params)
    for change in edits["substitutions"]:
        old, child = change["removed"]
        new, _ = change["added"]
        effect = modified[child]["effects"].pop(old)
        if source["cards"] and source["cards"][old] != source["cards"][new]:
            matrix = np.asarray(effect)
            old_x = np.linspace(0, 1, len(matrix))
            new_x = np.linspace(0, 1, source["cards"][new])
            matrix = np.array([np.interp(new_x, old_x, col) for col in matrix.T]).T
            matrix = matrix - matrix.mean(0) - matrix.mean(1)[:, None] + matrix.mean()
            effect = matrix.tolist()
        modified[child]["effects"][new] = effect
    return modified


def sample(source, edges, params, replicate, order, n, target=None):
    regime = "observational" if target is None else "intervention:" + target
    values = {}
    for node in topological(source["nodes"], edges):
        random = rng(source["network"], replicate, "sampling", regime, node)
        local = params[node]
        categorical = source["types"][node] == "categorical"
        if node == target:
            assignment = rng(source["network"], replicate, "assignment", target)
            values[node] = (assignment.integers(source["cards"][node], size=n) if categorical
                            else assignment.uniform(-2, 2, size=n))
        elif categorical:
            logits = np.tile(local["intercept"], (n, 1))
            for parent, effect in sorted(local["effects"].items()):
                logits += np.asarray(effect)[values[parent]]
            probs = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
            if not np.all(probs > 0):
                raise ValueError("Nonpositive categorical probabilities")
            values[node] = np.minimum((random.random(n)[:, None] > probs.cumsum(1)).sum(1), probs.shape[1] - 1)
        else:
            value = local["intercept"] + random.normal(0, local["noise_sd"], n)
            for parent, effect in sorted(local["effects"].items()):
                value = value + effect * values[parent]
            values[node] = value
    matrix = np.column_stack([values[node] for node in order])
    if source["cards"]:
        return matrix.astype(int).tolist()
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite Gaussian sample")
    return np.round(matrix, 4).tolist()


def label_mapping(source):
    order = list(source["nodes"])
    rng(source["network"], "display-order").shuffle(order)
    # IDs encode display position only, never ancestral rank or source order.
    anonymous = {node: f"V{i + 1:03d}" for i, node in enumerate(order)}
    return order, anonymous


def public_packet(source, order, mapping, pools, n_obs, n_int, anonymous=False):
    states = {mapping[n]: ([f"S{i + 1:03d}" for i in range(source["cards"][n])]
                          if anonymous else source["states"][n]) for n in order if n in source["cards"]}
    return {
        "nodes": [mapping[n] for n in order],
        "cardinalities": {mapping[n]: source["cards"][n] for n in order if n in source["cards"]},
        "variable_types": {mapping[n]: source["types"][n] for n in order},
        "states": states,
        "data": pools["data"][:n_obs],
        "interventions": {mapping[n]: pools["interventions"][n][:n_int] for n in order},
        "metadata": {
            "assumptions": {"acyclicity": True, "causal_markov": True, "causal_sufficiency": True,
                            "faithfulness": "not guaranteed", "selection": False, "interventions": True},
            "intervention_policy": {"type": "randomized perfect single-target intervention", "target_known": True,
                "assignment": "independent uniform categorical states or continuous Uniform(-2,2), for each potential target listed in interventions",
                "columns": "same order as nodes", "other_mechanisms": "unchanged", "regimes_pooled": False},
            "sampling": "Independent observational rows and separate known-target experimental regimes. Empty matrices contain no empirical evidence."
        },
    }


def prepare(out_dir, networks=PANEL, replicates=3, *, sources):
    """Create public packets plus PRIVATE manifest, mappings, SCMs and truth.

    Returns the private manifest; only each case's public_path is model input.
    Baselines have world='shared', replicate=0 and are created once per label
    view. Data cases have replicate=1..replicates. No baseline alias responses.
    """
    if not isinstance(replicates, int) or replicates < 1:
        raise ValueError("replicates must be a positive integer")
    networks = tuple(networks)
    if len(set(networks)) != len(networks):
        raise ValueError("Duplicate networks")
    out = Path(out_dir)
    manifest = {"version": VERSION, "specification": SPECIFICATION, "replicates": replicates,
                "networks": list(networks), "numpy_version": np.__version__, "cases": [], "pairs": [], "sources": {}}
    for network in networks:
        source = copy.deepcopy(sources[network])
        if source["network"] != network:
            raise ValueError("Source identifier must match network key")
        topological(source["nodes"], source["edges"])
        manifest["sources"][network] = source["source_files"]
        order, anonymous = label_mapping(source)
        mapping_path = f"private/{network}/mapping.json"
        write(out / mapping_path, {"nodes": source["nodes"], "display_order": order,
              "named_to_anonymous": anonymous, "anonymous_to_named": {v: k for k, v in anonymous.items()},
              "states": source["states"], "order_seed": seed(network, "display-order")})
        empty = {"data": [], "interventions": {n: [] for n in order}}

        def save_case(world, rep, labels, counts, pools, edges, pair_path=None):
            n_obs, n_int = counts
            mapping = anonymous if labels == "anonymous" else {n: n for n in order}
            case_id = f"{network}-{labels}-{world}-r{rep:02d}-o{n_obs}-i{n_int}"
            # Public filename is opaque as an additional guard against accidental filename prompting.
            public_path = "public/" + digest([VERSION, case_id])[:24] + ".json"
            packet = public_packet(source, order, mapping, pools, n_obs, n_int, labels == "anonymous")
            public_sha = write(out / public_path, packet)
            oracle_path = f"private/{network}/{world}-r{rep:02d}-{labels}.oracle.json"
            oracle = {"nodes": packet["nodes"], "directed_edges": sorted([[mapping[a], mapping[b]] for a, b in edges])}
            oracle_sha = write(out / oracle_path, oracle)
            manifest["cases"].append({"case_id": case_id, "network": network, "replicate": rep, "world": world,
                "labels": labels, "n_obs": n_obs, "n_int": n_int, "public_path": public_path, "public_sha256": public_sha,
                "oracle_path": oracle_path, "oracle_sha256": oracle_sha, "mapping_path": mapping_path, "pair_path": pair_path})

        for labels in ("named", "anonymous"):
            save_case("shared", 0, labels, (0, 0), empty, source["edges"])
        for rep in range(1, replicates + 1):
            modified_edges, edits = modify_graph(source, rep)
            canonical = mechanisms(source, rep)
            modified = transfer_mechanisms(source, canonical, edits)
            pair_path = f"private/{network}/replicate-{rep:02d}.json"
            pair = {"network": network, "replicate": rep, "edits": edits,
                    "seeds": {"mechanisms": seed(network, rep, "mechanisms"), "edits": seed(network, rep, "edits"),
                              "sampling": seed(network, rep, "sampling"), "assignment": seed(network, rep, "assignment")},
                    "seed_derivation": "SHA256([VERSION, network, replicate, component, optional regime, optional node]) first 8 bytes big endian; root component seeds identify families, node/regime seeds computed directly",
                    "canonical": {"edges": source["edges"], "mechanisms": canonical},
                    "modified": {"edges": modified_edges, "mechanisms": modified}}
            pair_sha = write(out / pair_path, pair)
            manifest["pairs"].append({"network": network, "replicate": rep, "path": pair_path, "sha256": pair_sha})
            for world, edges, params, settings in (("canonical", source["edges"], canonical, CANONICAL_SETTINGS),
                                                     ("modified", modified_edges, modified, MODIFIED_SETTINGS)):
                pools = {"data": sample(source, edges, params, rep, order, 500),
                         "interventions": {n: sample(source, edges, params, rep, order, 32, n) for n in order}}
                for labels in ("named", "anonymous"):
                    for counts in settings:
                        save_case(world, rep, labels, counts, pools, edges, pair_path)
    manifest["numerical_dataset_count"] = len(networks) * replicates * (len(CANONICAL_SETTINGS) + len(MODIFIED_SETTINGS))
    manifest["public_packet_count"] = len(manifest["cases"])
    write(out / "private/manifest.json", manifest)
    return manifest
