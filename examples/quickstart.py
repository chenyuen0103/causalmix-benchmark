"""Simulate a synthetic graph pair, fit HC-BIC, and score the submission."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from causalmix import CausalMix, report
from causalmix.bic import fit
from causalmix.evaluate import evaluate, read_jsonl

GRAPH = "toy_chain"
NODES = ["x", "y", "z"]
N, M, SEED = 500, 32, 42


def write_fixture(root):
    """Write the mechanisms, scoring targets, and case index for the toy graph."""
    noisy_copy = [[0.95, 0.05], [0.05, 0.95]]
    files = {
        "metadata": {
            "nodes": NODES,
            "cardinalities": {node: 2 for node in NODES},
            "metadata": {"states": {node: ["off", "on"] for node in NODES}},
        },
        "models": {
            "x": {"kind": "categorical", "parents": [], "cpt": [0.5, 0.5]},
            "y": {"kind": "categorical", "parents": ["x"], "cpt": noisy_copy},
            "z": {"kind": "categorical", "parents": ["y"], "cpt": noisy_copy},
        },
        "targets": {"nodes": NODES, "directed_edges": [["x", "y"], ["y", "z"]]},
        "modified/targets": {"nodes": NODES, "directed_edges": [["x", "y"], ["x", "z"]]},
        "edits": {"changes": [{"removed": ["y", "z"], "added": ["x", "z"]}]},
    }
    for folder, contents in files.items():
        path = root / folder / f"{GRAPH}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(contents) + "\n")

    data = root / "data"
    data.mkdir()
    (data / "graphs.jsonl").write_text(json.dumps({"graph": GRAPH}) + "\n")
    with (data / "instances.jsonl").open("w") as index:
        for world in ("original", "modified"):
            row = dict(graph=GRAPH, world=world, labels="original", arm="tables",
                       regime="combined", encoding="raw", N=N, M=M)
            print(json.dumps(row), file=index)
    for name in ("controls", "single_regime"):
        (data / f"{name}.jsonl").touch()


def predict(packet):
    """Replace this function to evaluate your own estimator on the same samples."""
    result = fit(packet)
    if result["status"] != "ok":
        raise RuntimeError(f"HC-BIC fit failed: {result['status']}")
    return report(packet["nodes"], result["directed_edges"], "HC-BIC")


def main():
    with TemporaryDirectory(prefix="causalmix-quickstart-") as directory:
        root = Path(directory)
        write_fixture(root)
        simulator = CausalMix.from_simulator(root)
        cases = list(CausalMix.from_pretrained(root).cases(graph=GRAPH))
        submission = root / "predictions.jsonl"
        with submission.open("w") as stream:
            for case in cases:
                packet = simulator.sample(case.graph, world=case.world,
                                          N=case.N, M=case.M, seed=SEED)
                row = dict(case_id=case.id, replicate=1, prediction=predict(packet))
                print(json.dumps(row, allow_nan=False), file=stream)
        with submission.open() as stream:
            rows = list(read_jsonl(stream))
        scores = evaluate(cases, rows)
        if scores["invalid"] or any(
            result["valid"] != 1 or result["acyclic"] != 1
            for result in scores["conditions"].values()
        ):
            raise RuntimeError("Expected a valid DAG prediction for each synthetic case")
        for case, row in zip(cases, rows):
            edges = row["prediction"]["directed_edges"]
            f1 = scores["conditions"][case.condition]["directed_f1"]
            print(f"{case.id}\n  Predicted edges: {edges}\n  Directed F1: {f1:.3f}")


if __name__ == "__main__":
    main()
