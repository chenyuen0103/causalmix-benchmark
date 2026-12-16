"""Fit HC-BIC on the ten Lite raw tables with original labels."""
import argparse
import json
from causalmix import CausalMix, report
from causalmix.bic import fit
from causalmix.evaluate import evaluate


def run(suite):
    cases = list(suite.cases(lite=True, labels='original', regime='combined', encoding='raw'))
    rows = []
    for case in cases:
        packet = suite.load(case.graph, world=case.world)
        result = fit(packet)
        if result['status'] != 'ok':
            raise RuntimeError(f'Fit failed on {case.id}')
        prediction = report(packet['nodes'], result['directed_edges'], 'HC-BIC')
        rows.append(dict(case_id=case.id, replicate=1, prediction=prediction))
    return rows, evaluate(cases, rows)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('dataset')
    cli.add_argument('output', help='New submission file')
    args = cli.parse_args()
    rows, scores = run(CausalMix.from_pretrained(args.dataset))
    with open(args.output, 'x') as out:
        for row in rows:
            print(json.dumps(row, sort_keys=True), file=out)
    print(json.dumps(scores, indent=2))
