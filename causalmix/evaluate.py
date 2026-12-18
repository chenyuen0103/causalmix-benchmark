"""List frozen cases or score a complete JSONL prediction file."""
import argparse
from collections import defaultdict
import json
from statistics import mean

from . import Suite, score
from .benchmark import CONDITION
from . import tracks


def _changes(prediction, valid, original, modified):
    if set(original['nodes']) != set(modified['nodes']):
        raise ValueError('Edit targets must use the same node IDs')
    before = set(map(tuple, original['directed_edges']))
    after = set(map(tuple, modified['directed_edges']))
    predicted = set(map(tuple, prediction['directed_edges'])) if valid else set()

    def fraction(edges):
        return len(predicted & edges) / len(edges) if edges else None

    return dict(introduced_recall=fraction(after - before),
                obsolete_retention=fraction(before - after),
                unchanged_recall=fraction(before & after),
                spurious_count=len(predicted - before - after))


def edit_metrics(prediction, original_target, modified_target):
    """Measure directed edit recovery. Empty reference subsets yield None."""
    valid = score(prediction, modified_target)['valid']
    return dict(valid=valid, **_changes(prediction, valid, original_target, modified_target))


def _macro(records):
    """Average replicates within each graph, then give graphs equal weight."""
    def average(values):
        defined = [v for v in values if v is not None]
        return mean(defined) if defined else None

    return {key: average(average(row[key] for row in runs) for runs in records.values())
            for key in next(iter(records.values()))[0]}


def evaluate(cases, rows, replicates=1):
    """Validate complete coverage. Each row requires case_id, replicate and prediction."""
    if type(replicates) is not int or replicates < 1:
        raise ValueError('replicates must be a positive integer')
    selected = {}
    for case in cases:
        if case.id in selected:
            raise ValueError(f'Duplicate selected case: {case.id}')
        selected[case.id] = case
    if not selected:
        raise ValueError('No cases selected')

    results = {}
    context = {}
    for i, row in enumerate(rows, 1):
        fields = {'case_id', 'replicate', 'prediction'}
        if not isinstance(row, dict) or set(row) not in (fields, fields | {'status'}):
            raise ValueError(f'Row {i}: expected case_id, replicate and prediction')
        name, rep, pred = row['case_id'], row['replicate'], row['prediction']
        if not isinstance(name, str) or name not in selected:
            raise ValueError(f'Row {i}: unknown case {name!r}')
        if type(rep) is not int or not 1 <= rep <= replicates:
            raise ValueError(f'Row {i}: replicate must be an integer in 1..{replicates}')
        if (name, rep) in results:
            raise ValueError(f'Row {i}: duplicate {name} replicate {rep}')
        if pred is not None and not isinstance(pred, dict):
            raise ValueError(f'Row {i}: prediction must be an object or null')
        if 'status' in row:
            if row['status'] != 'CTX' or pred is not None:
                raise ValueError(f'Row {i}: CTX requires a null prediction')
        if context.setdefault(name, 'status' in row) != ('status' in row):
            raise ValueError('Context status must match across replicates')
        case = selected[name]
        result = case.score(pred)
        if case.regime == 'combined' and case.encoding == 'raw':
            result.update(_changes(pred, result['valid'], case.target('original'),
                                   case.target('modified')))
        results[name, rep] = result

    missing = len(selected) * replicates - len(results)
    if missing:
        first = next((name, rep) for name in selected for rep in range(1, replicates + 1)
                     if (name, rep) not in results)
        raise ValueError(f'Missing {missing} attempts, first missing {first}')

    conditions = defaultdict(dict)
    paired = defaultdict(dict)
    for name, case in selected.items():
        runs = [results[name, rep] for rep in range(1, replicates + 1)]
        conditions[case.condition][case.graph] = runs
        if case.world != 'modified':
            continue
        original = f'{case.graph}/original/{case.labels}/{case.arm}/{case.regime}/{case.encoding}'
        if original in selected:
            deltas = []
            for rep, edited in enumerate(runs, 1):
                base = results[original, rep]
                deltas.append({k: None if edited[k] is None or base[k] is None
                               else edited[k] - base[k] for k in edited})
            paired[case.condition][case.graph] = deltas

    def summarize(groups):
        return {name: dict(graphs=len(records), attempts=len(records) * replicates,
                           **_macro(records)) for name, records in groups.items()}

    return dict(cases=len(selected), attempts=len(results),
                context_exceeded_cases=sum(context.values()),
                invalid=sum(not context[name] and not result['valid']
                            for (name, _), result in results.items()),
                conditions=summarize(conditions), modified_minus_original=summarize(paired))


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f'Duplicate JSON key {key!r}')
        obj[key] = value
    return obj


def _reject_constant(name):
    raise ValueError(f'Invalid JSON number {name}')


def read_jsonl(stream):
    for line_number, line in enumerate(stream, 1):
        try:
            yield json.loads(line, object_pairs_hook=_unique, parse_constant=_reject_constant)
        except ValueError as exc:
            raise ValueError(f'Line {line_number}: {exc}') from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset')
    parser.add_argument('predictions', nargs='?', help='JSONL file, omit to list case IDs')
    parser.add_argument('--replicates', type=int, default=1)
    parser.add_argument('--track', choices=tracks.TRACKS)
    parser.add_argument('--lite', action='store_true')
    for key in ('graph', *CONDITION):
        parser.add_argument('--' + key)
    args = vars(parser.parse_intermixed_args())
    predictions = args.pop('predictions')
    replicates = args.pop('replicates')
    try:
        suite = Suite(args.pop('dataset'))
        track = args.pop('track')
        if track and any(v is not None and v is not False for v in args.values()):
            parser.error('--track cannot be combined with case filters')
        cases = tracks.select(suite, track) if track else suite.cases(**args)
        if predictions is None:
            for case in cases:
                print(json.dumps(dict(case_id=case.id, N=case.N, M=case.M)))
        else:
            with open(predictions, encoding='utf-8') as stream:
                result = evaluate(cases, read_jsonl(stream), replicates)
            if track:
                result['leaderboard'] = tracks.summarize(track, cases, result)
            print(json.dumps(result, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
