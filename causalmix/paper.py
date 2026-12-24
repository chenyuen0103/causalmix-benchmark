"""Aggregate the public paired paper scores without rerunning inference."""
import json
from math import isfinite
from statistics import mean

LABELS = {
    'gpt-6-astra': 'GPT-6-Astra',
    'gpt-6-luna': 'GPT-6-Luna',
    'Qwen/Qwen3-Next-80B-A3B-Thinking-FP8': 'Qwen3-Next-80B',
    'openai/gpt-oss-120b': 'gpt-oss-120b',
    'Qwen/Qwen3-4B-Thinking-2507': 'Qwen3-4B-Thinking',
    'Skywork/Skywork-OR1-32B': 'Skywork-OR1-32B',
    'Qwen/Qwen3.8-27B': 'Qwen3.8-27B',
}


def full_budget(row):
    return (row['N'], row['M']) == (500, 32)


def read_archive(suite):
    path = suite.root / 'paper/model_scores.jsonl'
    if not path.is_file():
        raise ValueError('Download the full CausalMix-v1 dataset including paper/model_scores.jsonl')
    archive = {model: {} for model in LABELS}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        model, graph = row['model'], row['graph']
        if model not in archive or graph not in suite.graphs or graph in archive[model]:
            raise ValueError(f'Unexpected or duplicate paper record for {model} on {graph}')
        if row.get('status') != 'complete' or 'metadata_directed_f1' not in row:
            raise ValueError('Use the updated CausalMix-v1 archive with complete paired scores')
        # A graph may trade intervention rows for more than 500 observations.
        d = suite.graphs[graph]['variables']
        max_rows = 500 + 32 * d
        for field, limit in [('N', max_rows), ('M', 32), ('valid', 3), ('metadata_valid', 3)]:
            if type(row.get(field)) is not int or not 0 <= row[field] <= limit:
                raise ValueError(f'Invalid {field} for {model} on {graph}')
        if not 0 < row['N'] + d * row['M'] <= max_rows:
            raise ValueError(f'Unexpected total sample count for {model} on {graph}')
        if any(row.get(k) != 3 for k in ('responses', 'metadata_responses')):
            raise ValueError(f'Incomplete experiment for {model} on {graph}')
        for key in ('directed_f1', 'metadata_directed_f1', 'shd'):
            v = row.get(key)
            if (type(v) not in (float, int) or not isfinite(v) or v < 0
                    or (key != 'shd' and v > 1)):
                raise ValueError(f'Invalid {key} for {model} on {graph}')
        archive[model][graph] = row
    if len(suite.graphs) != 31 or any(rows.keys() != suite.graphs.keys() for rows in archive.values()):
        raise ValueError('Expected each of seven models on the same 31 graphs')
    return archive


def summarize(archive):
    results = {}
    for model, records in archive.items():
        rows = records.values()
        metadata = mean(r['metadata_directed_f1'] for r in rows)
        tables = mean(r['directed_f1'] for r in rows)
        results[LABELS[model]] = dict(
            graphs=len(rows), full_budget_graphs=sum(map(full_budget, rows)),
            metadata_f1_pct=round(100 * metadata, 2), tables_f1_pct=round(100 * tables, 2),
            gain_pp=round(100 * (tables - metadata), 2),
            tables_shd=round(mean(r['shd'] for r in rows), 2),
            metadata_valid=sum(r['metadata_valid'] for r in rows),
            tables_valid=sum(r['valid'] for r in rows),
        )
    return results
