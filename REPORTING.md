# Evaluation Guide

Use CausalMix to test your own hypothesis, reproduce the paper, or compare methods on identical inputs. You can run everything locally and keep your results private. No submission is required.

| Goal | Where to start |
|---|---|
| Vary the evidence, labels, encoding, or sample size | [Design an experiment](#design-an-experiment) |
| Reproduce the seven models’ reported scores | [Paper reference](#paper-reference) |
| Compare methods at a common sample budget | [Fixed-budget reference](#fixed-budget-reference) |

Install the package with `python -m pip install .` from the repository root. The examples assume the [full dataset](https://huggingface.co/datasets/chenyuen0103/causalmixv1) is in `../causalmixv1`. For a smaller download, start with the [Lite tutorial](TUTORIAL.md).

## Design an experiment

To test whether interventions help when labels are anonymous, keep the same 100 observations and add eight interventional samples per target.

```python
from causalmix import CausalMix

suite = CausalMix.from_pretrained("../causalmixv1")
obs = suite.prompt("asia", labels="anonymous", N=100, M=0)
both = suite.prompt("asia", labels="anonymous", N=100, M=8)
packed = suite.prompt("asia", labels="anonymous", N=100, M=8, encoding="packed")
```

Compare `obs` with `both` to study interventions. Compare `both` with `packed` to study encoding while keeping the samples fixed. Frozen inputs support 0–500 observations (`N`) and 0–32 interventional samples per target (`M`). Setting both to zero gives metadata alone. Use `arm="names"` for names alone.

For new samples or larger budgets, draw from the simulator with a seed.

```python
sim = CausalMix.from_simulator("../causalmixv1")
fresh = sim.prompt("asia", N=1000, M=64, seed=42)
pair = sim.sample_pair("asia", N=500, M=32, seed=42)
```

The pair contains samples from the original and edited graphs. See the [tutorial](TUTORIAL.md) for scoring changes to individual edges.

For an LLM, send only the request’s messages and response schema in a fresh conversation. Keep reference graphs, label mappings and file paths out of the prompt. Score each decoded prediction with the matching graph, labels and world, for example `suite.evaluate("asia", prediction, labels="anonymous", world="original")`. Use `None` for an unparseable response.

## Paper reference

The paper starts with 500 observations and 32 interventional samples per target. When the full prompt exceeds a model’s context window, the evaluation reduces the sample counts for that model and graph, reserving space for the answer.

To reproduce the 31-graph means for seven LLMs, use the [paired results archive](https://huggingface.co/datasets/chenyuen0103/causalmixv1/tree/8838730b9708278ec9b8f879d80504f05b375e86). This requires the current benchmark code and the updated `paper/model_scores.jsonl` with paired metadata and table scores. Older snapshots may lack these pairs.

```bash
causalmix ../causalmixv1 paper-results
```

This command aggregates saved scores without running inference. For a new model, measure the complete prompt with its tokenizer and chat template, choose sample counts that fit, and record the actual `(N, M)` for each graph. Use the custom prompt and scoring methods above. The [paper results](https://github.com/chenyuen0103/causalmix-benchmark#reproduce-the-31-graph-paper-results) give the reference means.

## Fixed-budget reference

For a comparison at identical sample counts, the following presets use 500 observations and 32 interventional samples per target. The `full` preset averages directed-edge F₁ over 31 graphs and counts context overflow as zero. This measures performance under a fixed input requirement. Keep these scores separate from runs that reduce the sample budget.

| Preset | Cases | Inputs | Metric |
|---|---:|---|---|
| `lite` | 5 | Original raw tables from Lite | Directed-edge F₁ |
| `full` | 31 | Original raw tables | Directed-edge F₁ |
| `anonymous` | 31 | Anonymous raw tables | Directed-edge F₁ |
| `adaptation` | 62 | Original and edited graphs with original labels | New-edge recall on edited graphs |
| `packed` | 31 | Packed rows | Directed-edge F₁ |
| `histogram` | 31 | Compact histograms | Directed-edge F₁ |
| `dictionary` | 31 | Block dictionaries | Directed-edge F₁ |

The Lite dataset contains 90 cases. Its preset selects one condition on five graphs. For adaptation, pair original and edited predictions by graph and replicate. Interpret new-edge recall alongside obsolete-edge retention, unchanged-edge recall and spurious edges. Predicting every edge would maximize recall.

```bash
DATA=../causalmixv1
python -m causalmix.evaluate "$DATA" --track full > cases.jsonl
# Generate predictions.jsonl using the model example in TUTORIAL.md.
python -m causalmix.evaluate "$DATA" predictions.jsonl --track full --replicates 3 > results.json
```

Each JSON line contains `case_id`, a 1-based `replicate`, and `prediction`. The example uses three responses per input. For a deterministic estimator, one run with `--replicates 1` suffices.

- A malformed response scores zero F₁. Use JSON `null` if decoding fails.
- If the prompt plus reserved output exceeds context, use `"status": "CTX", "prediction": null` for every replicate of that case.
- The evaluator checks for missing and duplicate attempts. It averages replicates within each graph and gives each graph equal weight.

The JSON field `leaderboard.value` holds the preset score as a percentage. Condition scores are fractions. For `full`, `leaderboard.graphs_processed` excludes overflow cases. Generated responses equal `attempts` minus `context_exceeded_cases × replicates`. Subtract `invalid` from generated responses to count valid outputs. A valid output can still contain cycles. The `acyclic` metric averages over valid predictions within each graph and then across graphs with valid predictions.

## Make comparisons reproducible

If you share results, describe the graph set, data and code revisions, labels, encoding, sample budgets, and any simulation seeds. Include the model version, inference settings, tools, context and output limits, repetitions and scoring rule. Coverage and validity help readers distinguish a missed edge from a prompt that never fit. For encoding studies, token counts and runtime on the same graphs help quantify the trade-off.
