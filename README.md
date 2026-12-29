# CausalMix: Benchmarking Hybrid Causal Discovery with Language Models

[Yuen Chen](https://chenyuen0103.github.io/) · [Hari Sundaram](https://sundaram.cs.illinois.edu/) · [Han Zhao](https://hanzhaoml.github.io/)<br>
Siebel School of Computing and Data Science, University of Illinois Urbana-Champaign

**[Project Page](https://chenyuen0103.github.io/causalmix/)** · **[Dataset](https://huggingface.co/datasets/chenyuen0103/causalmixv1)** · **[Interactive Playground](https://huggingface.co/spaces/chenyuen0103/causalmix)** · **[Tutorial](TUTORIAL.md)** · **[Citation](CITATION.cff)**

[![Tests](https://github.com/chenyuen0103/causalmix-benchmark/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/chenyuen0103/causalmix-benchmark/actions/workflows/tests.yml) [![Release](https://img.shields.io/github/v/release/chenyuen0103/causalmix-benchmark)](https://github.com/chenyuen0103/causalmix-benchmark/releases/latest)

Use CausalMix to compare causal graph predictions with and without sample rows, fit an intervention-aware HC-BIC baseline, or test whether predictions follow edits to the data-generating graph. The offline quickstart runs without model credentials.

[Data guide](DATASET.md) · [Report your results](REPORTING.md)

Original software uses [MIT](LICENSE). Original documentation uses [CC BY 4.0](LICENSE-DOCS). See [third-party notices](THIRD_PARTY.md) and [how to contribute](CONTRIBUTING.md).

The primary score is **mean directed F1 across 31 original graphs** at
(500, 32) with raw tables. A prompt exceeding the context window scores
zero. Report the number of graphs processed alongside the score.
See [reporting guide](REPORTING.md) for the full track.

The paper also reports results with model-specific sample budgets. The fixed-budget track above assigns zero to context overflows, so the two rankings can differ.

## Run the offline quickstart

From the code checkout with Python 3.10 or newer:

```bash
python -m pip install .
python examples/quickstart.py
```

The quickstart simulates a three-variable graph before and after an edge
change, fits HC-BIC using observational and interventional samples, and
scores the two predictions through the JSONL evaluator. It prints the
predicted edges and directed F1 for each graph. It runs on CPU with no
dataset download or account. Replace `predict(packet)` to try your estimator
on the same samples. See the [graph contribution example](CONTRIBUTING.md#add-a-graph)
for the mechanism and case index.

## Evaluate on Lite

[Run the interactive tutorial](TUTORIAL.md) with the standalone
[causalmix-lite.zip](https://huggingface.co/datasets/chenyuen0103/causalmixv1/resolve/main/causalmix-lite.zip). It contains 90 of
558 frozen cases, including both versions of five graphs. Explore the Asia
edit offline, reproduce ten HC-BIC fits and score JSONL predictions.
See [release terms](TERMS.md) before redistribution.

## Quick start with the full dataset

Use Python 3.10 or newer. Put the downloaded `causalmixv1` snapshot next to this repository. Run from the code directory.

```bash
python -m pip install .
python -m unittest discover -s tests
causalmix ../causalmixv1 verify
causalmix ../causalmixv1 prompt asia --arm metadata > metadata.json
causalmix ../causalmixv1 prompt asia --arm tables > tables.json
causalmix ../causalmixv1 bic asia > prediction.json
causalmix ../causalmixv1 score asia prediction.json
```

On Asia, HC-BIC should score 0.9333 directed-edge F1 with one structural edit. Start with small graphs. Exhaustive evaluation of candidate moves can be expensive on large graphs.

## Evaluate your own method

```python
from causalmix import Suite, report, score

suite = Suite("../causalmixv1")
packet = suite.load("asia")
# Replace this example edge list with the output of your estimator.
prediction = report(packet["nodes"], [["asia", "tub"]], "example")
print(score(prediction, suite.load("asia", "targets")))
```

For an LLM, send only the two messages and response schema from
`suite.prompt("asia", "tables")`. Use `"metadata"` for the no-sample control.
Parse the returned JSON object and pass it directly to `score`. The helper
`report` is for estimators that output edges. Rebuilding malformed LLM outputs
with it would bypass the format check. Keep graph IDs, filenames, targets,
reference predictions and the dataset index out of the model context.

The paper scores every captured response. Invalid outputs receive zero directed
and skeleton F1 and SHD equal to the reference edge count. A reversal counts once.
Acyclicity is reported separately. Average three responses per graph, then weight
graphs equally. The public `score` wrapper applies these rules over the diagnostic
scorer. Use fractions for per-graph F1 and percentages for reported means.

## Full benchmark and paper inputs

By default, `suite.load("asia")`, `suite.prompt("asia")` and the CLI use
500 observational samples and 32 interventional samples per target on every
graph, preserving source precision. Full tables can exceed model context limits.
For the archived GPT-6 prompts, use `suite.load("asia", paper=True)`,
`suite.prompt("asia", paper=True)` or `causalmix ../causalmixv1 prompt asia --paper`.
The GPT-6 models used smaller sample budgets on ten graphs. Each open-weight
model has its own budgets. See [the archive format](DATASET.md#evaluation).

## Generate fresh data and prompts

Use a local CausalMix-v1 snapshot (RC9 or later) with the 31 models in `models/`.
The simulator draws from their categorical, Gaussian or conditional-Gaussian
mechanisms. It accepts nonnegative integer budgets and seeds.

```python
from causalmix import CausalMix

suite = CausalMix.from_simulator("../causalmixv1")
obs = suite.prompt("asia", N=500, M=0, seed=42)
interventions = suite.prompt("asia", N=0, M=32, seed=42)
combined = suite.prompt("asia", N=500, M=32, seed=42)
compact = suite.prompt("asia", N=100, M=8, seed=42,
                       labels="anonymous", encoding="dictionary")
packet = suite.sample("asia", N=1000, M=80, seed=42)
pair = suite.sample_pair("asia", N=100, M=8, seed=42)
```

In simulator mode, `sample` and `prompt` draw fresh rows. The inherited
`load` method reads the snapshot, including scoring targets. The default
simulation seed is zero. For exact replay, record the snapshot revision,
the seed, Python and NumPy versions. These release checks used NumPy 2.2.6.
The same seed preserves prefixes within each sampling regime across budgets.
The original and modified worlds share random draws and intervention
assignments. The modified world uses the fixed edits in the snapshot.
Archived table inputs and the paper's five-graph simulator each have their own
sampling procedure.

```bash
causalmix ../causalmixv1 sample asia --N 1000 --M 80 --seed 42
causalmix ../causalmixv1 prompt asia --N 0 --M 32 --seed 42 --labels anonymous
```

Use `CausalMix.from_pretrained(path)` for the frozen benchmark. For an
available Hugging Face dataset, install the optional `hub` extra and call
`CausalMix.from_hub(repo_id, revision=commit_hash)`. The returned suite uses
frozen data. To simulate with that snapshot, pass its `root` to
`CausalMix.from_simulator`.

## Frozen sample budgets

Use `N` for observational samples and `M` for samples **per intervention target**.
Each omitted argument keeps its full value. Use integers from 0 to 500 for
`N` and from 0 to 32 for `M`.

```python
from causalmix import Suite

suite = Suite("../causalmixv1")
observations = suite.prompt("asia", N=500, M=0)
interventions = suite.prompt("asia", N=0, M=32)
both = suite.prompt("asia", N=100, M=8, labels="anonymous",
                    world="modified", encoding="dictionary")
packet = suite.load("asia", N=100, M=8)
```

The loader takes the first N observational rows and the first M rows from
each target separately. It retains the schema and target keys, using empty
arrays for missing regimes. Compact encodings are built after slicing.
The stored token counts describe full inputs only. The scoring target remains
the full DAG even when the input contains only observations.

```bash
causalmix ../causalmixv1 prompt asia --N 500 --M 0
causalmix ../causalmixv1 prompt asia --N 0 --M 32 --encoding packed
causalmix ../causalmixv1 bic asia --N 100 --M 8
```

The table budget (0, 0) returns the metadata-only control, with no encoding.
HC-BIC requires numerical samples. Omit budget arguments for explicit names-only
and metadata-only arms, scoring targets and archived paper replay.

## Original and modified graphs

The benchmark stores 310 table inputs. Both label conditions include four
representations for each original graph and raw JSON for each modified graph.
Requesting a compact encoding for a modified graph generates it in memory. Use the same settings for the input and target.

```python
from causalmix import Suite

suite = Suite("../causalmixv1")
view = dict(world="modified", labels="anonymous")
prompt = suite.prompt("asia", **view)
target = suite.load("asia", "targets", **view)
```

Use `world="original"` for reference graphs and `labels="original"` for
source labels. Both are defaults. Names-only and metadata-only inputs are
shared across each graph pair. Keep the target and mapping out of the prompt.

```bash
causalmix ../causalmixv1 prompt asia --world modified --labels anonymous
causalmix ../causalmixv1 bic asia --world modified --labels anonymous > edited.json
causalmix ../causalmixv1 score asia edited.json --world modified --labels anonymous
```

The dataset card describes the edit and sampling procedure. The public
`worlds` module implements parent substitution, resampling and label masking.
To resample from scratch, supply the source conditional probability tables or
Gaussian parameters. The distributed packets are ready for evaluation.

## Six input configurations

```python
from causalmix import Suite, encode, decode

suite = Suite("../causalmixv1")
names = suite.prompt("asia", arm="names")
metadata = suite.prompt("asia", arm="metadata")
for encoding in ("raw", "packed", "histogram", "dictionary"):
    prompt = suite.prompt("asia", arm="tables", encoding=encoding)
    print(encoding, suite.graphs["asia"][encoding + "_tokens"])

raw = suite.load("asia")
packed = encode(raw, "packed")
assert packed == suite.load("asia", encoding="packed")
assert decode(packed, "packed") == raw
```

The public package reads precomputed files by default. To encode your own
sample selection, use `encode(packet, encoding)` on a raw benchmark packet.
The decoder preserves every value and regime. Histogram decoding preserves
row counts and returns rows in packed sort order. Dictionaries share a
codebook across regimes for each block of up to four variables.

The CLI accepts `prompt asia --arm names` and `prompt asia --encoding dictionary`.
Compact variants use the selected samples. The `--paper` option applies
to the original raw and metadata messages. Token counts use o200k_base over
system and user text only. See the dataset card for details.

## Reproduce the 31-graph paper results

Use the [full dataset with paired scores](https://huggingface.co/datasets/chenyuen0103/causalmixv1/tree/8838730b9708278ec9b8f879d80504f05b375e86).
The command aggregates saved results without calling a model.

```bash
causalmix ../causalmixv1 paper-results
```

| Model | Full budget (of 31) | Metadata F1 (%) | Metadata + tables F1 (%) | Gain (pp) | SHD with tables |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPT-6-Astra | 21 | 53.32 | 62.63 | +9.32 | 223.11 |
| GPT-6-Luna | 21 | 28.18 | 27.27 | -0.91 | 318.46 |
| Qwen3-Next-80B | 12 | 6.87 | 14.04 | +7.17 | 502.02 |
| gpt-oss-120b | 8 | 9.22 | 9.93 | +0.72 | 379.37 |
| Qwen3-4B-Thinking | 12 | 0.69 | 6.70 | +6.01 | 314.57 |
| Skywork-OR1-32B | 8 | 4.53 | 3.97 | -0.56 | 316.13 |
| Qwen3.8-27B | 12 | 15.38 | 3.33 | -12.05 | 311.16 |

All means weight the 31 graphs equally. The paper adjusts the number of
samples to fit each model’s context window. Gains are paired differences
computed before rounding. The public full track instead scores overflow as
zero. See [the protocol](REPORTING.md) when submitting new results.

## Verify the 21-graph GPT-6-Astra and GIES comparison

`verify` checks file hashes, all 558 indexed cases, the Lite reference scores, packet dimensions and 93 archived prediction records.
It scores released directed edges using the recorded validity flags.
It then averages over the 21 graphs evaluated at (500, 32) in the paper.

| Method | Mean directed-edge F1 |
| --- | ---: |
| GPT-6-Astra with metadata | 59.18% |
| GIES | 69.61% |
| GPT-6-Astra with metadata and tables | 74.65% |

The metadata and GIES columns use stored graph scores. Replaying paid inference,
fitting GIES and reproducing every experiment in the paper are outside this package.

## Reproduce the separate five-graph simulation

```bash
causalmix ../causalmixv1 simulate ./paired
```

The simulator constructs three mechanism draws per topology on Asia, Sachs, Child,
Alarm and MAGIC-NIAB. Each draw produces an original graph and an edited graph
with matched random streams. It produces 130 input packets including shared
metadata controls, named and anonymous versions, and observational-only,
interventional-only and combined conditions. The edited graphs use the combined
budget. These draws are distinct from the 31 frozen benchmark inputs.

Read `paired/private/manifest.json` for the case list. Pass only the JSON object
from a case's `public_path` to `suite.paired_prompt(packet)`. Its system prompt
warns that familiar identifiers can have unconventional relationships. Keep
the manifest, seeds, mappings, mechanisms and oracle files for evaluation only.
The generator refuses to overwrite different files. For exact replay use NumPy
2.2.6. See `simulate.SPECIFICATION` for distributions and edit rules.

To add a topology, follow the structure in `simulation/sources.json`, give it a
new network identifier and call `causalmix.simulate.prepare` with your sources
dictionary and network names. The paired generator supports homogeneous
categorical or Gaussian systems. The main frozen suite also includes mixed data.

## Sources

Reference graphs come from the [bnlearn repository](https://www.bnlearn.com/bnrepository/).
Please cite the paper and acknowledge the original graph sources when using the benchmark.
The inherited QUVA-Lab notice is retained in `THIRD_PARTY/ENCO.txt` for applicable
upstream material. This notice does not grant a license to the dataset.

## Citation

For academic use, please cite the manuscript and record the dataset and
software revisions used in your experiment.

```bibtex
@unpublished{chen2026causalmix,
  title = {{CausalMix}: Benchmarking Hybrid Causal Discovery with Language Models},
  author = {Chen, Yuen and Sundaram, Hari and Zhao, Han},
  year = {2026},
  note = {Manuscript}
}
```
