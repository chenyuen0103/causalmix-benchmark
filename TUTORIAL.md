# CAUSALMIX: Benchmarking Hybrid Causal Discovery with Language Models

This tutorial shows how to measure what a model gains from numerical samples
and variable labels, then test whether its predictions follow changes in the
data-generating graph. Start with a local example on Asia or open the
[interactive demo](https://huggingface.co/spaces/chenyuen0103/causalmix)
for a separate six-variable example.

## 1. Choose the data for your experiment

Use Python 3.10 or later. Run the commands from the
[code repository’s main branch](https://github.com/chenyuen0103/causalmix-benchmark/tree/main).
Download the [dataset](https://huggingface.co/datasets/chenyuen0103/causalmixv1)
or unzip its `causalmix-lite.zip` next to the code directory.

| Goal | Data | What you can check |
|---|---|---|
| Try the evaluator locally | Lite, 90 cases across Cancer, Earthquake, Asia, Sachs and Child | Prompt construction, scoring and a data-only baseline |
| Evaluate a new model | Full CausalMix-v1, 31 original graphs and 31 edited counterparts | Fixed-budget recovery and adaptation |
| Reproduce the paper’s comparisons | Paper archive and five-graph simulator in the full download | Reported scores, archived prompts and paired simulations |

```bash
python -m pip install .
DATA=../causalmix-lite
causalmix "$DATA" verify
```

Lite verification reports five graphs and 90 cases. The local examples in
Sections 2–4 require no model credentials.

## 2. Compare evidence sources

In the paper, **hybrid causal discovery** means recovering a causal graph
from semantic information, numerical evidence or both. In a budget
`(N, M)`, N counts observational samples and M counts interventional
samples **per target**. Asia has eight variables, so (500, 32) supplies
500 observations and 256 interventional samples.

```python
from causalmix import CausalMix

suite = CausalMix.from_pretrained("../causalmix-lite")
names = suite.prompt("asia", arm="names")
metadata = suite.prompt("asia", arm="metadata")
tables = suite.prompt("asia", N=500, M=32)
anonymous = suite.prompt("asia", N=500, M=32, labels="anonymous")
print(tables["messages"][0]["content"])
```

Use the same inference settings and a fresh conversation for each request.
Send only `messages` and `schema` to the model.

| Paper question | Controlled comparison |
|---|---|
| RQ1. How does recovery compare with data-only methods? | Compare direct predictions with a statistical estimate on the same samples. |
| RQ2. What do numerical samples add? | Subtract metadata-only directed-edge F₁ from metadata+tables F₁. The names-only prompt omits type and state information. |
| RQ3. What do labels add? | Compare original and anonymous labels on identical samples. Repeat without samples using `arm="metadata"`. |
| RQ4. Does the model follow changed relationships? | Keep labels fixed and compare original and edited systems. Score added and removed edges separately. |
| RQ5. Does revising a graph help? | Compare the model’s revision with both the supplied HC-BIC graph and its direct prediction. This requires a separate revision prompt. |
| RQ6. Does a compact encoding preserve recovery? | Hold samples fixed and change `encoding` among `raw`, `packed`, `histogram` and `dictionary`. Test larger budgets separately. |

For RQ2, use `suite.prompt("asia", N=500, M=0)` for observations alone
and `suite.prompt("asia", N=0, M=32)` for interventions alone.
Compare each with metadata alone to measure its independent contribution.
To study direction, compare observational and combined inputs under
anonymous labels. Skeleton F₁ measures whether the right pairs are connected.
Directed-edge F₁ also requires the correct direction. Both use the generating
graph as the target, even when observations alone leave directions ambiguous.

## 3. Inspect an edit and reproduce HC-BIC on Lite

```bash
python examples/explore.py "$DATA" asia.html
```

Open `asia.html` and start with the original graph. Seven of eight edges
survive the edit. Copying the original graph therefore scores **87.5%
directed-edge F₁** while missing the only new edge. Remove `lung → either`
and add `asia → either`. The first action lowers obsolete-edge retention
to zero. The second raises introduced-edge recall to 100%. Keep the
visualization and its answers out of model inputs.

The paper illustrates a different Asia edit in Figure 4, where Tuberculosis
replaces Bronchitis as a parent of Dyspnea. Section 4 below shows how to
generate the paper’s five-graph study.

```bash
python examples/run_lite.py "$DATA" my_hc_bic.jsonl
python -m causalmix.evaluate "$DATA" my_hc_bic.jsonl \
  --lite --labels original --regime combined --encoding raw
```

This example fits HC-BIC once per table on five original and five edited
graphs. The reference means are **87.04%** and **89.65%** directed-edge
F₁, respectively. Compare the condition scores with
`$DATA/references/hc_bic_lite.json`. The public `--track lite` ranking uses
only the five original graphs.

For each pair, `modified_minus_original` compares predictions before and
after the edit. Whole-graph scores use each graph’s own target. Both
predictions use the same edit sets for the following metrics.

| Metric | Interpretation |
|---|---|
| `introduced_recall` | Fraction of added edges recovered. Higher is better. |
| `obsolete_retention` | Fraction of removed edges still predicted. Lower is better. |
| `unchanged_recall` | Fraction of edges shared by both targets that the model recovers. |
| `spurious_count` | Number of predicted edges absent from both targets. |

An empty prediction retains no obsolete edges and recovers no new ones.
Read the two metrics together with output validity. A null ratio means
the denominator is zero.

## 4. Reproduce the paper’s settings

The remaining commands require the full snapshot.

```bash
DATA=../causalmixv1
causalmix "$DATA" verify
causalmix "$DATA" prompt asia --paper > asia-paper.json
causalmix "$DATA" simulate ./paired
```

**Model-specific budgets (RQ1 and RQ2).** With the [updated full archive](https://huggingface.co/datasets/chenyuen0103/causalmixv1/tree/8838730b9708278ec9b8f879d80504f05b375e86), run

```bash
causalmix "$DATA" paper-results > paper-results.json
```

Each model has 31 paired scores. For GPT-6-Astra, adding tables raises mean
directed F1 from 53.32% to 62.63%, a gain of 9.32 percentage points before
rounding. The output also reports SHD with tables and validity counts out
of 93 responses per condition. This command aggregates reported scores
without new inference. Section 5 shows how to compare new models at identical sample counts.

**Shared full budget (RQ1).** Verification checks the archived
predictions and reproduces the 21-graph means at (500, 32). GPT-6-Astra
scores 59.18% with metadata alone and 74.65% with metadata+tables.
GIES scores 69.61%. The verifier reads stored metadata-only and GIES
scores and rescores archived table predictions. It makes no model calls.
The GPT-6 models use reduced budgets on ten graphs. Eight graphs fit
every model at the full budget, allowing a separate comparison with
identical sample counts.

**Interventions and edited graphs (RQ2 and RQ4).** The simulator generates
three causal models per topology for Asia, Sachs, Child, Alarm and MAGIC-NIAB.
Use NumPy 2.2.6 for exact replay. For the first Asia draw, build one
request for each graph version with the same labels and sample budget.

```python
import json
from pathlib import Path
from causalmix import CausalMix

suite = CausalMix.from_pretrained("../causalmixv1")
root = Path("paired")
cases = json.loads((root / "private/manifest.json").read_text())["cases"]
requests = {}
for case in cases:
    if (case["network"], case["replicate"], case["labels"],
        case["n_obs"], case["n_int"]) == ("asia", 1, "named", 500, 32):
        packet = json.loads((root / case["public_path"]).read_text())
        requests[case["world"]] = suite.paired_prompt(packet)
assert set(requests) == {"canonical", "modified"}
```

Send each request in a separate conversation. The study’s system prompt
warns that familiar names may suggest relationships that do not hold.
Keep the manifest, graph version, mechanisms and targets out of the prompt.

The paper collects three responses per draw and averages responses within
draw, draws within graph, then graphs equally. RQ3 uses the five frozen
benchmark datasets. The public `adaptation` track covers 31 graph pairs with its own edits.
Its primary metric is introduced-edge recall on the edited graphs.

## 5. Evaluate a new model

The fixed-budget `full` track uses original labels and raw tables at (500, 32)
on 31 original graphs. List the case IDs first.

```bash
python -m causalmix.evaluate "$DATA" --track full > cases.jsonl
```

Implement `fits_context(request)` using your tokenizer, chat template and
reserved output tokens. Implement `predict(messages, schema)` with your model
client. Return the unmodified prediction object, including objects with format
errors. Return `None` if the response cannot be decoded as a JSON object. The following template uses three independent responses per input.

```python
import json
from causalmix import CausalMix, tracks

suite = CausalMix.from_pretrained("../causalmixv1")
with open("predictions.jsonl", "x") as output:
    for case in tracks.select(suite, "full"):
        request = case.prompt()
        fits = fits_context(request)
        for rep in range(1, 4):
            row = dict(case_id=case.id, replicate=rep, prediction=None)
            if fits:
                row["prediction"] = predict(request["messages"], request["schema"])
            else:
                row["status"] = "CTX"
            print(json.dumps(row, allow_nan=False), file=output)
```

```bash
python -m causalmix.evaluate "$DATA" predictions.jsonl --track full --replicates 3
```

**Fixed-budget score.** Each graph contributes equally. A full prompt that
exceeds context scores zero, so the denominator stays 31. Report coverage
alongside the score. Missing or duplicate attempts prevent a complete score.
Report context-adjusted budgets separately.

**Output scoring.** Invalid responses count as empty graphs. Both F₁ scores
are zero and structural Hamming distance (SHD) equals the reference edge
count. Lower SHD is better. The evaluator reports condition F₁ as a fraction
and the track score as a percentage in `leaderboard.value`.

See the [Evaluation Guide](REPORTING.md) for custom experiments, reference settings and reproducibility tips.
