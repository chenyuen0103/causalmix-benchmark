# CausalMix-v1 data guide

## Full evaluation

The default test split indexes **310 table inputs**. Each of the 31 reference
graphs has four table representations. Each modified counterpart has one
raw JSON table per label condition. The companion code can generate compact
versions of modified tables on demand.

| Graphs | Representations | Label conditions | Inputs |
| --- | ---: | ---: | ---: |
| 31 original | 4 | 2 | 248 |
| 31 modified | 1 | 2 | 62 |

Each record links a model input, a system template and its scoring target.
Download the full snapshot to use the linked files. The separate `graphs`
configuration lists the 31 source networks. The `controls` configuration
contains 31 names-only and 31 metadata-only inputs with original labels,
plus the same two conditions with anonymous labels. These 124 controls use
the original graphs as scoring targets and supply no numerical samples. Keep filenames, indices, label mappings,
edit records and scoring targets out of the model context.

## Coverage

The [bnlearn reference networks](https://www.bnlearn.com/bnrepository/) span
5 to 1,041 variables, with 24 categorical, four Gaussian and three conditional
Gaussian systems. The samples are simulated. Known targets describe the
generating graphs and do not establish causal relationships in real populations.

**Every graph has 500 observational samples and 32 interventional samples
per target.** The index records these counts as N and M. For a graph with d
variables, the full table contains 500 + 32d samples. The scoring target is
the full directed graph. The default benchmark is independent of model context limits.

## Observational and interventional subsets

The `single_regime` configuration indexes 124 inputs across the 31 original
graphs and both label conditions. Observational-only uses (500, 0).
Interventional-only uses (0, 32). Each entry points to a full-budget
`source_packet` and records the budget to apply. Use the companion package to
select the samples and adapt the `base_template` to the available evidence.

```python
prompt = suite.prompt(row["graph"], labels=row["labels"], world=row["world"],
                      N=row["N"], M=row["M"], encoding=row["encoding"])
```

All settings use prefixes of the same frozen samples. The dataset stores
no extra copies of the tables. Additional budgets and encodings are available
through the same API. The target is the full original graph in both settings.

The snapshot indexes 558 inputs across its three evaluation configurations:
310 full-budget table inputs, 124 no-sample controls, and 124 single-regime inputs.

## Simulation models

The `models/` directory contains the 31 parameterized source networks and
their provenance. The companion library can use them to draw fresh data at
user-specified budgets and seeds. For a modified graph it applies the
recorded edit and uses the same intervention assignments and random streams
as the original graph for a given seed. The frozen paired tables use the
sampling procedure described below. Keep the mechanism files, edit records
and targets outside the model prompt.

## Paired graph edits

For each graph, we replace one parent on 10% of the edges, rounded up.
The replacement has the same type and, for categorical variables, the same
number of states. Each substitution preserves acyclicity and the edge count.
A categorical replacement uses the old parent's state indices. A continuous
replacement is rescaled to the old parent's location and scale using the
source observation means and standard deviations.

We resample the edited children and their descendants in topological order
using the source mechanisms with these parent substitutions. Each intervention
retains the original assignment to its target. Other variables outside the
affected subgraph retain their original samples. The 31 modified graphs are
a release extension. The paper's separate five-graph study uses fresh mechanisms,
three draws per graph and its own prompt.

## Label conditions

Anonymous inputs replace variable names with IDs such as `V0001` in column
order and state labels with IDs such as `S001` in state order. The same
mapping applies to intervention targets, metadata and scoring edges in both
graphs. Sample values, column order, types and cardinalities stay fixed.

## Files

| Path | Contents |
| --- | --- |
| `data/controls.jsonl` | Names-only and metadata-only controls with matching templates and targets |
| `data/single_regime.jsonl` | Observational-only and interventional-only budgets with source tables and targets |
| `data/instances.jsonl` | Table inputs with graph, world, labels, encoding, budgets, token counts and relative file paths |
| `modified/` | Edited tables and targets with original labels |
| `anonymous/` | Anonymous controls, tables and targets for the original graphs |
| `anonymous/modified/` | Anonymous tables and targets for the modified graphs |
| `edits/` and `mappings/` | Evaluator-only edit seeds, substitutions, mechanism hashes and variable mappings |
| `names/<graph>.json` | Ordered variable names alone |
| `tables/raw/<graph>.json` | Full-budget samples with metadata at source precision |
| `tables/packed/<graph>.json` | One fixed-width digit string per sample |
| `tables/histogram/<graph>.json` | Sorted packed samples and multiplicities within each regime |
| `tables/dictionary/<graph>.json` | Codes for consecutive blocks of up to four variables |
| `metadata/<graph>.json` | Matched control with empty sample arrays |
| `prompts/*.txt` | System messages for the two conditions |
| `conditions/<graph>.json` | Template keys, paper inference settings, source network, simulation seed and available regime seeds |
| `targets/<graph>.json` | Node IDs and directed edges in parent-to-child order |
| `paper/tables/` and `paper/metadata/` | Archived model inputs for manuscript reproduction |
| `paper/results.jsonl` and `paper/references/` | Paper budgets, scores and three GPT-6-Astra table predictions per graph with validity flags |
| `simulation/` | Five topology specifications and the separate paired-study system prompt |
| `SHA256SUMS` | Integrity checks for the snapshot |

For example, load `tables/raw/asia.json`. Each row follows the order in `nodes`.
The array `data` holds observational samples. Each key in `interventions`
identifies the randomized variable for a separate set of full-system samples.
Categorical codes index the corresponding state list from zero. Continuous
measurements retain the precision of the source arrays. Use the frozen
packets for exact inputs. Source seeds identify the parent draws and are
insufficient on their own to regenerate the 31 original parameterizations.
The index name `mehra-original` maps to the source identifier `mehra-complete`.

## Encoding and token counts

For each original graph, all four table representations contain the same observations and interventions.
Packed rows and block dictionaries preserve sample order. Histograms preserve
the multiset of rows separately for observations and for each intervention target.
Repeated rows appear as `[string,count]` and singletons as strings. To decode a
continuous field, add the stored column minimum to its integer code, then divide
by ten raised to the stored number of decimal places. The release retains
source precision, so token counts can differ from the paper's rounded inputs.

The instance `tokens` field and the graph index `*_tokens` columns count the system and user message text separately with
the o200k_base tokenizer and sum the counts. The counts exclude response
schemas, provider framing and output tokens. Check model limits before sending
full tables. Even compressed inputs can exceed a model's context window.

## Evaluation

Use the companion CausalMix package to construct prompts, fit HC-BIC and score
predictions. The paper adjusts sample counts separately for each model and
graph. The archived GPT-6 prompts in `paper/tables/` and `paper/metadata/`
use the displayed precision. The GPT-6 models use (500, 32) on 21 graphs.
The open-weight models use that budget on eight or twelve graphs each.

The `references/` folder contains a ten-case HC-BIC submission and its
scores on frozen Lite inputs. In the [paired paper archive](https://huggingface.co/datasets/chenyuen0103/causalmixv1/tree/8838730b9708278ec9b8f879d80504f05b375e86),
`paper/model_scores.jsonl` contains 217 records (seven models × 31 graphs).
Each lists the table budget (`N`, `M`), precision, and three-response means.
`metadata_directed_f1` and `directed_f1` are fractions with invalid outputs
scored as zero. `metadata_valid` and `valid` count valid responses. `shd`
is the mean structural Hamming distance with tables. Run `paper-results`
to aggregate these fields. Older archives with missing scores marked CTX
need to be refreshed before running that command or rebuilding the site.

Anonymous controls preserve column order, types and cardinalities.
Seven Gaussian or mixed systems retain observational summary statistics
in metadata even when observational sample arrays are empty. Use skeleton
F1 alongside directed F1 when observations leave directions ambiguous.

All reference F1 values are fractions. Invalid responses are
represented by empty edge lists with `valid=false` and receive zero F1.
A valid empty graph has `valid=true`. The GIES score is null outside the
21-graph fixed-budget comparison. The snapshot excludes raw provider responses,
model reasoning, credentials and original measured datasets.

Variable labels may reveal familiar relationships. Use the companion paired
simulator to vary labels and graph structure under controlled conditions.
The five-graph study uses fresh mechanisms and a different system message.
Its metadata scores should be interpreted within that study.
