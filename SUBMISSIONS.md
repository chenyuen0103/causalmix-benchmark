# Submit a CausalMix result

Use the [frozen dataset](https://huggingface.co/datasets/chenyuen0103/causalmixv1)
and the [tutorial](TUTORIAL.md). Access to the dataset is required to run
these tracks. You can explore the [interactive reference leaderboard](https://huggingface.co/spaces/chenyuen0103/causalmix)
without downloading any inputs.

## Choose a track

Every case uses 500 observations and 32 interventions per variable.
The commands select the cases within the indicated Hub configuration.
The primary track is `full`. It averages directed F1 over 31 original graphs
with original labels and raw tables. Keep the input budget fixed. A prompt
exceeding the available context scores zero. Report graphs processed out of 31
and valid outputs among generated responses separately.

| Task ID | Cases | Inputs | Score (%) |
|---|---:|---|---|
| lite | 5 | Original raw tables from Lite | Directed F1 |
| full | 31 | Original raw tables | Directed F1 |
| anonymous | 31 | Anonymous raw tables | Directed F1 |
| adaptation | 62 | Original and modified graphs, original labels | Introduced-edge recall on modified graphs |
| packed | 31 | Packed rows | Directed F1 |
| histogram | 31 | Compact histograms | Directed F1 |
| dictionary | 31 | Block dictionaries | Directed F1 |

Lite contains 90 cases. The five-case leaderboard track isolates one condition.
For efficiency comparisons report input and output tokens, tokenizer, cost
and runtime on identical graph sets alongside each encoding's score.
Report adaptation with obsolete-edge retention, unchanged recall, spurious
edge count, validity and directed F1. Predicting every possible edge would
maximize recall while producing an unusable graph.

## Generate and score a submission

```bash
DATA=../causalmixv1
python -m causalmix.evaluate "$DATA" --track full > cases.jsonl
# Run your method on the listed IDs using the tutorial's prediction format.
python -m causalmix.evaluate "$DATA" predictions.jsonl --track full --replicates 3 > results.json
```

In Python, use `from causalmix.tracks import select` and iterate over
`select(suite, "full")` as shown in the tutorial.
Produce one JSON object per case and replicate with `case_id`, `replicate`
(1-based) and `prediction`. Send only the prompt messages and response schema
to the model. For adaptation, use independent conversations and pair runs by
graph and replicate. Keep targets, file paths, mappings, edits and other
predictions out of inputs. Disclose any tools or external data.

Use three independent responses for stochastic systems or one run for a
deterministic estimator. A captured malformed response scores zero F1.
Use JSON null for an unparseable response. If the complete prompt plus
reserved output exceeds context, record `"status": "CTX", "prediction": null`
with the case ID and each scheduled replicate. Report the tokenizer, prompt
length and reserved output for each overflow. Do not substitute fewer samples.
The evaluator counts these cases separately from invalid outputs. Leave
unrelated missing attempts unsubmitted and report them separately.
Partial coverage is welcome as a diagnostic but ineligible for a track score.
The evaluator requires every attempt and rejects duplicate IDs. Average
replicates within graph and weight graphs equally. The leaderboard field
contains the score in percent. Detailed condition scores are fractions.

## Share a result

Open a pull request against the **main** branch of
[chenyuen0103/causalmix-benchmark](https://github.com/chenyuen0103/causalmix-benchmark/tree/main)
with a proposed `results/<method>/<track>/` folder. Include the aggregate
results.json, a reproducible evaluation command, dataset and code commit IDs,
model/version, date, method class, settings, context and output limits,
tool use, replicate count and coverage. Provide a permitted reproduction
path for prediction verification. Do not publish private inputs, restricted
predictions, credentials or hidden reasoning. Maintainers review results
before updating the curated page. Archived paper scores have separate
budgets and precision and do not qualify as fresh v1 submissions.

Once the Hub registers the benchmark, model authors can also follow the
[Hub evaluation results specification](https://huggingface.co/docs/hub/en/eval-results).
Use dataset ID `chenyuen0103/causalmixv1`, the exact task ID and percentage
value in the evaluator's leaderboard field, the dataset revision and a public
source link. A local score alone does not grant a Hub verification badge.
