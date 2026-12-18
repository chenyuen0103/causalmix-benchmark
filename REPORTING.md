# Report a CausalMix result

Use the [frozen dataset](https://huggingface.co/datasets/chenyuen0103/causalmixv1)
and the [tutorial](TUTORIAL.md). Access to the dataset is required to run
these tracks. You can explore the [interactive reference results](https://huggingface.co/spaces/chenyuen0103/causalmix)
without downloading any inputs.

## Choose a track

Every named track below uses 500 observations and 32 interventions per variable.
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

Lite contains 90 cases. The five-case Lite track isolates one condition.
For efficiency comparisons report input and output tokens, tokenizer, cost
and runtime on identical graph sets alongside each encoding's score.
Report adaptation with obsolete-edge retention, unchanged recall, spurious
edge count, validity and directed F1. Predicting every possible edge would
maximize recall while producing an unusable graph.

## Generate and score predictions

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
The evaluator counts these cases separately from invalid outputs. Record missing attempts separately.
The evaluator reports a track score only when every scheduled attempt has
a prediction, a recorded invalid response, or an explicit CTX status. It
rejects duplicate case and replicate pairs. Average
replicates within graph and weight graphs equally. The evaluator's `leaderboard.value` field contains the track score in
percent. Detailed condition scores are fractions.

## Report the result in your paper, model card, or repository

Use this template for the primary track.

> CausalMix-v1 `full`, dataset revision [revision], evaluator revision
> [revision]. Original labels and raw JSON tables at 500 observations and
> 32 interventions per target on 31 graphs. Method/model [name and pinned
> revision], inference settings [settings], tools or starting graph
> [details], [one deterministic run or three independent responses per
> graph on the same frozen draw]. Directed F1 [score]%, [processed]/31
> graphs, [CTX] graphs exceeded context, [valid]/[generated] format-valid
> responses, acyclicity [value]. [Evaluation command and run artifacts.]

Include context and output limits, reasoning or sampling settings, and the
model or method revision actually used. Link to `results.json`, the scoring
command, and predictions when redistribution permits. Keep method variants
that use other prompts, fresh simulator draws, or reduced budgets under
explicitly named protocols.

### Read coverage and validity from the evaluator

For the `full` track, use `leaderboard.graphs_processed` out of
`leaderboard.graphs_total`. Processed graphs include generated invalid
responses and exclude `context_exceeded_cases`. With the replicate count
passed to the evaluator:

- Generated responses = `attempts − context_exceeded_cases × replicates`.
- Format-valid generated responses = generated responses − `invalid`.
  Divide by generated responses for the validity rate. Report the rate
  as unavailable if all prompts overflow.
- Acyclicity is `conditions[leaderboard.condition].acyclic`. The evaluator
  averages over format-valid responses within each graph and then weights
  graphs with valid responses equally. Cyclic predictions can be
  format-valid. A null acyclicity value means no valid predictions.

Label archived paper scores with their actual budgets and displayed
precision. The website's author-run fixed-budget comparison excludes
reduced-budget scores and uses zero where overflow is documented.
