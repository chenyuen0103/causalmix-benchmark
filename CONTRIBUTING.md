# Contributing to CausalMix

For a bug report, give the package and dataset revisions, case ID, minimal
reproduction and expected outcome. Remove secrets and private model responses.

For a code change, add a regression test, run
`python -m unittest discover -s tests` from the repository root and describe
which existing results could change. Keep scoring targets and mappings out
of model inputs. Propose benchmark changes as versioned extensions so that
published case IDs remain reproducible.

For new graphs, include a source citation, rights holder, redistribution
terms, sample-generation method and tests for targets and interventions.
Submit only material you are authorized to contribute under the applicable
[project terms](TERMS.md). Flag third-party dependencies and preserve notices.

## Add a graph

Run [the synthetic quickstart](examples/quickstart.py) to see how a local
graph goes from mechanism to score.

1. Choose a graph ID and declare the columns, types, and states. In the
   example, `toy_chain` has three binary variables and replaces
   `y → z` with `x → z` in its modified version.
2. Define the generating mechanism. The root `x` is a fair coin. Each child
   copies its parent with 95% probability. The simulator generates 500
   observational rows and 32 rows per intervention target with seed 42.
   An intervention draws the target uniformly from its two states and leaves
   the other mechanisms unchanged.
3. Write the graph and case indices. `write_fixture()` links the mechanism,
   edit, and scoring targets by graph ID. Its two case IDs are
   `toy_chain/original/original/tables/combined/raw` and
   `toy_chain/modified/original/tables/combined/raw`.
4. Pass the sampled packet to your estimator and save its prediction with
   the case ID and replicate index. The example passes only samples and
   variable metadata to `predict()`. The evaluator reads the target locally.

To try the same estimator on the released Lite data, download the matching
Lite snapshot and replace the synthetic case loop with:

```python
suite = CausalMix.from_pretrained("../causalmix-lite")
for case in suite.cases(lite=True, labels="original", arm="tables",
                        regime="combined", encoding="raw"):
    packet = suite.load(case.graph, world=case.world)
    prediction = predict(packet)
    # Save case.id, replicate=1, and prediction, as in the quickstart.
```

See the [tutorial](TUTORIAL.md) for scoring the saved predictions and the
[data guide](DATASET.md) for the full release layout.
