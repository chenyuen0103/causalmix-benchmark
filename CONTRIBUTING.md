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
