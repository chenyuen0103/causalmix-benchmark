# CausalMix interactive benchmark

The paper demo follows the six questions in Section 6. The 14 views across six questions use the published aggregates from Tables 2–3, Figures 6–7, the label analysis in §6.3, the
31-graph revision table and Figure 9. RQ1 opens with all seven LLMs and four
data-only methods from the public fixed-budget comparison. The Paper tab
shows the 21-graph Astra–GIES comparison. Update the published values in
page.template when the manuscript changes.

The opening explores model capability, evidence use and adaptation.
Size comparisons use Figure 1's paper budgets. The opening ranks methods
with complete coverage and lists the remaining scores and graph counts
under Partial coverage.
The evidence panel compares each sample condition against metadata alone
using the original-label results in Table 3. Signed differences use unrounded
means. The marker denotes the common baseline, teal shows gains and orange
shows losses. The separate names and metadata comparison is in RQ3
(`#rq3-metadata`). The two studies use different prompt settings.
The Asia diagram illustrates the simulated edit. Open `#rq4-edited` for
the measured results or `#rq4-labels` for the label comparison.
`#rq1-overall` shows the fixed-budget comparison. `#try-edit` opens the
illustrative greenhouse exercise.

Open index.html locally or serve it as a static site. To regenerate it after
installing the package, run `python site/build.py ../causalmixv1 site/index.html`
from the code repository. The generator reads paper/model_scores.jsonl,
paper/results.jsonl and references/hc_bic_lite.json. It exports only aggregate
results. The example uses an original six-variable graph, separate from the
benchmark. All 128 edge selections are scored by the Python evaluator.
The results page presents comparisons compiled by the CausalMix authors from the paper archive and classical reference runs.
Use the [reporting guide](../REPORTING.md) to publish an independent result.

The default view averages directed F1 across 31 original graphs. It assigns
zero to context overflows. Use the [paired archive](https://huggingface.co/datasets/chenyuen0103/causalmixv1/tree/8838730b9708278ec9b8f879d80504f05b375e86).
The builder computes both views from each model’s actual sample counts.
The paper view uses the adjusted scores on all 31 graphs. Only full-budget responses enter the numerator.
Validity uses generated responses only. The overall GIES aggregate uses
multinomial scores for 15 graphs and Gaussian scores elsewhere, following the
paper's size comparison. Lite compares five original graphs. Shared context and
Full budget use the intersections of complete (500, 32) records across seven
LLMs and two commercial LLMs, respectively. Scores come from the paper archive.
GIES uses the paper's final scores. The bundled baselines.json supplies
equal-graph means for HC-BIC, ENCO and TabCausal from the fixed-budget fits.
Ranks use the displayed precision and require complete coverage. Scorable
ENCO fits at the epoch limit count toward the mean. Diverged fits are excluded.
The adaptation view uses only verified modified Lite references. It covers
five pairs out of the 31 in the full adaptation track.

## Interactive Figure 1

Open `index.html#figure1` to compare recovery by graph size. The standalone
`figure1.json` contains graph descriptors, paper budgets and grouped means.
Choose a size group to see methods sorted by mean directed F1. Methods
with partial coverage appear separately. Select a method for its exact
score or expand the graph inventory to inspect individual budgets.
When opened, the inventory loads the selected SVG directly from the
[bnlearn catalog](https://www.bnlearn.com/bnrepository/). Diagrams require
an internet connection. Use + and − to zoom, scroll to pan, and Fit to
reset. The site does not bundle benchmark target files.
The order of the two values for each data-only method is mean F1 (fraction)
and count. LLM entries append the fixed-budget mean and count. Missing
paper means are null. The fixed view assigns zero to context overflows.
ENCO means use completed fits only. Only complete coverage qualifies for bold.

Figure 2 (`#figure2`) uses Asia (categorical), Healthcare (mixed), and
MAGIC-IRRI (continuous). The build verifies variable types and edges
against v1. Two illustrative rows per example show the different value
formats. The first tab compares metadata with and without sample rows
on each full graph. The second uses Asia to illustrate the separate
five-graph study in Table 3. Add observations or interventions, optionally
holding the other sample type fixed. The original-label means in build.py
come from the paper's intervention_scores, with equal weight per graph.
Differences use unrounded scores. The scoring exercise is independent.
