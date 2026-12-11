# Results analysis

Five main figures for the project, generated from the checked-in human, counterbalanced LLM, and Bayesian predictions.

## Reproduce

With Node.js 18 or newer (no third-party packages):

```sh
node analyze_results.js
node plot_results.js
```

The first script validates the source data and writes [analysis_metrics.csv](analysis_metrics.csv); the second generates these five scalable vector graphics:

| Figure | Contents |
|---|---|
| [1 — Learning curves](figure_1_learning_curves.svg) | Canonical A/B/C predictions across the seven conditions and six learners. |
| [2 — Overhypothesis acquisition](figure_2_overhypothesis_acquisition.svg) | Divergence from the oracle, and homogeneous-minus-mixed P(A) after six bags. |
| [3 — Baseline preferences](figure_3_baseline_preferences.svg) | B-minus-C preference before context evidence, by semantic condition. |
| [4 — Semantic/statistical conflict](figure_4_semantic_statistical_conflict.svg) | Aligned vs conflicting trajectories and six-bag AB-minus-AC contrast; baseline-adjusted AB preference for the two matched semantic conditions. |
| [5 — Human–model correspondence](figure_5_human_model_correspondence.svg) | Mean JSD to human judgments, condition-level JSD, and MAE of changes from baseline. |

## Analysis conventions

- **Human:** 15 participants, 12 trials per participant, all 180 responses retained using the updated inclusive 80–120% normalization rule. Participant IDs are pseudonyms. The analysis validates the original percentages against normalized probabilities and requires complete participant-level trials.
- **LLMs:** 44 unique trials per model and all six answer mappings (264 rows each). Probabilities are already in canonical object order in the result files; the analysis averages these probabilities across mappings, with no further remapping. These are normalized forced-choice response probabilities, not necessarily calibrated event probabilities.
- **Bayesian:** 44 trial predictions per model; the two models are separate computational reference learners, not ground truth.
- **Oracle:** For each condition, assume a fresh independent test bag drawn from the generating mixture with the design's bag-type proportions (not empirical object counts). With bag composition theta and an observed A draw, the next-draw predictive probability of object j is E[theta_A theta_j] / E[theta_A]. This gives AB = (0.415, 0.415, 0.17), AC = (0.415, 0.17, 0.415), mixed = (1/3, 1/3, 1/3), and homogeneous = (1, 0, 0). The oracle is informed about the generating condition even at zero context, unlike the learners.
- **Figure 1:** Human points are shown only at observed evidence levels. The shared zero-context prediction for each semantic condition is repeated for its corresponding pattern panels.
- **Figure 2A:** Mean JSD across the same seven semantic/statistical conditions at each evidence level. Human points are shown at 0 and 6 only, since other evidence levels do not contain all seven conditions. The 3-bag human observations are shown in Figures 1 and 4. 
- **Figures 2B, 3, 4:** Contrasts are computed on probability units; figures multiply by 100 to display percentage points. Figure 4C uses change in B-minus-C from each semantic condition's own baseline to six bags.
- **Figure 5:** JSD uses base-2 logarithms (bits, bounded between 0 and 1). Overall JSD compares each model to the mean human predictive distribution on the 12 matched trials with equal trial weights. The heatmap averages within each condition; its cells do not all have equal trial counts. Change MAE compares changes from the corresponding zero-context semantic baseline on the 10 nonbaseline matched trials, averaging absolute deviations across all three objects and trials. This metric measures similarity of changes, not recovery of the correct overhypothesis.
- **Uncertainty:** 2,000 whole-participant bootstrap resamples, seed 9662026, pointwise percentile 95% intervals for human means, paired contrasts, and human-dependent model comparison metrics. A single participant resample preserves all of that participant's trial responses. Intervals do not measure stimulus or LLM uncertainty. Heatmap cells show point estimates; their intervals are available in the metrics CSV. No significance tests treat answer permutations or overlapping context prefixes as independent observations.
- **Scope:** One stimulus sequence and one triplet per semantic condition; realized frequencies vary. Thus the comparisons are descriptive evidence consistent with structure learning, not proof of an internal representation or generalization to other stimuli. No supplementary figures are generated and no input files are modified.

The metrics CSV contains unrounded values and confidence limits, in probability units except for JSD (bits). For Figure 5 metrics, the `n_bags` column stores the number of matched trials in the aggregation (rather than a context-bag count). Blank confidence limits indicate a computational estimate without participant sampling uncertainty.
