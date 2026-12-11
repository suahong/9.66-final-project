# Main results figures

These six focused figures replace the earlier dense five-figure layout.

| Figure | Content |
| --- | --- |
| [1 — Homogeneous vs. mixed bags](figure_1_homogeneous_vs_mixed.svg) | Probability of drawing the observed object again after 6 context bags, by object set and bag structure. |
| [2 — Divergence from ground-truth distributions](figure_2_divergence_from_true_predictions.svg) | Mean Jensen–Shannon divergence from the ground-truth distributions across 7 conditions. |
| [3 — Baseline preferences](figure_3_baseline_preferences.svg) | Actual predicted probabilities of toothpaste vs. eraser and blue vs. green marble at 0 context bags. |
| [4 — Semantic and statistical conflict](figure_4_semantic_statistical_conflict.svg) | Toothpaste-minus-eraser probability at each evidence level, under aligned and conflicting statistical evidence. |
| [5 — Matched semantic learning](figure_5_matched_semantic_learning.svg) | Paired-object preference at each evidence level for identical numerical AB evidence with associated and neutral objects. |
| [6 — Human–model correspondence](figure_6_human_model_correspondence.svg) | Mean divergence from human judgments over 12 shared trials. |

## Reproduce

Run from the repository root with Node.js 18+ (no additional packages):

```sh
node analyze_results.js
node plot_results.js
```

The analysis script writes [analysis_metrics.csv](analysis_metrics.csv), and the plotting script writes the 6 SVG figures. The metrics CSV preserves all calculated values (including metrics not shown in the revised plots), with its original analysis-group identifiers in the `figure` column. These identifiers are not the revised figure numbers. Values are in probability units unless they measure JSD (bits); multiply probability differences by 100 to obtain percentage points.

## Analysis and interpretation

- **Humans:** 15 participants, 12 trials each. All 180 responses retained under the inclusive 80–120% sum-normalization rule. Human point estimates are participant means.
- **LLMs:** 44 trials and 6 answer mappings per model. Average forced-choice probabilities in canonical object order (already remapped by the experiment code). These need not be calibrated event probabilities.
- **Bayesian models:** Two deterministic hierarchical reference learners with different hypothesis spaces, each receiving the same observations as the LLMs.
- **Ground-truth distributions:** Assume a fresh independent test bag sampled from the data-generating mixture of bag types. After drawing A, the predictive probability of object j is E[theta_A theta_j] / E[theta_A]. AB = (0.415, 0.415, 0.17), AC = (0.415, 0.17, 0.415), mixed = (1/3, 1/3, 1/3), homogeneous = (1, 0, 0). These predictions assume knowledge of the generating structure, even at 0 context bags.
- **Figure 2:** Mean JSD (base-2 logarithms; 0–1 bits) across all 7 conditions at each evidence level. Human means are shown at 0 and 6 only, because those are the only levels covering all 7 conditions. The shared baseline for each object set is repeated across its patterns. Smaller divergence indicates closer agreement with the ground-truth distributions derived from the experimental data-generating process.
- **Figure 3:** The probability of repeating the observed object is omitted to focus on the two alternatives; the displayed probabilities need not sum to 100%.
- **Figure 4:** Preference is the probability of toothpaste minus that of eraser, in percentage points, not a change score. 0 bags is the initial preference conditional on one test draw of a toothbrush. 6 bags is the final preference. Human observations are plotted at 0, 3 and 6 bags without interpolation. The panel titles explicitly identify AB (aligned) and AC (conflicting) co-occurrence overhypotheses. The dark dashed reference lines show the ground-truth preference: +24.5 percentage points for AB (41.5% minus 17%) and −24.5 for AC (17% minus 41.5%). They are fixed data-generating benchmarks, not predictions made by any learner.
- **Figure 5:** Preference is the probability of the paired object minus that of the third object (toothpaste minus eraser or blue minus green). The plotted values are absolute preferences at each evidence level, not changes from baseline. The 0-bag point is the initial preference and the 6-bag point is the final preference. Human points are shown at 0, 3, and 6 bags, with participant-bootstrap confidence intervals. Both panels use the AB co-occurrence overhypothesis and show the same dark dashed ground-truth preference line (+24.5 percentage points). Identical numerical evidence permits a comparison across these two specific object sets without implying a general causal semantic effect.
- **Figure 6:** JSD is calculated between each model distribution and mean human distribution, averaged equally across the 12 matched trials. Lower is closer.
- **Uncertainty:** 2,000 whole-participant bootstrap samples (seed 9662026); 95% pointwise percentile intervals. Figure 6 intervals reflect uncertainty in human means, not model variability. LLM permutations are not independent replicates.
- **Scope:** One fixed stimulus sequence and one object triplet per semantic condition. Conclusions are descriptive; the results cannot establish internal representations or broad generalization. Realized marginal counts are not identical across all statistical structures. No supplementary figures are generated.

All figures use full model names and explicit axes. Horizontal bar charts keep the model names readable. SVGs are vector graphics suitable for scaling in a report.
