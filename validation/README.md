# Numerical checks

The CPU run used Python 3.13, CANNs 1.5.0, canns-lib 0.12.0, BrainPy 2.9.0 and JAX 0.12.1. [Metrics](metrics.json) combine the [projected model](reduced.csv), [48 search runs](search.csv), [16 field runs](field.csv), [21 memory runs](recall.csv) and the first-repeat experiments.

## Spatial displacements

Each condition contributes 1,600 displacements. The table reports the pooled 99th percentile divided by the median. A long step exceeds ten times the pooled median.

| Adaptation noise | μ = 0.95 | μ = 0.05 | Long steps at μ = 0.05 |
|---|---:|---:|---:|
| Shared | 2.56 | 47.00 | 213 |
| Independent per site | 2.56 | 2.20 | 0 |

The [fixed-point probes](basins.csv) settle at distinct locations from two distant cues on each of three layouts. Five of six one-site perturbations return within 0.001 rad of the unperturbed endpoint. One reaches a different basin.

## Memory retrieval

Each condition uses 96 distinct cue indices on each of three layouts. Counts include the initial cue and exclude the terminal repeat. The CSV files retain the terminal row with its repeat flag. The random layout changes the physical locations of the stored centres.

| Condition | Items before repeat, min / median / max | Intervals | Median interval | 99th percentile | Maximum |
|---|---:|---:|---:|---:|---:|
| [Shared, m = 0.56](returns.csv) | 1 / 18 / 111 | 6,331 | 7 | 84.70 | 175 |
| [Independent per site](returns-local.csv) | 1 / 4 / 19 | 1,220 | 26 | 106.43 | 163 |
| [Random layout](returns-random.csv) | 2 / 12.5 / 62 | 3,998 | 6 | 62.03 | 440 |
| [Shared, m = 0.32](returns-low.csv) | 1 / 15 / 72 | 4,897 | 8 | 112.04 | 333 |
| [Shared, m = 0.24](returns-mirror.csv) | 1 / 15 / 103 | 5,007 | 8 | 120.00 | 352 |

Among the 74 primary trials reaching 30 items, the median within-trial Spearman correlation between rank and interval is −0.055. In the six continuing runs, mean first-hit intervals by rank quartile are 15.85, 16.97, 21.27 and 27.58.

Across six shared-noise layouts, the 99th percentile of all unit-time steps is 8.83–11.02 times the median. Requiring concentration above 0.9 on both axes at both endpoints gives 8.24–9.80. The [run table](recall.csv) lists both denominators and ratios.

## Recall-interval fits

For the density proportional to k raised to −(1 + α), both estimators use the integers from 10 through 100. Brackets give 95% percentile intervals from 1,000 within-layout resamples of whole trials. These intervals describe sampling variability conditional on the three layouts. See the [fitting procedure](../REPRODUCIBILITY.md#estimating-the-recall-interval-exponent).

| Layout and gain | In window | Log-density α | Discrete MLE α |
|---|---:|---:|---:|
| Stratified, m = 0.56 | 2,385 | 1.205 [1.103, 1.320] | 1.094 [1.018, 1.163] |
| Random, m = 0.56 | 1,133 | 1.456 [1.303, 1.658] | 1.284 [1.186, 1.388] |
| Stratified, m = 0.32 | 2,031 | 0.878 [0.791, 0.971] | 0.843 [0.771, 0.913] |
| Stratified, m = 0.24 | 2,070 | 0.845 [0.760, 0.928] | 0.824 [0.751, 0.891] |

The [paired scan](gain-scan.csv) uses 48 trials per gain. Log-density estimates increase from 1.029 to 1.084, 1.241 and 1.347 at m = 0.40, 0.48, 0.56 and 0.64, respectively. The m = 0.56 subset matches the corresponding primary events exactly.

The primary estimate increases from 0.792 over 5–50 to 1.205 over 10–100 and 1.887 over 20–200. The corresponding discrete estimates are 0.702, 1.094 and 1.414. The [interval plot](../examples/intervals.pdf) shows how the fitted slope steepens across these windows.
