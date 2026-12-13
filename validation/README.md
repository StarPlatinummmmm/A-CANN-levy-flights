# Numerical checks

The CPU run used Python 3.13, CANNs 1.5.0, canns-lib 0.12.0, BrainPy 2.9.0 and JAX 0.12.1. [Metrics](metrics.json) combine the [projected experiment](reduced.csv), [16 field runs](field.csv), [21 memory runs](recall.csv), and paired first-return trials.

## Spatial displacements

The table uses the pooled 99th percentile divided by the median step. Each condition contributes 1,600 steps. A long step here exceeds ten times the pooled median.

| Adaptation noise | μ = 0.95 | μ = 0.05 | Long steps at μ = 0.05 |
|---|---:|---:|---:|
| Shared | 2.56 | 47.00 | 213 |
| Independent per site | 2.56 | 2.20 | 0 |

The [fixed-point probes](basins.csv) settle at distinct locations from two distant cues on each of three layouts. Five of six one-site perturbations return within 0.001 rad of the unperturbed endpoint. One reaches a different basin.

## Memory retrieval

Each condition uses the same 32 cues per layout on three layouts. The final row of each trial records the repeated entry. Counts and intervals exclude that row.

| Adaptation noise | Items before repeat, min / median / max | Intervals | Median interval | 99th percentile |
|---|---:|---:|---:|---:|
| [Shared](returns.csv) | 3 / 20.5 / 102 | 2,438 | 7 | 87.63 |
| [Independent per site](returns-local.csv) | 1 / 5 / 19 | 424 | 27 | 109.62 |

Across the 32 shared-noise trials reaching 30 items, the median within-trial Spearman correlation between rank and interval is −0.016. In the six continuing runs, the mean first-hit intervals by rank quartile are 15.85, 16.97, 21.27 and 27.58.

To test whether large spatial steps reflect a diffuse activity profile, we retain steps with circular concentration above 0.9 on both axes at both endpoints. Across the six shared-noise runs the 99th percentile remains 8.24–9.80 times the median.
