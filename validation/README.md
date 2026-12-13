# Numerical checks

The CPU run used Python 3.13, CANNs 1.5.0, canns-lib 0.12.0, BrainPy 2.9.0 and JAX 0.12.1. Six unit tests passed. The [metrics](metrics.json) summarize [72 walker groups](reduced.csv), [eight field runs](field.csv) and [nine recall runs](recall.csv). The units and estimators are in [Parameters](../PARAMETERS.md).

The projected lag exponent falls from 6.234 to 1.280 as μ drops from 0.95 to 0.05 at γ = 0.6. At γ = 0.9 the best sampled search score is 3.938 cells per radian. See [coverage](../COVERAGE.md) for the nonlinear field and memory results.

## Recall sampling

The check recomputes entries directly from the saved toroidal paths. Sampling each noisy trace at four intervals gives the following counts before the first repeat.

| Steps between samples | Seed 31 | Seed 32 | Seed 33 |
|---|---:|---:|---:|
| 1 | 10 | 7 | 6 |
| 5 | 10 | 6 | 6 |
| 20 (τ) | 10 | 6 | 5 |
| 50 (τᵥ) | 8 | 5 | 5 |

The first repeat occurs early across these intervals. The simulation uses the first row for the main recall analysis.
