# Model and numerical parameters

## Projected bump motion

[Equations 14–18](https://proceedings.neurips.cc/paper_files/paper/2021/file/8c249675aea6c3cbd91661bbae767ff1-Paper.pdf) describe the centre z and the lag s of adaptation behind it. In units of τᵥ, with external noise set to zero, [reduced.py](reduced.py) integrates

$$ dz = (1-\mu)s\,dt, \qquad ds = -\mu s\,dt - \gamma s\,dW_0 + \sqrt{2}a\gamma\,d\mathbf{W}. $$

Both axes share the scalar adaptation fluctuation. The two components of the additive fluctuation are independent. The Euler–Maruyama step is 0.025. Sampling once per τᵥ follows 80 burn-in intervals and lasts 512 intervals. SeedSequence(2021) generates independent streams for each condition and six groups of 24 walkers each.

The lag fit matches the sample mean of log(1 + s²/(2a²)) to its stationary expectation. Figure 3 reports the effective index min(2, ν), where ν is the fitted lag exponent. The separate Hill estimate uses the largest 1% of radial steps. A search counts distinct cells of width a intersected by the piecewise linear path in the plane, excluding its starting cell, per unit path length. The example path ranks at the median of the largest step per walker.

## Neural fields

| Quantity | Continuous field | Hebbian memory |
|---|---|---|
| Periodic lattice | 64 × 64, quadrature density 4096/π² | 120 × 120, 1,600 centres without replacement |
| Period and width | 2π, a = π/10 | 2π, a = π/10 |
| τ, τᵥ, integration step | 1, 100, 0.5 | 10, 25, 0.5 |
| J₀ and inhibition k | 1, 0.05 | 10, 0.05 |
| Adaptation | m = (1 − μ)τ/τᵥ, γ = 0.6 | (m, σₘ) = (0, 0), (0.56, 0), (0.56, 6.4) |
| Sampling | 50 τᵥ burn-in, 400 τᵥ recorded | 13,441 samples, detection radius 0.0785 rad |
| Seeds | 33–36 | 31–33, paired layouts and noise |

[Supplementary Tables 1–2](https://proceedings.neurips.cc/paper_files/paper/2021/file/8c249675aea6c3cbd91661bbae767ff1-Supplemental.pdf) give the physical parameters. Lattice quadrature, time steps, initial states, random streams and sampling windows specify this implementation.

[SpatialField](network.py) integrates the rate and current with CANN2D_SFA. Adaptation receives the pre-update drive. The continuous field uses a Gaussian kernel, with spatial white noise scaled by 1/Δx and slow-time amplitude σₘ√(Δt/τᵥ), where σₘ = 2√π a m γ. Position is the circular mean of the population rate on each axis. Unwrapping precedes temporal subsampling.

The memory recurrence applies two circular convolutions around a binary mask of pattern centres. Each pattern G is proportional to exp(−d²/a²) and sums to one. The operator is J₀ G diag(mask) Gᵀ divided by Δx² times the mask mean. Independent Gaussian increments scale as 0.01√Δt/τ for U and σₘ U√Δt/τᵥ for V. A Gaussian drive of height 100 starts at the first stored item. The initial adaptation is mU.
