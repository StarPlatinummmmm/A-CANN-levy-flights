# Model and numerical parameters

## Projected bump motion

[Equations 14–18](https://proceedings.neurips.cc/paper_files/paper/2021/file/8c249675aea6c3cbd91661bbae767ff1-Paper.pdf) describe the centre z and the lag s of adaptation behind it. In units of τᵥ, with external noise set to zero, [reduced.py](reduced.py) integrates

$$ dz = (1-\mu)s\,dt, \qquad ds = -\mu s\,dt - \gamma s\,dW_0 + \sqrt{2}a\gamma\,d\mathbf{W}. $$

Both axes share the scalar adaptation fluctuation. The two components of the additive fluctuation are independent. The Euler–Maruyama step is 0.025. Sampling once per τᵥ follows 80 burn-in intervals and lasts 512 intervals. SeedSequence(2021) generates independent streams for each condition and six groups of 24 walkers each.

The lag fit matches the sample mean of log(1 + s²/(2a²)) to its stationary expectation. Figure 3 reports the effective index min(2, ν), where ν is the fitted lag exponent. The separate Hill estimate uses the largest 1% of radial steps. A search counts distinct cells of width a intersected by the piecewise linear path in the plane, excluding its starting cell, per unit path length. The example path ranks at the median of the largest step per walker.

The [animation](examples/walks.gif) uses μ = 0.25 for the Brownian path to make its motion visible on the shared axes. It reuses the random streams and selection rule of the μ = 0.95 benchmark. Both animation panels use γ = 0.6, with the Brownian–Lévy boundary at μ = γ²/2 = 0.18. Figure 3 and the benchmark statistics retain the original conditions.

## Two-dimensional networks

| Quantity | Continuous field | Discrete Hebbian memory |
|---|---|---|
| Lattice | 64 × 64, quadrature density 4096/π² | 120 × 120, 1,600 stored patterns |
| Period and width | 2π, a = π/10 | 2π, a = π/10 |
| τ, τᵥ, integration step | 1, 100, 0.5 | 10, 25, 1 |
| J₀ and inhibition k | 1, 0.05 | 10, 0.05 |
| Adaptation | m = (1 − μ)τ/τᵥ, γ = 0.6 | m = 0.56, σₘ = 6.4 |
| Sampling | 50 τᵥ burn-in, 400 increments of τᵥ | 13,441 samples, detection radius 0.0785 rad |
| Seeds | 33–36 | 31–36 for shared and local noise, 31–33 for controls |

[Supplementary Tables 1–2](https://proceedings.neurips.cc/paper_files/paper/2021/file/8c249675aea6c3cbd91661bbae767ff1-Supplemental.pdf) give the network parameters. The following choices specify this reconstruction.

[SpatialField](network.py) uses CANN2D_SFA to evaluate rates, integrate the current U and decay adaptation V. The feedback increment uses the incoming U. The initial current is a Gaussian of width √2 a and height 10 in the continuous field or 100 in the memory network. Initially V = mU. Both networks receive independent Gaussian current increments of standard deviation 0.01√Δt/τ per neuron.

### Adaptation fluctuations

The shared condition applies one standard normal sample to the whole sheet at each step, motivated by the fluctuating amplitude mode in Eqs. 11–15. The local condition draws a separate sample at each neuron. Both use the same marginal variance at each site. Spatial coherence is a modelling choice tested by this comparison.

In the continuous network we use the slow time scale for adaptation noise. The stochastic increment in V is σₘ U √(Δt/τᵥ) ξ, with σₘ = 2√π a m γ. In the discrete network it is σₘ U √Δt ξ/τᵥ, with the strength from Table 2. The control labelled SFA sets σₘ = 0. Fixed sets both m and σₘ to zero.

### Discrete connectivity

The memory layer uses the sum of outer products of translated Gaussian patterns. Each pattern G is proportional to exp(−d²/a²) with unit lattice sum. Two circular convolutions apply the recurrent operator

$$ W = \frac{J_0}{\Delta x^2\,\overline M} G\,\mathrm{diag}(M)\,G^\top. $$

M marks the stored centres. The primary layout places one centre uniformly within each 3 × 3 patch, followed by a random translation of the torus. The Random control samples 1,600 sites uniformly without replacement across the whole lattice. This comparison tests how spatial clustering affects recall. Both layouts break translation symmetry.

The [fixed-point probes](basins.py) remove adaptation and input noise, start at centres 0 and 800 with offsets of zero or one lattice site, and measure drift over the last 300 of 6,000 steps. These tests sample the basins of the recurrent operator. Nearby stored patterns may share a basin.
