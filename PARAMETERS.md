# Model and numerical parameters

## Projected bump motion

[Equations 14–18](https://proceedings.neurips.cc/paper_files/paper/2021/file/8c249675aea6c3cbd91661bbae767ff1-Paper.pdf) describe the centre z and the lag s of adaptation behind it. In units of τᵥ, with external noise set to zero, [reduced.py](reduced.py) integrates

$$ dz = (1-\mu)s\,dt, \qquad ds = -\mu s\,dt - \gamma s\,dW_0 + \sqrt{2}a\gamma\,d\mathbf{W}. $$

Both axes share the scalar adaptation fluctuation. The two components of the additive fluctuation are independent. The Euler–Maruyama step is 0.025. Sampling once per τᵥ follows 80 burn-in intervals and lasts 512 intervals. SeedSequence(2021) generates independent streams for each condition and six groups of 24 walkers each.

The CANNs `ProjectedBump` class integrates the projected coordinates with BrainPy. The lag fit matches the sample mean of log(1 + s²/(2a²)) to its stationary expectation. Figure 3 reports the effective index min(2, ν), where ν is the fitted lag exponent. The separate Hill estimate uses the largest 1% of radial steps. The example path ranks at the median of the largest step per walker.

### Search across the travelling-wave boundary

Figure 3e measures search in the nonlinear CANNs field at γ = 0.9. The stationary lag fit in panels d and f applies on the positive side of the boundary. To include sustained motion, the search uses the same nonlinear dynamics on both sides. We run the four field seeds at μ = −0.4, −0.2, −0.1, −0.05, 0, 0.01, 0.05, 0.1, 0.2, 0.405, 0.6 and 0.95. After 50 τᵥ of equilibration we sample 400 displacements at intervals of τᵥ.

Each path starts at the centre of a grid cell. We count every distinct cell of width a crossed by a straight segment between sampled positions, excluding the starting cell. Cell indices wrap on the 20 × 20 torus. The denominator is the total unwrapped path length in radians. Revisits therefore add distance without adding new cells. Error bars show the standard error over four seeds in e and the standard deviation across six groups in d and f.

The [animation](examples/walks.gif) uses μ = 0.25 for the Brownian path to make its motion visible on the shared axes. It reuses the random streams and selection rule of the μ = 0.95 benchmark. Both animation panels use γ = 0.6, with the Brownian–Lévy boundary at μ = γ²/2 = 0.18. Figure 3 and the benchmark statistics retain the original conditions.

## Two-dimensional networks

| Quantity | Continuous field | Discrete Hebbian memory |
|---|---|---|
| Lattice | 64 × 64, quadrature density 4096/π² | 120 × 120, 1,600 stored patterns |
| Period and width | 2π, a = π/10 | 2π, a = π/10 |
| τ, τᵥ, integration step | 1, 100, 0.5 | 10, 25, 1 |
| J₀ and inhibition k | 1, 0.05 | 10, 0.05 |
| Adaptation | m = (1 − μ)τ/τᵥ, γ = 0.6 (field) or 0.9 (search) | m = 0.56, σₘ = 6.4 |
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

### Adaptation and recall controls

The primary recall experiment uses the Table 2 values of m = 0.56 and σₘ = 6.4. For comparison, τ/τᵥ = 0.40 gives the onset of motion in the continuous model. The discrete connectivity breaks translation symmetry, so this ratio serves as a scale for a gain scan. The scan tests m = 0.40, 0.48, 0.56 and 0.64 using the same 16 cues and noise streams per layout, with all other parameters and the stopping rule held fixed. The 48 paired trials at 0.56 are repeated runs of a subset of the primary trials. Validation checks that their event lists match exactly.

Two further experiments extend the scan below the continuous reference in steps of 0.08. They use m = 0.32 and m = 0.24, the latter at the same distance from 0.40 as the primary gain of 0.56. Each uses the same 288 cue indices as the primary experiment. A separate 288-trial control retains m = 0.56 and samples memory sites uniformly without stratification.
