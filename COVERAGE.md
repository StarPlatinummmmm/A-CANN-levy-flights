# Results by experiment

| Target | Simulation | Result |
|---|---|---|
| Fig. 3A–D, F | [Projected dynamics](examples/figure3.pdf) | The Brownian–Lévy boundary is μ = γ²/2. At γ = 0.9 the fitted lag index reaches 2 near μ = 0.405. |
| Fig. 3E | [Full-field search](validation/search.csv) | Search efficiency is highest near the travelling-wave boundary. The largest four-seed mean occurs at μ = −0.05. |
| Fig. 3B–C | [Nonlinear field](examples/field.pdf) | With shared adaptation fluctuations, the pooled 99th percentile divided by the median step rises from 2.56 to 47.00 as μ falls from 0.95 to 0.05. All four seeds show the transition. |
| Fig. 4A–C | [Discrete memory](examples/figure4.pdf) | Hebbian weights store 1,600 patterns. Across six shared-noise runs, the 99th percentile divided by the median is **8.83–11.02 for all steps** and **8.24–9.80 for steps with concentration > 0.9** on both axes at both endpoints. |
| Fig. 4D–F | [First-repeat trials](validation/returns.csv) | The 6,331 successful intervals have a median of 7, a 99th percentile of 84.70 and a maximum of 175 time units. |
| Fig. 4D–E | [Stopping and continued exploration](examples/returns.pdf) | Under first-repeat stopping, intervals show no consistent increase with rank. During continued exploration, the mean time between new discoveries grows from 15.85 in the first quartile to 27.58 in the last. |
| Fig. 4F | [Interval fits and gain controls](examples/intervals.pdf) | Over 10–100 units, log-density regression gives α = 1.205 at m = 0.56, 0.878 at m = 0.32 and 0.845 at m = 0.24. |

## Reading the figures

**Figure 3.** The dashed vertical line in e marks μ = 0. Each of 12 conditions uses the same four seeds and a periodic 20 × 20 search grid. Mean efficiency is 3.439 new cells per radian at μ = 0.01, 3.676 at −0.05, 3.226 at −0.2 and 2.790 at −0.4. The sampled maximum lies slightly on the wave side. For μ ≥ 0.405, all paths stay within the starting cell at this grid resolution. Error bars show the standard error across the four seeds. The [run table](validation/search.csv) lists the individual measurements.

**Full field.** The plate pairs seed 36 across both values of μ. Its near-threshold quantile ratio is the lower median of four seeds. Path colour advances from purple to yellow, with dark and red dots marking the endpoints. Scale bars represent 2 mrad in a and 1 rad in b.

**Figure 4.** The example has the lower median recall count among six layouts (seed 36). Panel a shows stored centres near the cue with a narrow display kernel. Panel b shows the unwrapped path and highlights the prefix through the last successful recall in blue. Panel c pools all unit-time steps from six complete trajectories per noise condition. Panels d and e stop before the first repeat. Panel f pools 288 trials at the Table 2 gain m = 0.56. The solid line is the fit to the simulated density within the labelled window.

**Interval estimates.** The [paper](https://proceedings.neurips.cc/paper_files/paper/2021/file/8c249675aea6c3cbd91661bbae767ff1-Paper.pdf) reports α ≈ 0.73 and a human range of 0.37–0.98. The primary 10–100 estimates of 1.205 by regression and 1.094 by discrete likelihood exceed that range. Both lower-gain controls fall inside it. The [window analysis](validation/README.md) shows that the slope steepens at longer intervals.

**Recall controls.** Grey traces show individual trials or layouts. The coloured curves in c and e show their means. Panel f compares the two adaptation controls, local noise, shared noise on an unstratified layout (Random) and shared noise on a stratified layout (Shared).

## Published reference

The [published staircase](reference/staircase.csv) contains 159 ranks. The 19 [frequency markers](reference/intervals.csv) give α = 0.725 by linear regression in log coordinates. This value is stored separately as `digitized_figure4f_alpha`. All simulated fits and plots use the model outputs in `results/`.
