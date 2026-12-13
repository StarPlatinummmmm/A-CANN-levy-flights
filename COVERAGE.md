# Results by experiment

| Target | Simulation | Result |
|---|---|---|
| Fig. 3A–F | [Projected dynamics](examples/figure3.pdf) | The analytical boundary is μ = γ²/2. At γ = 0.9 the fitted lag index crosses 2 near μ = 0.405. Search efficiency peaks at μ = 0.01 in the sampled range. |
| Fig. 3B–C | [Nonlinear field](examples/field.pdf) | With shared adaptation fluctuations, the pooled 99th percentile divided by the median step rises from 2.56 to 47.00 as μ falls from 0.95 to 0.05. All four seeds show the transition. |
| Fig. 4A–C | [Discrete memory](examples/figure4.pdf) | The recurrent matrix sums 1,600 pattern outer products. Local motion alternates with long excursions. The single-step quantile ratio is 8.83–11.02 across six runs. |
| Fig. 4D–F | [First-repeat trials](validation/returns.csv) | Retrieval occurs in bursts. Among 2,438 intervals, the median is 7 and the 99th percentile is 87.63 time units. The empirical distribution has a long upper tail. |
| Fig. 4D–E | [Stopping and continued exploration](examples/returns.pdf) | Under first-repeat stopping, intervals show no consistent increase with rank. During continued exploration, the mean time between new discoveries grows from 15.85 in the first quartile to 27.58 in the last. |

## Reading the figures

The full-field plate pairs seed 36 across both values of μ. Its near-threshold quantile ratio is the lower median of four seeds. Path colour advances from purple to yellow, with dark and red dots marking the endpoints. Panels a and b use different spatial units.

Figure 4 shows the lower median recall count among six layouts (seed 36). Panel a shows stored centres near the cue with a narrow display kernel. Panel b shows the unwrapped path and highlights the prefix through the last successful recall in blue. Panel c pools unit-time steps from six complete trajectories per noise condition. Panels d and e end before the first repeated entry. Panel f pools intervals before stopping across 96 trials.

On the controls plate, grey traces show individual trials or layouts and the coloured curves in c and e show their means. Panel f compares the two adaptation controls, local noise, shared noise on an unstratified layout (Random) and shared noise on a stratified layout (Shared).

## Published reference

The [published staircase](reference/staircase.csv) contains 159 ranks. The 19 [frequency markers](reference/intervals.csv) give α = 0.725 by linear regression in log coordinates. These digitized points enter only the reference check. The simulated density in Figure 4f is empirical. Its curvature and the absence of a consistent rank trend under first-repeat stopping leave the paper’s specific scaling laws unresolved.
