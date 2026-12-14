# Reproduction guide

Run the [quick start](README.md) from the repository root. For the versions used in the Python 3.13 CPU run, install [the pinned dependencies](requirements-lock.txt) with `python -m pip install -r requirements-lock.txt`. CPU execution uses BrainPy and JAX. A GPU is optional. The command `python reproduce.py all` runs the three numerical experiments, generates figures and checks the outputs. Each experiment writes its own files under `results/`. Rendered PDFs, PNGs and the GIF go to `outputs/`. Successful validation copies the CSV files and metrics to [validation](validation/README.md). To update [examples](examples/) after checking the rendered plates, run `cp outputs/*.pdf outputs/walks.gif examples/`. Set `ACANN_WORKERS=3` to run the three independent experiments in parallel on a multicore CPU. The default is one worker.

`python reproduce.py check` tests the periodic seam, explicit recurrent sums, the Euler update, cell crossings, the lag estimator and the first-revisit rule. `python reproduce.py validate` checks complete seed sets, finite paths, trace-derived quantiles, recall order, the projected regimes, search counts on both sides of the boundary and the paired gain controls. The [figure guide](COVERAGE.md) links each panel to its simulation.

## Spatial trajectories

Decode each coordinate from the argument of the rate-weighted circular mean on that axis. The smaller of the two resultant lengths measures concentration. Unwrap coordinates before subsampling or computing displacements. The field uses one step per τᵥ and the memory network uses one step per model time unit. The quantile ratio compares the 99th percentile with the median at the same sampling interval.

## Retrieval events

At each time step, a periodic nearest-neighbour query identifies the closest stored centre within 0.0785 rad. A continuous stay counts once. Leaving the radius and returning to the same centre counts as a repeat. The starting cue counts as item one.

* `memory-*.npz` stores the full trajectory, centres and concentration. The `events` array ends before the first repeated entry. The `discoveries` array records the first hit of each item over the entire run.
* `returns.csv` and `returns-local.csv` use 96 distinct cues per layout and separate noise streams for each restart. Simulation advances in 128-step chunks and the log ends at the first repeat. The terminal entry is flagged. Only consecutive successful recalls within the same trial contribute to the interval distribution.
* `returns-random.csv` uses a uniform sample of 1,600 sites without replacement. `returns-low.csv` and `returns-mirror.csv` use the primary stratified layout at m = 0.32 and 0.24 respectively. Each control uses the same 288 layout–cue index pairs as the primary experiment. Changing the layout changes the physical locations of those cues.
* `basins.csv` records deterministic endpoints with adaptation and both noise sources off.
* `gain-scan.csv` repeats a matched subset at four adaptation strengths. The controls plate partitions each sequence of intervals into four consecutive groups of similar size. Averages across trials give each trial equal weight.

## Estimating the recall-interval exponent

Both estimators use the complete first-repeat log in `results/returns.csv`. The unit of analysis is the interval between successive successful recalls within one trial. Figure 4f pools these intervals. We fit the same inclusive decade, 10–100 model time units, with both estimators.

1. **Log-density regression.** Divide [10, 101) into ten bins using rounded logarithmic edges. An integer k occupies [k − 0.5, k + 0.5). Plot each bin at the geometric midpoint of its outer cell boundaries. Density is the bin count divided by the total number of intervals and bin width. Regress log density on log midpoint with equal weights for occupied bins. The fitted slope is −(1 + α). Counts outside this window enter the density normalization only.
2. **Discrete likelihood.** Use every integer interval k in the window with probability proportional to k raised to −(1 + α), normalized by summing over integers from 10 through 100. Solve for the α that matches the observed mean log interval. Report the maximum absolute difference between fitted and empirical conditional CDFs.
3. **Uncertainty.** Resample trials with replacement within each layout 1,000 times using seed 2021. Percentile intervals condition on these three layouts and preserve dependencies within each trial. The 5–50 and 20–200 windows test how the slopes vary with scale.

The [metrics](validation/metrics.json) report the two estimates under `simulated_figure4f`. The plotted line uses that same regression. The [gain scan](validation/gain-scan.csv) and published data are separate comparisons.

## Optional reference extraction

Use the [proceedings PDF](https://proceedings.neurips.cc/paper_files/paper/2021/file/8c249675aea6c3cbd91661bbae767ff1-Paper.pdf) to regenerate the two small reference tables. The extraction depends on the page 8 vector coordinates.

```bash
python -m pip install PyMuPDF
python reference/digitize.py paper.pdf
```
