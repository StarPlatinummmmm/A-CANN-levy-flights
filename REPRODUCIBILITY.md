# Reproduction guide

Run the [quick start](README.md) from the repository root. For the versions used in the Python 3.13 CPU run, install [the pinned dependencies](requirements-lock.txt) with `python -m pip install -r requirements-lock.txt`. CPU execution uses BrainPy and JAX. A GPU is optional. The command `python reproduce.py all` runs the three numerical experiments, generates figures and checks the outputs. Each experiment writes its own files under `results/`. Rendered PDFs, PNGs and the GIF go to `outputs/`. The tracked [validation tables](validation/README.md) and [examples](examples/) stay fixed.

`python reproduce.py check` tests the periodic seam, explicit recurrent sums, the Euler update, cell crossings, the lag estimator and the first-revisit rule. `python reproduce.py validate` checks complete seed sets, finite paths, trace-derived quantiles, recall order and the projected regime and efficiency trends. The [figure guide](COVERAGE.md) links each panel to its simulation.

## Spatial trajectories

Decode each coordinate from the argument of the rate-weighted circular mean on that axis. The smaller of the two resultant lengths measures concentration. Unwrap coordinates before subsampling or computing displacements. The field uses one step per τᵥ and the memory network uses one step per model time unit. The quantile ratio compares the 99th percentile with the median at the same sampling interval.

## Retrieval events

At each time step, a periodic nearest-neighbour query identifies the closest stored centre within 0.0785 rad. A continuous stay counts once. Leaving the radius and returning to the same centre counts as a repeat. The starting cue counts as item one.

* `memory-*.npz` stores the full trajectory, centres and concentration. The `events` array ends before the first repeated entry. The `discoveries` array records the first hit of each item over the entire run.
* `returns.csv` and `returns-local.csv` use 32 additional cues per layout. Simulation advances in 128-step chunks and the log ends at the first repeat. The terminal entry is flagged. Only consecutive successful recalls within the same trial contribute to the interval distribution.
* `basins.csv` records deterministic endpoints with adaptation and both noise sources off.

Figure 4f uses log-spaced bins rounded to distinct integer edges, with density equal to the count divided by the sample size and bin width. The controls plate partitions each sequence of intervals into four consecutive groups of similar size. Averages across trials give each trial equal weight.

## Optional reference extraction

Use the [proceedings PDF](https://proceedings.neurips.cc/paper_files/paper/2021/file/8c249675aea6c3cbd91661bbae767ff1-Paper.pdf) to regenerate the two small reference tables. The extraction depends on the page 8 vector coordinates.

```bash
python -m pip install PyMuPDF
python reference/digitize.py paper.pdf
```
