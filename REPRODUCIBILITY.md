# Reproduction guide

Run the [quick start](README.md) from the repository root. CPU execution uses BrainPy and JAX. A GPU is optional. The command `python reproduce.py all` runs the three numerical experiments, generates figures and checks the outputs. Each experiment writes its own files under `results/`. Rendered PDFs, PNGs and the GIF go to `outputs/`. The tracked [validation tables](validation/README.md) and [examples](examples/) stay fixed.

`python reproduce.py check` tests the periodic seam, explicit recurrent sums, the Euler update, cell crossings, the lag estimator and the first-revisit rule. `python reproduce.py validate` checks complete seed sets, finite paths, trace-derived quantiles, recall order and the projected regime and efficiency trends. The full-field tail and the recall exponent are evaluated separately in [coverage](COVERAGE.md).

For each memory trace, periodic nearest-neighbour lookup identifies the closest stored item within the detection radius. Occupancy lasting multiple steps produces one entry. A second entry into an earlier item terminates the recall sequence. The stored path continues for measuring spatial motion.

## Optional reference extraction

Use the [proceedings PDF](https://proceedings.neurips.cc/paper_files/paper/2021/file/8c249675aea6c3cbd91661bbae767ff1-Paper.pdf) to regenerate the two small reference tables. The extraction depends on the page 8 vector coordinates.

```bash
python -m pip install PyMuPDF
python reference/digitize.py paper.pdf
```
