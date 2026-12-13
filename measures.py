"""Statistics for sampled displacements and first-return trials."""

from pathlib import Path

import numpy as np


def read(stem):
    return np.genfromtxt(
        Path("results") / (stem + ".csv"),
        delimiter=",",
        names=True,
        dtype=None,
        encoding="utf8",
    )


def step_ratio(steps):
    median, q99 = np.quantile(steps, [0.5, 0.99])
    return float(q99 / median)


def intervals(records):
    """Separate trials and exclude the terminating repeat and all between-trial gaps."""
    starts = np.flatnonzero(records["rank"] == 1)
    for trial in np.split(records, starts[1:]):
        yield trial, np.diff(trial["step"][~trial["repeat"]])


def density(gaps):
    """Logarithmic bins with integer boundaries and density per model time unit."""
    edges = np.unique(np.rint(np.geomspace(1, gaps.max() + 1, 18)))
    n, _ = np.histogram(gaps, bins=edges)
    x = (edges[:-1] + edges[1:]) / 2
    valid = n > 0
    return x[valid], (n / np.diff(edges) / len(gaps))[valid]


def rank_quartiles(t):
    return [np.mean(part) for part in np.array_split(np.diff(t), 4)]
