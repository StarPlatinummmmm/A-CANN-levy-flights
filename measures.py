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


def rank_quartiles(t):
    return [np.mean(part) for part in np.array_split(np.diff(t), 4)]


# Integer durations in model time units. The two other decades test sensitivity.
FIT_WINDOW = (10, 100)
WINDOWS = ((5, 50), FIT_WINDOW, (20, 200))


def gap_bins(window=FIT_WINDOW):
    """Half-open integer bins, including both endpoints of the fit window."""
    low, high = window
    return np.unique(np.rint(np.geomspace(low, high + 1, 11)).astype(int))


def binned_density(gaps, edges):
    """Each integer k represents a cell spanning k ± 0.5 time units."""
    counts = np.histogram(gaps[gaps < edges[-1]], bins=edges)[0]
    x = np.sqrt((edges[:-1] - 0.5) * (edges[1:] - 0.5))
    return x, counts / (len(gaps) * np.diff(edges))


def discrete_alpha(sample, window=FIT_WINDOW):
    """Conditional MLE of p(k) proportional to k^(-1-alpha) on a finite support."""
    from scipy.optimize import brentq
    from scipy.special import softmax

    low, high = window
    k = np.arange(low, high + 1)
    log_k = np.log(k)
    mean_log = np.log(sample).mean()

    def score(alpha):
        return softmax(-(1 + alpha) * log_k) @ log_k - mean_log

    return brentq(score, -100, 100)


def fit_gaps(gaps, window=FIT_WINDOW):
    """Fit a single decade with no reference data or terminal repeats."""
    from scipy.special import softmax

    low, high = window
    gaps = np.asarray(gaps)
    if gaps.ndim != 1 or np.any(gaps < 1) or not np.issubdtype(gaps.dtype, np.integer):
        raise ValueError("Intervals must be positive integers")
    tail = gaps[(gaps >= low) & (gaps <= high)]
    if np.unique(tail).size < 3:
        raise ValueError("Too few distinct intervals for a tail fit")
    x, y = binned_density(gaps, gap_bins(window))
    keep = y > 0
    if keep.sum() < 3:
        raise ValueError("Too few occupied bins")
    slope, intercept = np.polyfit(np.log(x[keep]), np.log(y[keep]), 1)
    mle = discrete_alpha(tail, window)
    k = np.arange(low, high + 1)
    expected = softmax(-(1 + mle) * np.log(k))
    empirical = np.bincount(tail - low, minlength=len(k)) / len(tail)
    return dict(
        window=[low, high],
        n=len(tail),
        occupied_bins=int(keep.sum()),
        alpha_sim=float(-1 - slope),
        slope=float(slope),
        log_intercept=float(intercept),
        alpha_discrete_mle=float(mle),
        max_cdf_difference=float(np.max(np.abs(np.cumsum(empirical - expected)))),
    )
