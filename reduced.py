"""Independent numerical check of Dong et al. (NeurIPS 2021), Eqs. (14)–(18)."""

import csv
from pathlib import Path

import brainpy.math as bm
import numpy as np
from canns.models.basic._base import BasicModel
from scipy.optimize import brentq
from scipy.special import digamma

RADIUS = np.pi / 10  # Fig. 3, SI Table 1
GROUPS = 6
WALKERS_PER_GROUP = 24
BURN = 80
DURATION = 512


SEARCH_MU = (-0.4, -0.2, -0.1, -0.05, 0.0, 0.01, 0.05, 0.1, 0.2, 0.405, 0.6, 0.95)
SEARCH_GAMMA = 0.9


class ProjectedBump(BasicModel):
    """CANNs model of the two position and two lag coordinates in Eqs. 14–16."""

    def __init__(self, mu, gamma, dt):
        super().__init__()
        self.mu, self.gamma, self.dt = mu, gamma, dt
        self.lag = bm.Variable(bm.zeros((GROUPS * WALKERS_PER_GROUP, 2)))

    def update(self, noise):
        s = self.lag.value
        dt = self.dt
        strength = self.gamma * np.sqrt(dt)
        # Shared gain noise and two independent additive components.
        self.lag.value = (
            s
            + (-self.mu * dt - strength * noise[:, :1]) * s
            + (np.sqrt(2) * RADIUS * strength * noise[:, 1:])
        )
        return (1 - self.mu) * s * dt, self.lag.value


def simulate(mu, gamma, seed, dt):
    """Integrate the projected SDE and sample once per adaptation time constant."""
    model = ProjectedBump(mu, gamma, dt)
    substeps = round(1 / dt)
    normals = np.concatenate(
        [
            np.random.default_rng(child).standard_normal(
                ((BURN + DURATION) * substeps, WALKERS_PER_GROUP, 3)
            )
            for child in seed.spawn(GROUPS)
        ],
        axis=1,
    )
    increments, lag = bm.for_loop(model.update, bm.asarray(normals))
    n = GROUPS * WALKERS_PER_GROUP
    delta = np.asarray(increments, dtype=float).reshape(-1, substeps, n, 2).sum(axis=1)
    return delta[BURN:], np.asarray(lag)[substeps - 1 :: substeps][BURN:]


def estimate_df(separation):
    # Eq. (16) gives a Student family: q(x) ∝ (1+x²)^[-(nu+1)/2].
    # x = γs/σ_s; here σ_U = 0 makes σ_s = √2 a γ.
    x = separation / (np.sqrt(2) * RADIUS)
    mean_log = np.log1p(x * x).mean()
    return brentq(
        lambda nu: digamma((nu + 1) / 2) - digamma(nu / 2) - mean_log, 0.01, 1000
    )


def summarize(mu, gamma, delta, sep):
    out = []
    for group in range(GROUPS):
        walkers = slice(group * WALKERS_PER_GROUP, (group + 1) * WALKERS_PER_GROUP)
        length = np.linalg.norm(delta[:, walkers], axis=2).ravel()
        median, q99 = np.quantile(length, [0.5, 0.99])
        # Fixed upper 1% order-statistic estimator; for the finite-variance
        # regime this estimates a tail slope, not a stable-law index.
        cutoff = np.quantile(length, 0.99)
        tail = length[length > cutoff]
        hill = 1 / np.log(tail / cutoff).mean()
        out.append(
            dict(
                mu=mu,
                gamma=gamma,
                group=group,
                walks=WALKERS_PER_GROUP,
                theory_tail_exponent=1 + 2 * mu / gamma**2,
                fitted_lag_tail_exponent=estimate_df(sep[:, walkers]),
                step_hill_top_1pct=hill,
                median_step=median,
                q99_step=q99,
                q99_to_median=q99 / median,
            )
        )
    return out


def crossed_cells(start, end):
    """Enumerate all grid cells entered by a polyline via its lattice crossings."""
    displacement = end - start
    cells = [np.floor(start[0:1]).astype(np.int64)]
    for axis in (0, 1):
        first = np.floor(start[:, axis]).astype(np.int64)
        last = np.floor(end[:, axis]).astype(np.int64)
        count = np.abs(last - first)
        steps = np.repeat(np.arange(len(start)), count)
        if not len(steps):
            continue
        sign = np.sign(last[steps] - first[steps])
        local_index = np.arange(len(steps)) - np.repeat(np.cumsum(count) - count, count)
        reached = first[steps] + sign * (1 + local_index)
        boundary = reached + (sign < 0)
        t = (boundary - start[steps, axis]) / displacement[steps, axis]
        locations = np.floor(start[steps] + t[:, None] * displacement[steps]).astype(
            np.int64
        )
        locations[:, axis] = reached
        cells.append(locations)
    return np.concatenate(cells)


def search_score(path):
    """Unique cells per radian on the periodic field, excluding the starting cell."""
    points = (path - path[0]) / RADIUS + 0.5
    visited = crossed_cells(points[:-1], points[1:]) % round(2 * np.pi / RADIUS)
    length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
    cells = len(np.unique(visited, axis=0)) - 1
    return cells, length, cells / length if length else 0.0


def search(out):
    # Use the same nonlinear field across zero. The stationary lag law only
    # describes the positive side and has no saturating wave speed.
    from experiments import FIELD_SEEDS
    from network import field

    with (out / "search.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("mu", "gamma", "seed", "cells", "length", "efficiency"))
        for mu in SEARCH_MU:
            for seed in FIELD_SEEDS:
                path = field(mu, seed, gamma=SEARCH_GAMMA)
                np.savez_compressed(out / f"search-{mu}-{seed}.npz", path=path)
                score = search_score(path)
                writer.writerow((mu, SEARCH_GAMMA, seed, *score))
                print("Search", mu, seed, score, flush=True)
                f.flush()


def run():
    out = Path("results")
    out.mkdir(exist_ok=True)
    conditions = (
        [(0.95, 0.6), (0.05, 0.6)]
        + [(mu, 0.9) for mu in (0.01, 0.05, 0.2, 0.405, 0.6, 0.95)]
        + [(0.1, g) for g in (0.3, 0.45, 0.6, 0.9)]
    )
    rows = []
    seeds = np.random.SeedSequence(2021).spawn(len(conditions))
    for (mu, gamma), seed in zip(conditions, seeds):
        delta, sep = simulate(mu, gamma, seed, 0.025)
        stats = summarize(mu, gamma, delta, sep)
        rows.extend(stats)
        print(
            mu,
            gamma,
            np.mean([r["fitted_lag_tail_exponent"] for r in stats]),
            flush=True,
        )
        if gamma == 0.6:
            np.savez_compressed(out / f"walks-{mu}.npz", delta=delta)
    with (out / "reduced.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    # The movie uses a more mobile Brownian condition with the same random streams.
    delta, _ = simulate(0.25, 0.6, np.random.SeedSequence(2021).spawn(1)[0], 0.025)
    np.savez_compressed(out / "walks-0.25.npz", delta=delta)
    search(out)


if __name__ == "__main__":
    run()
