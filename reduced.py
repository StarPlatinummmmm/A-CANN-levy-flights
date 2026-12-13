"""Independent numerical check of Dong et al. (NeurIPS 2021), Eqs. (14)–(18)."""

import csv
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import digamma

RADIUS = np.pi / 10  # Fig. 3, SI Table 1
GROUPS = 6
WALKERS_PER_GROUP = 24
BURN = 80
DURATION = 512


def simulate(mu, gamma, seed, dt):
    """Integrate independent 2D walks in units of tau_v, sampling every tau_v."""
    n = GROUPS * WALKERS_PER_GROUP
    s = np.zeros((n, 2))
    z = np.zeros_like(s)
    delta = np.zeros((DURATION, n, 2))
    sep = np.zeros_like(delta)
    prev = z.copy()
    # Each group has a distinct RNG; coordinate components share adaptation
    # gain noise but have independent additive position-mode noise (SI Eq. 28).
    rngs = [np.random.default_rng(child) for child in seed.spawn(GROUPS)]
    substeps = round(1 / dt)
    sigma_s = np.sqrt(2) * RADIUS * gamma  # Eq. (16), sigma_U = 0
    for t in range(-BURN, DURATION):
        normals = np.concatenate(
            [g.standard_normal((substeps, WALKERS_PER_GROUP, 3)) for g in rngs], axis=1
        )
        for noise in normals:
            z += (1 - mu) * s * dt
            s += (
                -mu * dt - gamma * np.sqrt(dt) * noise[:, :1]
            ) * s + sigma_s * np.sqrt(dt) * noise[:, 1:]
        if t >= 0:
            delta[t], sep[t] = z - prev, s
        prev[:] = z
    return delta, sep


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


def efficiency(delta):
    """Newly traversed cells per unit distance on the unbounded plane."""
    scores = []
    for walk in delta.transpose(1, 0, 2):
        points = np.vstack((np.zeros(2), walk.cumsum(axis=0))) / RADIUS + 0.5
        crossed = crossed_cells(points[:-1], points[1:])
        scores.append(
            (len(np.unique(crossed, axis=0)) - 1) / np.linalg.norm(walk, axis=1).sum()
        )
    return np.array(scores).reshape(GROUPS, WALKERS_PER_GROUP).mean(axis=1)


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
        search = efficiency(delta) if gamma == 0.9 else [None] * GROUPS
        for row, score in zip(stats, search):
            row["efficiency"] = score
        rows.extend(stats)
        print(
            mu,
            gamma,
            np.mean([r["fitted_lag_tail_exponent"] for r in stats]),
            search[0],
            flush=True,
        )
        if gamma == 0.6:
            np.savez_compressed(out / f"walks-{mu}.npz", delta=delta)
    with (out / "reduced.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    run()
