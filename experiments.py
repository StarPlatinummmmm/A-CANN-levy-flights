"""Paired spatial simulations and measurements for Figures 3 and 4."""

import csv
from pathlib import Path

import numpy as np

from measures import step_ratio
from network import field, recall

OUT = Path("results")
FIELD_SEEDS = range(33, 37)
MEMORY_SEEDS = range(31, 37)
MU = (0.95, 0.05)
# Label, shared adaptation fluctuation, stratified centres, layout seeds.
PROTOCOLS = {
    "shared": ("Noisy adaptation", True, True, MEMORY_SEEDS),
    "local": ("Noisy adaptation", False, True, MEMORY_SEEDS),
    "random": ("Noisy adaptation", True, False, range(31, 34)),
    "adaptation": ("Adaptation", True, True, range(31, 34)),
    "fixed": ("Fixed field", True, True, range(31, 34)),
}


def displacements(z):
    return np.linalg.norm(np.diff(z, axis=0), axis=1)


def summary(task):
    rows = []
    if task == "field":
        for mode in ("field", "independent"):
            for seed in FIELD_SEEDS:
                for mu in MU:
                    with np.load(OUT / f"{mode}-{mu}-{seed}.npz") as f:
                        steps = displacements(f["path"])
                    median, q99 = np.quantile(steps, [0.5, 0.99])
                    rows.append(
                        dict(
                            noise="shared" if mode == "field" else "local",
                            mu=mu,
                            seed=seed,
                            median=median,
                            q99=q99,
                            q99_to_median=q99 / median,
                            over_10x_median=int(np.sum(steps > 10 * median)),
                        )
                    )
    else:
        for name, (_, _, _, seeds) in PROTOCOLS.items():
            for seed in seeds:
                with np.load(OUT / f"memory-{name}-{seed}.npz") as r:
                    d = displacements(np.unwrap(r["path"], axis=0))
                    signal = r["concentration"]
                    keep = np.minimum(signal[:-1], signal[1:]) > 0.9
                    rows.append(
                        dict(
                            condition=name,
                            seed=seed,
                            before_repeat=len(r["events"]),
                            repeat=bool(r["repeated"]),
                            distinct=int(r["distinct"]),
                            q99_to_median=step_ratio(d),
                            all_steps=len(d),
                            concentrated_steps=int(keep.sum()),
                            concentrated_q99_to_median=step_ratio(d[keep]),
                            min_concentration=float(r["min_concentration"]),
                        )
                    )
    with (OUT / f"{task}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run(task):
    OUT.mkdir(exist_ok=True)
    if task == "field":
        for mode in ("field", "independent"):
            for seed in FIELD_SEEDS:
                for mu in MU:
                    print(mode, seed, mu, flush=True)
                    path = field(mu, seed, shared=mode == "field")
                    np.savez_compressed(OUT / f"{mode}-{mu}-{seed}.npz", path=path)
    elif task == "recall":
        import basins

        for name, (condition, shared, stratified, seeds) in PROTOCOLS.items():
            for seed in seeds:
                print(name, seed, flush=True)
                r = recall(condition, seed, shared=shared, stratified=stratified)
                np.savez_compressed(OUT / f"memory-{name}-{seed}.npz", **r)
        basins.run()
        basins.run(shared=False)
        basins.run(stratified=False)
        basins.run(gain=basins.LOW_GAIN)
        basins.run(gain=basins.MIRROR_GAIN)
    else:
        raise ValueError(task)
    summary(task)
