"""Run paired seeds and retain trajectories and first-visit event times."""

import csv
from pathlib import Path

import numpy as np

from network import CONDITIONS, field, recall

OUT = Path("results")


def run(task):
    OUT.mkdir(exist_ok=True)
    rows = []
    if task == "field":
        for mu in (0.95, 0.05):
            for seed in range(33, 37):
                path = field(mu, seed)
                steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
                np.savez_compressed(OUT / f"field-{mu}-{seed}.npz", path=path)
                rows.append(
                    dict(
                        mu=mu,
                        seed=seed,
                        median=np.median(steps),
                        q99=np.quantile(steps, 0.99),
                    )
                )
                print(rows[-1], flush=True)
    else:
        for i, label in enumerate(CONDITIONS):
            for seed in (31, 32, 33):
                result = recall(label, seed)
                np.savez_compressed(OUT / f"recall-{i}-{seed}.npz", **result)
                rows.append(
                    dict(
                        condition=label,
                        seed=seed,
                        before_repeat=len(result["events"]),
                        repeat=result["repeated"],
                        distinct=result["distinct"],
                    )
                )
                print(rows[-1], flush=True)
    with (OUT / f"{task}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
