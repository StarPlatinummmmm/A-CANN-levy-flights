"""Check the model outputs separately from the digitized paper series."""

import json
from pathlib import Path

import numpy as np


def require(ok, name):
    if not ok:
        raise ValueError(name)


def report():
    root = Path("results")

    def table(stem):
        return np.genfromtxt(
            root / f"{stem}.csv",
            delimiter=",",
            names=True,
            dtype=None,
            encoding="utf-8",
        )

    d = table("reduced")
    groups = {}
    for m, g in sorted(set(zip(d["mu"], d["gamma"]))):
        block = d[(d["mu"] == m) & (d["gamma"] == g)]
        require(sorted(block["group"]) == list(range(6)), "Six groups per condition")
        groups[m, g] = block
    require(len(groups) == 12, "Incomplete sweep")
    lag = [
        float(groups[m, 0.6]["fitted_lag_tail_exponent"].mean()) for m in (0.95, 0.05)
    ]
    ratios = [float(groups[m, 0.6]["q99_to_median"].mean()) for m in (0.95, 0.05)]
    require(lag[0] > 2 > lag[1] and ratios[1] > ratios[0], "Projected tail transition")
    # Cross-check group summaries against all saved walker increments.
    for m in (0.95, 0.05, 0.1):
        with np.load(root / f"walks-{m}.npz") as walks:
            step = np.linalg.norm(walks["delta"], axis=2)
        require(step.shape == (512, 144) and np.isfinite(step).all(), "Walk shape")
        quantiles = np.quantile(step.reshape(512, 6, 24), [0.5, 0.99], axis=(0, 2))
        np.testing.assert_allclose(
            quantiles[1] / quantiles[0], groups[m, 0.6]["q99_to_median"]
        )
    scores = {
        str(m): float(b["efficiency"].mean())
        for (m, g), b in groups.items()
        if g == 0.9
    }
    require(max(scores, key=scores.get) == "0.01", "Search optimum in tested range")
    f = table("field")
    med = []
    for m in (0.95, 0.05):
        block = f[f["mu"] == m]
        require(sorted(block["seed"]) == list(range(33, 37)), "Missing field seeds")
        for row in block:
            z = np.load(root / f"field-{m}-{row['seed']}.npz")["path"]
            require(z.shape == (401, 2) and np.isfinite(z).all(), "Field trace")
            np.testing.assert_allclose(
                np.quantile(np.linalg.norm(np.diff(z, axis=0), axis=1), [0.5, 0.99]),
                [row["median"], row["q99"]],
            )
        med.append(float(block["median"].mean()))
    require(med[1] > med[0], "Near-threshold mobility")
    r = table("recall")
    counts = {}
    from network import CONDITIONS, PERIOD, detect_recalls
    from scipy.spatial import cKDTree

    sensitivity = {}

    for i, label in enumerate(CONDITIONS):
        block = r[r["condition"] == label]
        require(sorted(block["seed"]) == [31, 32, 33], "Missing recall seeds")
        counts[label] = block["before_repeat"].tolist()
        for row in block:
            rec = np.load(root / f"recall-{i}-{row['seed']}.npz")
            t, ids = rec["events"].T
            distance, nearest = cKDTree(rec["items"], boxsize=PERIOD).query(rec["path"])
            entries, first, repeat = detect_recalls(nearest, distance)
            np.testing.assert_array_equal(entries[:first], rec["events"])
            require(
                len(entries) == row["distinct"] and repeat == row["repeat"],
                "Entry counts",
            )
            if label == "Noisy adaptation":
                for stride in (1, 5, 20, 50):
                    _, n, _ = detect_recalls(nearest[::stride], distance[::stride])
                    sensitivity.setdefault(str(stride), []).append(n)
            require(
                np.isfinite(rec["path"]).all() and np.all(np.diff(t) > 0), "Recall path"
            )
            require(
                0 < len(set(ids)) == len(t) == row["before_repeat"] <= row["distinct"],
                "First revisit",
            )
    x, y = np.loadtxt("reference/intervals.csv", delimiter=",", skiprows=1).T
    alpha = float(-1 - np.polyfit(x, y, 1)[0])
    require(len(x) == 19 and abs(alpha - 0.73) < 0.01, "Reference extraction")
    stats = dict(
        projected_lag_index=lag,
        projected_q99_over_median=ratios,
        efficiency=scores,
        field_median_step=med,
        first_revisit_counts=counts,
        noisy_counts_by_stride=sensitivity,
        digitized_figure4f_alpha=alpha,
    )
    text = json.dumps(stats, indent=2, allow_nan=False)
    print(text)
    (root / "metrics.json").write_text(text + "\n")
