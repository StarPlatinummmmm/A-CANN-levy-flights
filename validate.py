"""Check the model outputs separately from the digitized paper series."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from basins import LAYOUTS, MAX_STEPS, STARTS
from experiments import FIELD_SEEDS, MU, PROTOCOLS, displacements
from geometry import minimum_image
from measures import intervals, rank_quartiles, step_ratio
from measures import read as table
from network import ITEMS, PERIOD, detect_recalls


def require(ok, name):
    if not ok:
        raise ValueError(name)


root = Path("results")


def check_projected():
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
    return lag, ratios, scores


def check_field():
    f = table("field")
    field = {}
    require(len(f) == 2 * len(FIELD_SEEDS) * len(MU), "Field conditions")
    for noise, prefix in (("shared", "field"), ("local", "independent")):
        for m in MU:
            block = f[(f["noise"] == noise) & (f["mu"] == m)]
            require(sorted(block["seed"]) == list(FIELD_SEEDS), "Field seeds")
            pooled = []
            for row in block:
                with np.load(root / f"{prefix}-{m}-{row['seed']}.npz") as run:
                    z = run["path"]
                require(z.shape == (401, 2) and np.isfinite(z).all(), "Field trace")
                d = displacements(z)
                np.testing.assert_allclose(
                    np.quantile(d, [0.5, 0.99]), [row["median"], row["q99"]]
                )
                np.testing.assert_allclose(step_ratio(d), row["q99_to_median"])
                require(
                    (d > 10 * np.median(d)).sum() == row["over_10x_median"],
                    "Long steps",
                )
                pooled.extend(d)
            pooled = np.array(pooled)
            field[f"{noise}-{m}"] = dict(
                pooled_q99_over_median=step_ratio(pooled),
                n=len(pooled),
                over_10x_median=int((pooled > 10 * np.median(pooled)).sum()),
            )
    near = (f["noise"] == "shared") & (f["mu"] == 0.05)
    require(
        f["q99_to_median"][near].min() > f["q99_to_median"][~near].max(),
        "Intermittent field motion across seeds",
    )

    return field


def check_memory():
    r = table("recall")
    require(len(r) == sum(len(v[-1]) for v in PROTOCOLS.values()), "Memory conditions")
    counts = {}
    growth = []
    filtered = []
    centres = {}
    for name, (_, _, stratified, seeds) in PROTOCOLS.items():
        block = r[r["condition"] == name]
        require(sorted(block["seed"]) == list(seeds), "Memory seeds")
        counts[name] = block["before_repeat"].tolist()
        for row in block:
            seed = row["seed"]
            with np.load(root / f"memory-{name}-{seed}.npz") as rec:
                path = rec["path"]
                items = rec["items"]
                require(
                    path.shape == (MAX_STEPS, 2) and np.isfinite(path).all(),
                    "Memory trace",
                )
                require(len(np.unique(items, axis=0)) == ITEMS, "Distinct patterns")
                if stratified:
                    np.testing.assert_array_equal(
                        items, centres.setdefault(seed, items)
                    )
                signal = rec["concentration"]
                require(
                    signal.shape == (MAX_STEPS,) and np.all(signal > 0.5),
                    "Bump concentration",
                )
                np.testing.assert_allclose(
                    signal.min(), [row["min_concentration"], rec["min_concentration"]]
                )
                distance, nearest = cKDTree(items, boxsize=PERIOD).query(path)
                hits, n, repeat = detect_recalls(nearest, distance)
                np.testing.assert_array_equal(hits, rec["discoveries"])
                np.testing.assert_array_equal(hits[:n], rec["events"])
                require(
                    n == row["before_repeat"]
                    and len(hits) == row["distinct"] == rec["distinct"]
                    and repeat == rec["repeated"] == row["repeat"],
                    "Recall counts",
                )
                d = displacements(np.unwrap(path, axis=0))
                np.testing.assert_allclose(step_ratio(d), row["q99_to_median"])
                if name == "shared":
                    growth.append(rank_quartiles(rec["discoveries"][:, 0]))
                    filtered.append(
                        step_ratio(d[np.minimum(signal[:-1], signal[1:]) > 0.9])
                    )
    require(
        min(filtered) > max(r["q99_to_median"][r["condition"] == "local"]),
        "Long steps in concentrated bumps",
    )
    return counts, filtered, growth


def check_returns():
    returns = {}
    pairs = []
    for stem in ("returns", "returns-local"):
        lengths = []
        gaps = []
        cues = set()
        correlations = []
        quartiles = []
        for trial, g in intervals(table(stem)):
            cue = trial["cue"][0]
            layout = trial["layout"][0]
            require(
                layout in LAYOUTS
                and (layout, cue) not in cues
                and np.all(trial["cue"] == cue)
                and np.all(trial["layout"] == layout),
                "Trial identity",
            )
            cues.add((layout, cue))
            ids = trial["item"]
            require(
                ids[0] == cue
                and trial["step"][0] == 0
                and np.all(np.diff(trial["step"]) > 0),
                "Trial chronology",
            )
            np.testing.assert_array_equal(trial["rank"], np.arange(1, len(ids) + 1))
            require(
                not trial["repeat"][:-1].any()
                and trial["repeat"][-1]
                and ids[-1] in ids[:-1]
                and len(set(ids[:-1])) == len(ids) - 1,
                "First return",
            )
            lengths.append(len(ids) - 1)
            gaps.extend(g)
            if len(ids) - 1 >= 30:
                quartiles.append(rank_quartiles(trial["step"][:-1]))
                correlations.append(float(spearmanr(np.arange(len(g)), g).statistic))
        require(
            all(sum(i == layout for i, _ in cues) == STARTS for layout in LAYOUTS),
            "Trial count",
        )
        pairs.append(cues)
        returns[stem] = dict(
            trials=len(lengths),
            items_min_median_max=np.percentile(lengths, [0, 50, 100]).tolist(),
            intervals=len(gaps),
            gap_median_q99_max=np.percentile(gaps, [50, 99, 100]).tolist(),
            mean_gap_quartiles_at_least_30=np.mean(quartiles, axis=0).tolist()
            if quartiles
            else None,
            trials_at_least_30=len(correlations),
            median_rank_correlation=float(np.median(correlations))
            if correlations
            else None,
        )
    require(pairs[0] == pairs[1], "Matched starting cues")
    require(
        returns["returns"]["items_min_median_max"][1]
        > returns["returns-local"]["items_min_median_max"][1],
        "Recall across starting cues",
    )
    require(
        returns["returns"]["gap_median_q99_max"][1]
        > (np.log(100) / np.log(2)) * returns["returns"]["gap_median_q99_max"][0],
        "Upper quantile exceeds an exponential matched at the median",
    )
    return returns


def check_basins():
    b = table("basins")
    require(
        len(b) == 4 * len(LAYOUTS) and b["last_300_steps_drift"].max() < 0.001,
        "Settled fixed points",
    )
    separations = []
    for layout in LAYOUTS:
        block = b[b["layout"] == layout]
        np.testing.assert_array_equal(block["offset_sites"], [0, 1, 0, 1])
        np.testing.assert_array_equal(block["cue"], [0, 0, ITEMS // 2, ITEMS // 2])
        xy = np.column_stack([block["x"], block["y"]])
        require(
            np.linalg.norm(minimum_image(xy[0] - xy[2])) > 0.1, "Distinct fixed points"
        )
        separations.extend(
            np.linalg.norm(minimum_image(xy[::2] - xy[1::2]), axis=1).tolist()
        )
    return separations


def report():
    lag, ratios, scores = check_projected()
    field = check_field()
    counts, filtered, growth = check_memory()
    returns = check_returns()
    separations = check_basins()
    x, y = np.loadtxt("reference/intervals.csv", delimiter=",", skiprows=1).T
    alpha = float(-1 - np.polyfit(x, y, 1)[0])
    require(len(x) == 19 and abs(alpha - 0.73) < 0.01, "Reference extraction")
    stats = dict(
        projected_lag_index=lag,
        projected_q99_over_median=ratios,
        efficiency=scores,
        field=field,
        first_revisit_counts=counts,
        first_return_trials=returns,
        steady_state_separation=separations,
        concentrated_steps_q99_over_median=filtered,
        full_run_first_hit_mean_gaps_by_quartile=np.mean(growth, axis=0).tolist(),
        digitized_figure4f_alpha=alpha,
    )
    text = json.dumps(stats, indent=2, allow_nan=False)
    print(text)
    (root / "metrics.json").write_text(text + "\n")
