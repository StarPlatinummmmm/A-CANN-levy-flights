"""Check the model outputs separately from the digitized paper series."""

import json
import shutil
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from basins import GAIN_SCAN, LAYOUTS, MAX_STEPS, SCAN_STARTS, STARTS
from experiments import FIELD_SEEDS, MU, PROTOCOLS, displacements
from geometry import minimum_image
from measures import (
    FIT_WINDOW,
    WINDOWS,
    fit_gaps,
    intervals,
    rank_quartiles,
    step_ratio,
)
from measures import read as table
from network import ITEMS, MEMORY_GAIN, PERIOD, detect_recalls
from reduced import SEARCH_GAMMA, SEARCH_MU, search_score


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
    return lag, ratios


def check_search():
    data = table("search")
    require(len(data) == len(SEARCH_MU) * len(FIELD_SEEDS), "Search grid")
    require(np.all(data["gamma"] == SEARCH_GAMMA), "Search gamma")
    scores = {}
    sem = {}
    for mu in SEARCH_MU:
        block = data[data["mu"] == mu]
        require(sorted(block["seed"]) == list(FIELD_SEEDS), "Paired search seeds")
        for row in block:
            with np.load(root / f"search-{mu}-{row['seed']}.npz") as record:
                path = record["path"]
            require(path.shape == (401, 2) and np.isfinite(path).all(), "Search path")
            cells, distance, score = search_score(path)
            require(cells == row["cells"] and distance > 0, "Visited cells")
            np.testing.assert_allclose(
                [distance, score], [row["length"], row["efficiency"]]
            )
        scores[str(mu)] = float(block["efficiency"].mean())
        sem[str(mu)] = float(block["efficiency"].std(ddof=1) / np.sqrt(len(block)))
    require(
        min(SEARCH_MU) < 0 < max(SEARCH_MU) and 0 in SEARCH_MU, "Both sides of onset"
    )
    # Check the gross trend without fixing the location of the sample maximum.
    near = np.mean([score for m, score in scores.items() if 0 < float(m) <= 0.1])
    require(
        near > max(scores[str(min(SEARCH_MU))], scores[str(max(SEARCH_MU))]),
        "Near-boundary search compared with the two extremes",
    )
    return scores, sem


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
                keep = np.minimum(signal[:-1], signal[1:]) > 0.9
                require(
                    row["all_steps"] == len(d)
                    and row["concentrated_steps"] == keep.sum(),
                    "Concentration sample sizes",
                )
                np.testing.assert_allclose(
                    step_ratio(d[keep]), row["concentrated_q99_to_median"]
                )
                if name == "shared":
                    growth.append(rank_quartiles(rec["discoveries"][:, 0]))
                    filtered.append(step_ratio(d[keep]))
    require(
        min(filtered) > max(r["q99_to_median"][r["condition"] == "local"]),
        "Long steps in concentrated bumps",
    )
    return counts, filtered, growth


def check_returns():
    returns = {}
    pairs = []
    for stem in (
        "returns",
        "returns-local",
        "returns-random",
        "returns-low",
        "returns-mirror",
    ):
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
    require(all(cues == pairs[0] for cues in pairs[1:]), "Matched cue indices")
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


def fit_returns(records, replicates=1000):
    """Bootstrap whole trials within layout, retaining bursts and the stopping rule."""
    trials = list(intervals(records))
    gaps = np.concatenate([g for _, g in trials])
    fit = fit_gaps(gaps)
    fit["sensitivity"] = [
        fit_gaps(gaps, window) for window in WINDOWS if window != FIT_WINDOW
    ]
    rng = np.random.default_rng(2021)
    blocks = [
        [g for trial, g in trials if trial["layout"][0] == seed] for seed in LAYOUTS
    ]
    estimates = []
    for _ in range(replicates):
        sample = np.concatenate(
            [
                block[i]
                for block in blocks
                for i in rng.integers(len(block), size=len(block))
            ]
        )
        result = fit_gaps(sample)
        estimates.append([result["alpha_sim"], result["alpha_discrete_mle"]])
    fit["bootstrap_trials_within_layout"] = replicates
    fit["log_density_ci95"], fit["discrete_mle_ci95"] = np.percentile(
        estimates, [2.5, 97.5], axis=0
    ).T.tolist()
    return fit


def check_gain_scan(primary):
    data = table("gain-scan")
    baseline = {(r["layout"][0], r["cue"][0]): r for r, _ in intervals(primary)}
    paired = {}
    for seed in LAYOUTS:
        block = [(k, v) for k, v in baseline.items() if k[0] == seed]
        paired.update(block[:SCAN_STARTS])
    results = {}
    for gain in GAIN_SCAN:
        trials = list(intervals(data[data["gain"] == gain]))
        require(len(trials) == len(paired), "Gain controls")
        for (trial, _), (key, ref) in zip(trials, paired.items()):
            require(
                np.all(trial["layout"] == key[0]) and np.all(trial["cue"] == key[1]),
                "Matched gain control",
            )
            ids = trial["item"]
            require(
                ids[0] == key[1]
                and trial["step"][0] == 0
                and np.all(np.diff(trial["step"]) > 0)
                and trial["repeat"][-1]
                and not trial["repeat"][:-1].any()
                and len(set(ids[:-1])) == len(ids) - 1
                and ids[-1] in ids[:-1],
                "Gain scan first repeat",
            )
            if gain == MEMORY_GAIN:
                for name in primary.dtype.names:
                    np.testing.assert_array_equal(trial[name], ref[name])
        gaps = np.concatenate([g for _, g in trials])
        results[str(gain)] = dict(
            trials=len(trials),
            intervals=len(gaps),
            max_gap=int(gaps.max()),
            **fit_gaps(gaps),
        )
    return results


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
    lag, ratios = check_projected()
    scores, sem = check_search()
    field = check_field()
    counts, filtered, growth = check_memory()
    returns = check_returns()
    records = table("returns")
    fit = fit_returns(records)
    gain_scan = check_gain_scan(records)
    separations = check_basins()
    x, y = np.loadtxt("reference/intervals.csv", delimiter=",", skiprows=1).T
    alpha = float(-1 - np.polyfit(x, y, 1)[0])
    require(len(x) == 19 and abs(alpha - 0.73) < 0.01, "Reference extraction")
    stats = dict(
        projected_lag_index=lag,
        projected_q99_over_median=ratios,
        efficiency=scores,
        efficiency_sem=sem,
        search_max_mu=float(max(scores, key=scores.get)),
        simulated_figure4f=fit,
        random_layout_fit=fit_returns(table("returns-random")),
        lower_gain_fit=fit_returns(table("returns-low")),
        mirror_gain_fit=fit_returns(table("returns-mirror")),
        gain_scan=gain_scan,
        all_steps_q99_over_median=[
            float(row["q99_to_median"])
            for row in table("recall")
            if row["condition"] == "shared"
        ],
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
    tracked = Path("validation")
    tracked.mkdir(exist_ok=True)
    for name in (
        "search",
        "reduced",
        "field",
        "recall",
        "basins",
        "gain-scan",
        "returns",
        "returns-local",
        "returns-low",
        "returns-random",
        "returns-mirror",
    ):
        shutil.copyfile(root / (name + ".csv"), tracked / (name + ".csv"))
    shutil.copyfile(root / "metrics.json", tracked / "metrics.json")
