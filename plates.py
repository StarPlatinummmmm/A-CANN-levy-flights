"""Plot the projected model, full neural fields and discrete recall trials."""

from pathlib import Path

import numpy as np

from layout import BLUE, GREEN, INK, RED, finish, movie, plate

ROOT = Path("results")


def walk(mu):
    with np.load(ROOT / f"walks-{mu}.npz") as data:
        return representative_path(data["delta"])


def representative_path(delta):
    # A typical path selected by the median maximum jump across all walkers.
    peaks = np.linalg.norm(delta, axis=2).max(0)
    idx = np.argsort(peaks)[len(peaks) // 2]
    return np.vstack([np.zeros(2), delta[:, idx].cumsum(0)])


def square(ax, path):
    midpoint = (path.min(0) + path.max(0)) / 2
    width = np.ptp(path, axis=0).max() * 0.56
    x, y = midpoint
    ax.set(
        xlim=(x - width, x + width),
        ylim=(y - width, y + width),
        aspect="equal",
        xlabel="x (rad)",
        ylabel="y (rad)",
    )


def phase():
    data = np.genfromtxt(ROOT / "reduced.csv", names=True, delimiter=",")
    fig, axes = plate(rows=2)
    ax = axes[0]
    gamma = np.linspace(0, 1, 120)
    x = gamma**2 / 2
    ax.fill_betweenx(gamma, -0.25, 0, color="#dbe9ea")
    ax.fill_betweenx(gamma, 0, x, color="#f8ddce")
    ax.fill_betweenx(gamma, x, 1, color="#d9eaf5")
    ax.plot(x, gamma, color=RED)
    ax.axvline(0, color=INK, lw=0.8)
    ax.axvline(0.1, color=INK, lw=0.6, ls=":")
    ax.axhline(0.9, color=INK, lw=0.6, ls=":")
    ax.text(-0.14, 0.47, "Travelling", rotation=90, ha="center", va="center")
    ax.text(0.52, 0.36, "Brownian", ha="center")
    ax.text(0.17, 0.77, "Lévy", ha="center")
    ax.set(
        xlim=(-0.25, 1),
        ylim=(0, 1),
        xlabel="Distance to threshold μ",
        ylabel="Noise ratio γ",
        title="Theoretical regimes",
    )
    for a, mu, c in zip(axes[1:3], (0.95, 0.05), (BLUE, RED)):
        p = walk(mu)
        ax.scatter([mu], [0.6], color=c, s=16)
        square(a, p)
        a.plot(*p.T, color=c, lw=0.75)
        a.scatter(*p[[0, -1]].T, c=[INK, c], s=12)
        a.set_title(f"Projected path, μ = {mu}")
    for a, key, xlabel, sub in [
        (axes[3], "mu", "Distance to threshold μ", data[data["gamma"] == 0.9]),
        (axes[4], "mu", "Distance to threshold μ", data[data["gamma"] == 0.9]),
        (axes[5], "gamma", "Noise ratio γ", data[data["mu"] == 0.1]),
    ]:
        xs = np.unique(sub[key])
        search = a is axes[4]
        y = np.array(
            [
                sub[sub[key] == v][
                    "efficiency" if search else "fitted_lag_tail_exponent"
                ]
                for v in xs
            ]
        )
        if not search:
            xx = np.linspace(xs[0], xs[-1], 200)
            theory = 1 + 2 * (xx / 0.9**2 if key == "mu" else 0.1 / xx**2)
            a.plot(xx, np.minimum(2, theory), color=INK, label="Theory")
            y = np.minimum(2, y)
        a.errorbar(
            xs,
            y.mean(1),
            y.std(1, ddof=1),
            fmt="o" if not search else "o-",
            color=GREEN if search else RED,
            capsize=2,
            label="Simulation",
        )
        a.set(
            title="Search at γ = 0.9"
            if search
            else ("Tail index at γ = 0.9" if key == "mu" else "Tail index at μ = 0.1"),
            xlabel=xlabel,
            ylabel="New cells per radian" if search else "Effective index α",
        )
        if not search:
            a.set_ylim(0.9, 2.13)
            a.legend(loc="lower right" if key == "mu" else "lower left")
    finish(fig, "figure3")
    walk_movie()


def walk_movie():
    """Compare projected paths on one scale and one clock."""
    from reduced import simulate

    # Reuse the Brownian benchmark's random streams with a more mobile
    # movie-only condition, still above the boundary mu = gamma**2 / 2.
    mu_b, mu_l, gamma = 0.25, 0.05, 0.6
    seed = np.random.SeedSequence(2021).spawn(1)[0]
    delta, _ = simulate(mu_b, gamma, seed, 0.025)
    brownian, levy = representative_path(delta), walk(mu_l)
    fig, axes = plate(2)
    limit = 100
    ticks = np.linspace(-limit, limit, 5)
    for ax, mu, name in zip(axes, (mu_b, mu_l), ("Brownian regime", "Lévy regime")):
        # Reserve room for three-digit tick labels and the y-axis title.
        box = ax.get_position()
        ax.set_position([box.x0 + 2 / 210, box.y0, box.width - 3 / 210, box.height])
        ax.set(
            xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal",
            xticks=ticks, yticks=ticks, xlabel="x (rad)", ylabel="y (rad)",
            title=f"{name}   ·   μ = {mu}   γ = {gamma}",
        )
        ax.grid(color="#e4ebef", lw=0.5)
        ax.set_axisbelow(True)

    # Keep the inset fixed throughout playback. Its scale accounts for its
    # smaller physical width, so the magnification is measured in pixels/rad.
    left = axes[0]
    fraction, zoom = 0.38, 2.5
    half = limit * fraction / zoom
    center = (brownian.min(0) + brownian.max(0)) / 2
    inset = left.inset_axes([0.03, 0.59, fraction, fraction])
    inset.set(xlim=center[0] + np.array([-half, half]),
              ylim=center[1] + np.array([-half, half]),
              xticks=[], yticks=[], aspect="equal", facecolor="#f5faff")
    inset.spines[:].set(visible=True, color="#80aaca", linewidth=0.7)
    left.indicate_inset_zoom(inset, edgecolor=BLUE, linewidth=0.65)
    left.text(0.57, 0.80, f"{zoom}× zoom", transform=left.transAxes, color=BLUE)
    bar = 10 * zoom / (2 * limit)
    left.plot([0.57, 0.57 + bar], [0.72, 0.72], transform=left.transAxes,
              color=INK, solid_capstyle="butt", lw=1.5)
    left.text(0.73, 0.72, "10 rad", transform=left.transAxes, va="center")

    artists = []
    for ax, p, col in (
        (left, brownian, BLUE), (inset, brownian, BLUE), (axes[1], levy, RED)
    ):
        (line,) = ax.plot([], [], color=col, lw=0.8 if ax is inset else 1.1)
        (dot,) = ax.plot([], [], "o", color=INK, ms=4, zorder=3)
        artists.append((line, dot, p))

    def update(i):
        for line, dot, p in artists:
            n = round((i + 1) * len(p) / 72)
            line.set_data(*p[:n].T)
            dot.set_data(*p[n - 1 : n].T)

    movie(fig, update, "walks")


def survival(ax, d, col, label):
    ax.step(
        np.sort(d),
        np.arange(len(d), 0, -1) / len(d),
        where="pre",
        color=col,
        label=label,
    )
    ax.set(yscale="log", ylabel="Survival probability")


def spatial():
    from matplotlib.collections import LineCollection

    from measures import read

    fig, axes = plate(rows=2)
    data = read("field")
    near = data[(data["mu"] == 0.05) & (data["noise"] == "shared")]
    # Pair the same seed in both regimes, at the lower median near-threshold ratio.
    idx = int(near["seed"][np.argsort(near["q99_to_median"])[1]]) - 33
    for j, (mu, color) in enumerate(((0.95, BLUE), (0.05, RED))):
        paths = np.array(
            [np.load(ROOT / f"field-{mu}-{s}.npz")["path"] for s in range(33, 37)]
        )
        path = paths[idx] * (1000 if j == 0 else 1)
        square(axes[j], path)
        if j == 0:
            axes[j].set(xlabel="x (mrad)", ylabel="y (mrad)")
        segments = LineCollection(
            np.stack([path[:-1], path[1:]], axis=1), cmap="viridis", lw=0.95
        )
        segments.set_array(np.arange(len(path) - 1))
        axes[j].add_collection(segments)
        axes[j].scatter(*path[[0, -1]].T, c=[INK, RED], s=12, zorder=3)
        axes[j].set_title(f"Full field, μ = {mu}")
        steps = np.linalg.norm(np.diff(paths, axis=1), axis=2)
        survival(axes[2], steps.ravel() / np.median(steps), color, f"μ = {mu}")
        a = axes[j + 3]
        a.plot(
            np.arange(1, len(path)),
            steps[idx] / np.median(steps[idx]),
            color=color,
            lw=0.7,
        )
        a.set(
            title=f"Step lengths, μ = {mu}",
            xlabel="Time (τᵥ)",
            ylabel="Step / median",
            yscale="log",
            ylim=(0.01, 300),
            xlim=(0, 400),
        )
    axes[2].set(
        xscale="log",
        xlabel="Step / median",
        title="Pooled steps, four seeds",
        xlim=(0.1, 300),
    )
    axes[2].legend(
        loc="lower left", handlelength=1.1, handletextpad=0.4, borderaxespad=0.1
    )
    for mode, c, symbol in [("shared", RED, "o"), ("local", BLUE, "s")]:
        for k in range(33, 37):
            block = data[(data["noise"] == mode) & (data["seed"] == k)]
            axes[5].plot(
                [0, 1],
                block["q99_to_median"][np.argsort(-block["mu"])],
                symbol + "-",
                mfc="white",
                lw=0.9,
                color=c,
                label=mode.capitalize() if k == 33 else None,
            )
    axes[5].set(
        title="Adaptation noise",
        xlim=(-0.2, 1.2),
        xlabel="Distance to threshold μ",
        ylabel="99th percentile / median",
        yscale="log",
        ylim=(1, 130),
    )
    axes[5].set_xticks([0, 1], ["0.95", "0.05"])
    axes[5].legend(loc="upper left")
    finish(fig, "field")


def memory():
    from measures import density, intervals, rank_quartiles, read

    fig, axes = plate(rows=2)
    runs = [np.load(ROOT / f"memory-shared-{s}.npz") for s in range(31, 37)]
    # Show the lower median prefix length among the six full simulations.
    k = np.argsort([len(r["events"]) for r in runs])[2]
    run = runs[k]
    t = run["events"][:, 0]
    z = np.unwrap(run["path"], axis=0)
    z -= z[0].copy()
    items = run["items"] - run["items"][0]
    a, b, c, d, e, f = axes
    # Display the actual item mask near the initial cue.
    from scipy.ndimage import gaussian_filter

    xy = np.rint(items * 120 / (2 * np.pi)).astype(int) % 120
    mask = np.zeros((120, 120))
    mask[tuple(xy.T)] = 1.0
    patch = np.arange(-15, 16) % 120
    image = gaussian_filter(mask, 0.52, mode="wrap")[np.ix_(patch, patch)]
    extent = 15.5 * np.pi / 60
    a.imshow(
        image.T,
        extent=(-extent, extent, -extent, extent),
        origin="lower",
        cmap="Blues",
        interpolation="bilinear",
    )
    a.scatter([0], [0], facecolors="none", edgecolors=RED, s=56, lw=0.9)
    a.set(
        title="Stored centres near the cue",
        xlabel="x from cue (rad)",
        ylabel="y from cue (rad)",
    )
    square(b, z)
    b.plot(*z.T, color=INK, lw=0.55)
    b.plot(*z[: t[-1] + 1].T, color=BLUE, lw=1.2)
    b.scatter(*z[[0, -1]].T, s=16, color=[RED, GREEN], lw=0, zorder=4)
    b.set(
        title=f"Full path, seed {31 + k}",
        xlabel="x from cue (rad)",
        ylabel="y from cue (rad)",
    )
    for name, color in (("local", BLUE), ("shared", RED)):
        step = []
        for seed in range(31, 37):
            with np.load(ROOT / f"memory-{name}-{seed}.npz") as rec:
                step.extend(
                    np.linalg.norm(
                        np.diff(np.unwrap(rec["path"], axis=0), axis=0), axis=1
                    )
                )
        survival(c, np.array(step) / np.median(step), color, name.capitalize())
    c.set(
        title="Single-step displacements",
        xlabel="Step / median",
        xscale="log",
        xlim=(0.1, 150),
        ylim=(0.0001, 1.3),
    )
    c.legend(loc="lower left")
    rank = np.arange(1, len(t) + 1)
    d.step(t, rank, where="post", color=BLUE)
    d.set(
        title="Before the first repeat",
        xlabel="Model time",
        ylabel="Items recalled",
        xlim=(0, t[-1] * 1.04),
        ylim=(0, len(t) * 1.07),
    )
    e.plot(rank[1:], np.diff(t), color=BLUE, lw=0.9)
    e.set(
        title="Retrieval bursts",
        xlabel="Recall rank",
        ylabel="Interval (time units)",
        ylim=(0, None),
    )
    trials = list(intervals(read("returns")))
    gaps = np.concatenate([g for _, g in trials])
    x, y = density(gaps)
    f.loglog(x, y, "o-", lw=0.9, color=RED)
    f.set(
        title=f"{len(gaps):,} intervals, {len(trials)} trials",
        xlabel="Interval (time units)",
        ylabel="Probability density",
    )
    finish(fig, "figure4")

    fig, (a, b, c, d, e, f) = plate(rows=2)
    for stem, color, label in (
        ("returns-local", BLUE, "Local"),
        ("returns", RED, "Shared"),
    ):
        data = list(intervals(read(stem)))
        counts = np.array([len(trial) - 1 for trial, _ in data])
        a.step(
            np.arange(1, counts.max() + 1),
            [np.mean(counts >= i) for i in range(1, counts.max() + 1)],
            color=color,
            label=label,
        )
        gaps = np.concatenate([g for _, g in data])
        survival(b, gaps / np.median(gaps), color, label)
    a.set(
        title="First-repeat stopping",
        xlabel="Recall rank",
        ylabel="Fraction reaching rank",
        ylim=(0, 1.05),
    )
    a.legend()
    b.set(
        xlabel="Interval / median",
        title="Intervals before stopping",
        xscale="log",
        xlim=(0.1, 30),
    )
    b.legend(loc="lower left")
    for trial, g in trials:
        if len(g) >= 29:
            quartiles = rank_quartiles(trial["step"][:-1])
            c.plot([1, 2, 3, 4], quartiles, color=INK, lw=0.5, alpha=0.2)
    values = np.array(
        [rank_quartiles(trial["step"][:-1]) for trial, g in trials if len(g) >= 29]
    )
    c.plot([1, 2, 3, 4], values.mean(0), "o-", color=RED)
    c.set(
        title=f"Strict recall, {len(values)} trials ≥ 30 items",
        xlabel="Rank quartile",
        ylabel="Mean interval",
        xticks=[1, 2, 3, 4],
        ylim=(0, None),
    )
    for record in runs:
        t = record["discoveries"][:, 0]
        d.step(
            t, np.arange(1, len(t) + 1), color=GREEN, alpha=0.65, lw=0.9, where="post"
        )
        e.plot([1, 2, 3, 4], rank_quartiles(t), color=INK, lw=0.8, alpha=0.35)
    e.plot(
        [1, 2, 3, 4],
        np.mean([rank_quartiles(x["discoveries"][:, 0]) for x in runs], axis=0),
        "o-",
        color=GREEN,
    )
    d.set(
        title="Continuing exploration",
        xlabel="Model time",
        ylabel="Distinct items",
        xticks=[0, 4000, 8000, 12000],
    )
    e.set(
        title="First hits, six full runs",
        xlabel="Rank quartile",
        ylabel="Mean interval",
        xticks=[1, 2, 3, 4],
        ylim=(0, None),
    )
    data = read("recall")
    for seed in (31, 32, 33):
        group = data[data["seed"] == seed]
        f.plot(
            range(5),
            [
                group["distinct"][group["condition"] == name][0]
                for name in ("fixed", "adaptation", "local", "random", "shared")
            ],
            "o-",
            lw=0.8,
        )
    f.set(
        title="Full runs, paired seeds",
        ylabel="Distinct items",
        ylim=(0, None),
    )
    f.set_xticks(
        range(5), ["Fixed", "SFA", "Local", "Random", "Shared"], rotation=32, ha="right"
    )
    for record in runs:
        record.close()
    finish(fig, "returns")


def main():
    phase()
    spatial()
    memory()


if __name__ == "__main__":
    main()
