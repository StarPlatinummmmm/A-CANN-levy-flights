"""Plot model trajectories and the separate digitized proceedings references."""

from pathlib import Path

import numpy as np

from layout import BLUE, GREEN, INK, RED, finish, movie, plate

ROOT = Path("results")


def walk(mu):
    # A typical path selected by the median maximum jump across all walkers.
    delta = np.load(ROOT / f"walks-{mu}.npz")["delta"]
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
    fig, axes = plate(2)
    artists = []
    for ax, mu, col, name in zip(
        axes, (0.95, 0.05), (BLUE, RED), ("Brownian regime", "Lévy regime")
    ):
        p = walk(mu)
        square(ax, p)
        ax.set_title(f"{name}   ·   μ = {mu}   γ = 0.6")
        (line,) = ax.plot([], [], color=col, lw=1)
        (dot,) = ax.plot([], [], "o", color=INK, ms=4)
        artists.append((line, dot, p))

    def update(i):
        for line, dot, p in artists:
            n = round((i + 1) * len(p) / 72)
            line.set_data(*p[:n].T)
            dot.set_data(*p[n - 1 : n].T)

    movie(fig, update, "walks")


def spatial():
    fig, axes = plate()
    for a, mu, col in zip(axes[:2], (0.95, 0.05), (BLUE, RED)):
        z = np.array(
            [np.load(ROOT / f"field-{mu}-{s}.npz")["path"] for s in range(33, 37)]
        )
        square(a, z[0])
        a.plot(*z[0].T, lw=0.8, color=col)
        a.set_title(f"Full field, μ = {mu}")
        lengths = np.linalg.norm(np.diff(z, axis=1), axis=2).ravel()
        axes[2].plot(
            np.sort(lengths / np.median(lengths)),
            np.arange(len(lengths), 0, -1) / len(lengths),
            color=col,
            label=f"μ = {mu}",
        )
    axes[2].set(
        title="Normalised displacement",
        xlabel="Step / median step",
        ylabel="Survival probability",
        yscale="log",
    )
    axes[2].legend()
    finish(fig, "field")


def memory():
    fig, axes = plate(rows=2)
    records = [np.load(ROOT / f"recall-2-{s}.npz") for s in (31, 32, 33)]
    trace = records[0]
    z = np.unwrap(trace["path"], axis=0)
    a = axes[0]
    items = trace["items"]
    items += 2 * np.pi * np.round((z.mean(0) - items) / (2 * np.pi))
    a.scatter(*items.T, s=4, color="#bac9d1")
    a.plot(*z.T, color=BLUE, lw=0.7)
    square(a, z)
    a.set_title("Hebbian field, seed 31")
    ds = np.concatenate(
        [
            np.linalg.norm(np.diff(np.unwrap(r["path"], axis=0)[::20], axis=0), axis=1)
            for r in records
        ]
    )
    axes[1].hist(ds, bins=np.geomspace(ds.min(), ds.max(), 32), color=BLUE)
    axes[1].set(
        title="Full trajectory, three seeds",
        xlabel="Step over τ (rad)",
        ylabel="Count",
        xscale="log",
        yscale="log",
    )
    for record, seed, c in zip(records, (31, 32, 33), (BLUE, GREEN, RED)):
        steps = record["events"][:, 0]
        rank = np.arange(1, len(steps) + 1)
        axes[2].step(steps, rank, where="post", label=str(seed), color=c)
        axes[3].plot(rank[1:], np.diff(steps), "o-", color=c)
    axes[2].set(
        title="First-revisit stopping rule",
        xlabel="Integration step",
        ylabel="Items recalled",
    )
    axes[2].legend(title="Seed", loc="lower right")
    axes[3].set(
        title="Simulated intervals",
        xlabel="Recall rank",
        ylabel="Interval (steps)",
        yscale="log",
    )
    rank, t = np.loadtxt("reference/staircase.csv", delimiter=",", skiprows=1).T
    axes[4].step(t, rank, color=INK)
    axes[4].set(
        xticks=[0, 4000, 8000, 12000],
        title="Paper trace (Fig. 4D)",
        xlabel="Published time index",
        ylabel="Items recalled",
    )
    x, y = np.loadtxt("reference/intervals.csv", delimiter=",", skiprows=1).T
    slope, b = np.polyfit(x, y, 1)
    axes[5].scatter(x, y, color=RED, s=12)
    axes[5].plot(x, slope * x + b, color=INK, label=f"α = {-1 - slope:.3f}")
    axes[5].legend()
    axes[5].set(
        title="Paper markers (Fig. 4F)", xlabel="log(interval)", ylabel="log(frequency)"
    )
    finish(fig, "figure4")


def main():
    phase()
    spatial()
    memory()


if __name__ == "__main__":
    main()
