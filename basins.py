"""Probe discrete basins and measure first returns across independent starting cues."""

import csv
from pathlib import Path

import brainpy.math as bm
import numpy as np
from scipy.spatial import cKDTree

from geometry import minimum_image
from network import (
    ITEMS,
    MEMORY_GAIN,
    MEMORY_TAU,
    MEMORY_TAU_V,
    PERIOD,
    SpatialField,
    entries,
)

LAYOUTS = (31, 32, 33)
STARTS = 96
# The continuous-field onset is a reference, not a bifurcation estimate for the memory layer.
ONSET = MEMORY_TAU / MEMORY_TAU_V
GAIN_SCAN = (ONSET, 0.48, MEMORY_GAIN, 0.64)
SCAN_STARTS = 16
# Extend the 0.08-spaced scan one step below the continuous-field onset.
LOW_GAIN = 0.32
# At equal distances on opposite sides of tau/tau_v, 0.56 maps to 0.24.
MIRROR_GAIN = round(2 * ONSET - MEMORY_GAIN, 2)
MAX_STEPS = 13441


def trials(seed, shared=True, *, gain=MEMORY_GAIN, count=STARTS, stratified=True):
    """Keep one weight matrix per layout. Restart from a different cue and noise stream."""
    model = SpatialField(
        seed=seed, shared=shared, memory_gain=gain, stratified=stratified
    )
    tree = cKDTree(model.items, boxsize=PERIOD)
    chunk = bm.jit(lambda: bm.for_loop(model.step, bm.arange(128)))
    init = np.asarray(model.initial)
    offsets = np.rint((model.items - model.items[0]) / model.dx).astype(int)
    rng = np.random.default_rng(1000 + seed)
    for start in rng.choice(ITEMS, STARTS, replace=False)[:count]:
        bm.random.seed(int(rng.integers(2**31)))
        model.u[:] = bm.asarray(np.roll(init, tuple(offsets[start]), axis=(0, 1)))
        model.v[:] = model.gain * model.u.value
        nearest = []
        distance = []
        for t in range(0, MAX_STEPS, 128):
            coords, signal = chunk()

            xy = np.asarray(coords, dtype=float)[: MAX_STEPS - t] % PERIOD
            d, idx = tree.query(xy)
            nearest.extend(idx)
            distance.extend(d)
            events = entries(np.array(nearest), np.array(distance))
            seen = set()
            repeated = False
            end = len(xy)
            for rank, (time, item) in enumerate(events):
                if item in seen:
                    events = events[: rank + 1]
                    end = time - t + 1
                    repeated = True
                    break
                seen.add(item)
            if not np.all(np.asarray(signal)[:end] > 0.5):
                raise ValueError("Spatially diffuse state")
            if repeated:
                break
        if events[0] != (0, start):
            raise AssertionError("Cue mismatch")
        yield seed, int(start), repeated, events


def attraction(seed):
    """Remove noise and adaptation. Test recovery from displaced initial conditions."""
    model = SpatialField(seed=seed, condition="Fixed field")

    def step(_):
        model.advance(bm.zeros_like(model.u.value), 0.0)
        return bm.stack(
            [bm.angle(bm.sum(model.r.value, axis=i) @ model.phasor) for i in (1, 0)]
        )

    settle = bm.jit(lambda: bm.for_loop(step, bm.arange(6000)))
    initial = np.asarray(model.initial)
    for index in (0, ITEMS // 2):
        shift = np.rint((model.items[index] - model.items[0]) / model.dx).astype(int)
        for offset in (0, 1):
            model.u[:] = bm.asarray(
                np.roll(initial, tuple(shift + [0, offset]), axis=(0, 1))
            )
            model.v[:] = 0.0
            path = np.asarray(settle())
            yield (
                seed,
                index,
                offset,
                *path[-1],
                np.linalg.norm(minimum_image(path[-1] - path[-301])),
            )


def run(shared=True, *, stratified=True, gain=MEMORY_GAIN):
    root = Path("results")
    root.mkdir(exist_ok=True)
    names = {
        (True, True, MEMORY_GAIN): "returns.csv",
        (False, True, MEMORY_GAIN): "returns-local.csv",
        (True, False, MEMORY_GAIN): "returns-random.csv",
        (True, True, LOW_GAIN): "returns-low.csv",
        (True, True, MIRROR_GAIN): "returns-mirror.csv",
    }
    name = names[shared, stratified, gain]
    with (root / name).open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("layout", "cue", "repeat", "rank", "step", "item"))
        for seed in LAYOUTS:
            counts = []
            for _, cue, repeat, events in trials(
                seed, shared=shared, stratified=stratified, gain=gain
            ):
                counts.append(len(events) - int(repeat))
                w.writerows(
                    (seed, cue, repeat and k == len(events), k, t, i)
                    for k, (t, i) in enumerate(events, 1)
                )
                f.flush()
            print("First return", seed, np.percentile(counts, [0, 50, 100]), flush=True)
    if not shared or not stratified or gain != MEMORY_GAIN:
        return
    # Same cues and noise streams at every gain, including the Table 2 baseline.
    with (root / "gain-scan.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("gain", "layout", "cue", "repeat", "rank", "step", "item"))
        for gain in GAIN_SCAN:
            for seed in LAYOUTS:
                for _, cue, repeat, events in trials(
                    seed, gain=gain, count=SCAN_STARTS
                ):
                    w.writerows(
                        (gain, seed, cue, repeat and k == len(events), k, t, i)
                        for k, (t, i) in enumerate(events, 1)
                    )
                f.flush()
            print("Gain scan", gain, flush=True)
    with (root / "basins.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("layout", "cue", "offset_sites", "x", "y", "last_300_steps_drift"))
        for seed in LAYOUTS:
            w.writerows(attraction(seed))
            f.flush()


if __name__ == "__main__":
    run()
    run(shared=False)
