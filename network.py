"""Spatial Euler–Maruyama model for the continuous and Hebbian attractors."""

import brainpy.math as bm
import numpy as np
from canns.models.basic import CANN2D_SFA
from scipy.spatial import cKDTree

from geometry import minimum_image

DT = 0.5
PERIOD = 2 * np.pi
WIDTH = np.pi / 10
ITEMS = 1600
RADIUS = 0.0785
CONDITIONS = {
    "Fixed field": (0.0, 0.0),
    "Adaptation": (0.56, 0.0),
    "Noisy adaptation": (0.56, 6.4),
}


class SpatialField(CANN2D_SFA):
    """CANNs integrator with a convolutional or factorized Hebbian operator."""

    def make_conn(self):
        # One translated pattern, with the origin at index zero for circular FFTs.
        self.x = bm.arange(self.length) * self.dx
        axis = np.arange(self.length) * self.dx
        grid = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1)
        radius_sq = np.sum(minimum_image(grid) ** 2, axis=-1)
        self.initial = np.exp(-radius_sq / (4 * WIDTH**2))
        if self.memory:
            g = np.exp(-radius_sq / WIDTH**2)
            return bm.asarray(g / g.sum())
        return bm.asarray(
            self.mass * np.exp(-radius_sq / (2 * WIDTH**2)) / (2 * np.pi * WIDTH**2)
        )

    def __init__(self, *, mu=None, size=64, seed=31, condition="Noisy adaptation"):
        bm.set_dt(DT)
        self.memory = mu is None
        n = 120 if self.memory else size
        dx = PERIOD / n
        self.mass = 1.0 if self.memory else 4096 / np.pi**2 * dx**2
        tau, tau_v = (10.0, 25.0) if self.memory else (1.0, 100.0)
        # The parent integrates decay. The feedback term below uses incoming U.
        super().__init__(
            length=n,
            tau=tau,
            tau_v=tau_v,
            k=0.05 * self.mass,
            a=WIDTH,
            m=0.0,
            J0=10.0 if self.memory else 1.0,
        )
        self.kernel = bm.fft.rfft2(self.conn_mat)
        self.phasor = bm.exp(1j * self.x)
        if self.memory:
            self.gain, sigma = CONDITIONS[condition]
            self.noise_v = sigma * np.sqrt(DT) / tau_v
            layout, noise = np.random.SeedSequence(seed).spawn(2)
            indices = np.random.default_rng(layout).choice(n * n, ITEMS, replace=False)
            coords = np.unravel_index(indices, (n, n))
            self.items = np.column_stack(coords) * dx
            mask = np.zeros((n, n))
            mask[coords] = 1
            self.mask = bm.asarray(mask * self.J0 / (dx**2 * mask.mean()))
            self.initial = 100 * np.roll(
                self.initial, tuple(x[0] for x in coords), axis=(0, 1)
            )
            seed = int(noise.generate_state(1)[0])
        else:
            self.gain = (1 - mu) * tau / tau_v
            # Spatial white noise scales as the inverse square root of cell area.
            self.noise_v = (
                2 * np.sqrt(np.pi) * WIDTH * self.gain * 0.6 * np.sqrt(DT / tau_v) / dx
            )
            self.initial *= 10
        bm.random.seed(seed)
        self.u[:] = bm.asarray(self.initial)
        self.v[:] = self.gain * self.u.value

    def _accel_Irec(self, flat):
        def convolve(x):
            return bm.fft.irfft2(self.kernel * bm.fft.rfft2(x), s=self.r.shape)

        projected = convolve(flat.reshape(self.r.shape))
        if self.memory:
            # W r = G diag(mask) G^T r for symmetric translated patterns G.
            projected = convolve(self.mask * projected)
        return projected.reshape(-1)

    def step(self, _):
        incoming = self.u.value
        current = (
            0.01 / np.sqrt(DT) * bm.random.randn(*self.r.shape)
            if self.memory
            else bm.zeros_like(incoming)
        )
        super().update(current)
        self.v.value += incoming * (
            self.gain * DT / self.tau_v + self.noise_v * bm.random.randn(*self.r.shape)
        )
        return bm.stack(
            [bm.angle(bm.sum(self.r.value, axis=i) @ self.phasor) for i in (1, 0)]
        )

    def trace(self, steps):
        path = np.asarray(bm.for_loop(self.step, bm.arange(steps)))
        if not np.isfinite(path).all() or not np.isfinite(self.u.value).all():
            raise ArithmeticError("Nonfinite trajectory")
        return path.astype(float)


def detect_recalls(nearest, distance):
    occupancy = np.where(distance <= RADIUS, nearest, -1)
    entry_indices = np.flatnonzero(
        (occupancy >= 0) & (occupancy != np.r_[-1, occupancy[:-1]])
    )
    seen = set()
    unique = []
    first_repeat = None
    for t in entry_indices:
        memory = int(occupancy[t])
        if memory in seen:
            if first_repeat is None:
                first_repeat = len(unique)
        else:
            seen.add(memory)
            unique.append((int(t), memory))
    return (
        unique,
        len(unique) if first_repeat is None else first_repeat,
        first_repeat is not None,
    )


def recall(label, seed, steps=13441):
    model = SpatialField(seed=seed, condition=label)
    path = model.trace(steps) % PERIOD
    distance, nearest = cKDTree(model.items, boxsize=PERIOD).query(path)
    events, count, repeated = detect_recalls(nearest, distance)
    return dict(
        path=path,
        items=model.items,
        events=np.asarray(events[:count], dtype=int).reshape(-1, 2),
        repeated=repeated,
        distinct=len(events),
    )


def field(mu, seed, intervals=400):
    stride = round(100 / DT)
    path = SpatialField(mu=mu, seed=seed).trace((intervals + 50) * stride + 1)
    sampled = np.unwrap(path, axis=0)[50 * stride :: stride]
    return sampled - sampled[0]
