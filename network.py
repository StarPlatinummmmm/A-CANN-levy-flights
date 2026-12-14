"""Spatial Euler–Maruyama model for the continuous and Hebbian attractors."""

import brainpy.math as bm
import numpy as np
from canns.models.basic import CANN2D_SFA
from scipy.spatial import cKDTree

from geometry import minimum_image

DT = 0.5
GAMMA = 0.6
INPUT_NOISE = 0.01
PERIOD = 2 * np.pi
WIDTH = np.pi / 10
ITEMS = 1600
MEMORY_DT = 1.0
MEMORY_SIZE = 120
RADIUS = 0.0785
MEMORY_TAU, MEMORY_TAU_V = 10.0, 25.0
MEMORY_GAIN = 0.56
CONDITIONS = {
    "Fixed field": (0.0, 0.0),
    "Adaptation": (MEMORY_GAIN, 0.0),
    "Noisy adaptation": (MEMORY_GAIN, 6.4),
}


def memory_sites(rng, stratified):
    """Draw 1,600 discrete item centres on the periodic 120 by 120 lattice."""
    if not stratified:
        return np.unravel_index(
            rng.choice(MEMORY_SIZE**2, ITEMS, replace=False), (MEMORY_SIZE, MEMORY_SIZE)
        )
    side = int(np.sqrt(ITEMS))
    width = MEMORY_SIZE // side
    cells = np.indices((side, side)).reshape(2, -1)
    # One random site per patch. A global shift removes the preferred grid origin.
    jitter = rng.integers(width, size=cells.shape)
    shift = rng.integers(MEMORY_SIZE, size=(2, 1))
    return tuple((cells * width + jitter + shift) % MEMORY_SIZE)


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

    def __init__(
        self,
        *,
        mu=None,
        size=64,
        seed=31,
        condition="Noisy adaptation",
        shared=True,
        stratified=True,
        gamma=GAMMA,
        memory_gain=None,
    ):
        self.memory = mu is None
        self.shared = shared
        self.step_size = MEMORY_DT if self.memory else DT
        bm.set_dt(self.step_size)
        n = MEMORY_SIZE if self.memory else size
        dx = PERIOD / n
        self.mass = 1.0 if self.memory else 4096 / np.pi**2 * dx**2
        tau, tau_v = (MEMORY_TAU, MEMORY_TAU_V) if self.memory else (1.0, 100.0)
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
            if memory_gain is not None:
                self.gain = memory_gain
            self.noise_v = sigma * np.sqrt(self.step_size) / tau_v
            layout, noise = np.random.SeedSequence(seed).spawn(2)
            coords = memory_sites(np.random.default_rng(layout), stratified)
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
            # A shared Gaussian gain perturbs the adaptation amplitude (Eq. 15).
            # Match the per-neuron variance when comparing shared and local noise.
            sigma_m = 2 * np.sqrt(np.pi) * WIDTH * self.gain * gamma
            self.noise_v = sigma_m * np.sqrt(DT / tau_v)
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

    def advance(self, current, fluctuation):
        incoming = self.u.value
        super().update(current)
        self.v.value += incoming * (
            self.gain * self.step_size / self.tau_v + self.noise_v * fluctuation
        )

    def step(self, _):
        current = INPUT_NOISE / np.sqrt(self.step_size) * bm.random.randn(*self.r.shape)
        xi = bm.random.randn(1) if self.shared else bm.random.randn(*self.r.shape)
        self.advance(current, xi)
        resultant = bm.stack(
            [bm.sum(self.r.value, axis=i) @ self.phasor for i in (1, 0)]
        )
        return bm.angle(resultant), bm.min(bm.abs(resultant)) / bm.sum(self.r.value)

    def trace(self, steps):
        # BrainPy reads dt from the execution context at trace time.
        bm.set_dt(self.step_size)
        z, concentration = bm.for_loop(self.step, bm.arange(steps))
        path = np.asarray(z)
        self.concentration = np.asarray(concentration)
        self.min_concentration = float(self.concentration.min())
        if not np.isfinite(self.min_concentration) or self.min_concentration < 0.5:
            raise ArithmeticError("Bump lost spatial concentration")
        if not np.isfinite(path).all() or not np.isfinite(self.u.value).all():
            raise ArithmeticError("Nonfinite trajectory")
        return path.astype(float)


def entries(nearest, distance):
    """One entry per uninterrupted occupancy of a stored pattern."""
    occupancy = np.where(distance <= RADIUS, nearest, -1)
    entry_indices = np.flatnonzero(
        (occupancy >= 0) & (occupancy != np.r_[-1, occupancy[:-1]])
    )
    return [(int(t), int(occupancy[t])) for t in entry_indices]


def detect_recalls(nearest, distance):
    """First discoveries, prefix length before the first repeat, and stop flag."""
    seen = set()
    unique = []
    first_repeat = None
    for t, memory in entries(nearest, distance):
        if memory in seen:
            if first_repeat is None:
                first_repeat = len(unique)
        else:
            seen.add(memory)
            unique.append((t, memory))
    return (
        unique,
        len(unique) if first_repeat is None else first_repeat,
        first_repeat is not None,
    )


def recall(label, seed, steps=13441, *, stratified=True, shared=True):
    model = SpatialField(
        seed=seed, condition=label, stratified=stratified, shared=shared
    )
    path = model.trace(steps) % PERIOD
    distance, nearest = cKDTree(model.items, boxsize=PERIOD).query(path)
    events, count, repeated = detect_recalls(nearest, distance)
    return dict(
        path=path,
        items=model.items,
        min_concentration=model.min_concentration,
        concentration=model.concentration,
        discoveries=np.asarray(events, dtype=int).reshape(-1, 2),
        events=np.asarray(events[:count], dtype=int).reshape(-1, 2),
        repeated=repeated,
        distinct=len(events),
    )


def field(mu, seed, intervals=400, *, shared=True, gamma=GAMMA):
    stride = round(100 / DT)
    path = SpatialField(mu=mu, seed=seed, shared=shared, gamma=gamma).trace(
        (intervals + 50) * stride + 1
    )
    sampled = np.unwrap(path, axis=0)[50 * stride :: stride]
    return sampled - sampled[0]
