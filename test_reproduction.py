import brainpy.math as bm
import numpy as np

from geometry import minimum_image
from network import DT, PERIOD, SpatialField, detect_recalls
from reduced import crossed_cells, estimate_df


def test_seam():
    vectors = np.array([[PERIOD - 0.04, -PERIOD + 0.05], [0.5, 0.5]])
    np.testing.assert_allclose(
        minimum_image(vectors), [[-0.04, 0.05], [0.5, 0.5]], atol=1.0e-8
    )


def test_recall():
    entries, n, repeated = detect_recalls(
        [4, 4, 1, 2, 4, 5], np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    )
    assert repeated and n == 2 and entries[:n] == [(0, 4), (3, 2)]


def test_crossing_both_directions():
    start = np.array([[0.4, 0.4], [3.4, 0.4]])
    crossed = crossed_cells(start, start[::-1])
    assert set(map(tuple, crossed)) == {(k, 0) for k in range(4)}


def test_student_fit():
    sample = np.random.default_rng(1).standard_t(1, 100000) * np.sqrt(2) * np.pi / 10
    assert abs(estimate_df(sample) - 1) < 0.03


def test_euler_and_periodic_convolution():
    model = SpatialField(mu=0.05, size=16)
    model.noise_v = 0
    u, v = np.asarray(model.u.value).copy(), np.asarray(model.v.value).copy()
    rate = u * u / (1 + model.k * (u * u).sum())
    rec = sum(
        rate[i, j] * np.roll(np.asarray(model.conn_mat), (i, j), axis=(0, 1))
        for i, j in np.ndindex(rate.shape)
    )
    model.advance(bm.zeros_like(model.u.value), 0.0)
    np.testing.assert_allclose(
        model.u.value, u + DT * (-u + rec - v), rtol=2e-5, atol=3e-5
    )
    np.testing.assert_allclose(
        model.v.value, v + DT * (-v + model.gain * u) / 100, atol=1e-6
    )


def test_hebbian_column():
    m = SpatialField(seed=31)
    impulse = np.zeros((120, 120))
    impulse[0, 0] = 1
    g = np.asarray(m.conn_mat)
    result = m._accel_Irec(bm.asarray(impulse.ravel()))
    # Evaluate three entries directly as sums over stored templates.
    for x, y in [(0, 0), (5, 7), (118, 3)]:
        expected = np.sum(g * np.asarray(m.mask) * np.roll(g, (x, y), axis=(0, 1)))
        np.testing.assert_allclose(
            np.asarray(result).reshape(120, 120)[x, y], expected, rtol=1e-5
        )


def test_reentry_after_leaving_radius():
    from network import RADIUS

    hits, count, stop = detect_recalls(
        [3, 3, 3, 3, 4], np.array([0.0, RADIUS, RADIUS + 0.01, 0.0, 0.0])
    )
    assert hits == [(0, 3), (4, 4)] and count == 1 and stop


def test_shared_gain_increments():
    model = SpatialField(mu=0.05, size=16)
    u = np.asarray(model.u.value).copy()
    v = np.asarray(model.v.value).copy()
    model.advance(bm.zeros_like(model.u.value), 1.0)
    np.testing.assert_allclose(model.v.value - v, model.noise_v * u, atol=1e-7)


def test_discrete_weight_breaks_translation_symmetry():
    m = SpatialField(seed=31)
    assert np.unique(m.items, axis=0).shape == (1600, 2)

    def column(i):
        impulse = np.zeros((120, 120))
        impulse[i, 0] = 1
        return np.asarray(m._accel_Irec(bm.asarray(impulse.ravel()))).reshape(120, 120)

    assert not np.allclose(np.roll(column(0), 7, axis=0), column(7))


def test_stopped_intervals():
    from measures import intervals

    records = np.array(
        [
            (1, 0, False),
            (2, 4, False),
            (3, 16, True),
            (1, 0, False),
            (2, 7, False),
            (3, 11, True),
        ],
        dtype=[("rank", int), ("step", int), ("repeat", bool)],
    )
    assert [d.tolist() for t, d in intervals(records)] == [[4], [7]]


def test_periodic_search():
    from reduced import RADIUS, search_score

    # Two complete traversals cover the same 20-cell row, excluding the start.
    for direction in (1, -1):
        path = np.array([[0, 0], [direction * 2 * PERIOD, 0]])
        cells, distance, score = search_score(path)
        assert cells == 19
        np.testing.assert_allclose([distance, score], [2 * PERIOD, 19 / (2 * PERIOD)])
    assert search_score(np.zeros((2, 2))) == (0, 0, 0)
    assert search_score(np.array([[0, 0], [0.45 * RADIUS, 0]]))[0] == 0


def test_density_endpoints():
    from measures import binned_density, gap_bins

    edges = gap_bins()
    gaps = np.array([9, 10, 20, 99, 100, 101, 102])
    _, density = binned_density(gaps, edges)
    assert (edges[0], edges[-1]) == (10, 101)
    np.testing.assert_allclose(density @ np.diff(edges), 4 / 7)


def test_discrete_exponent_and_scaling_fit():
    from measures import fit_gaps

    # Deterministic quadrature for a known finite-support law, only for this unit test.
    k = np.arange(10, 101)
    sample = np.repeat(k, np.rint(1e6 * k**-1.6).astype(int))
    result = fit_gaps(np.r_[1, sample, 101, 210])
    assert result["n"] == sample.size
    assert abs(result["alpha_discrete_mle"] - 0.6) < 0.001
    assert abs(result["alpha_sim"] - 0.6) < 0.01
    assert result["max_cdf_difference"] < 0.001


def test_projected_lag_step():
    from reduced import GROUPS, WALKERS_PER_GROUP, ProjectedBump

    dt, gamma, mu = 0.025, 0.9, 0.2
    model = ProjectedBump(mu, gamma, dt)
    model.lag[:] = 1.0
    noise = np.zeros((GROUPS * WALKERS_PER_GROUP, 3))
    noise[:, 0] = 1
    dz, lag = model.update(bm.asarray(noise))
    np.testing.assert_allclose(dz, (1 - mu) * dt, rtol=1e-6)
    np.testing.assert_allclose(lag, 1 - mu * dt - gamma * np.sqrt(dt), rtol=1e-6)
