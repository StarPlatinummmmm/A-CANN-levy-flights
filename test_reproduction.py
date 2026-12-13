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
    model.step(0)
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
