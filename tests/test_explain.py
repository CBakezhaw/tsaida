import numpy as np

from tsaida.explain import WindowScorer, channel_contributions, grid_search, marginal_scores, refine_window, tix, tix_refined


def _series(rng, d=6, T=3000):
    t = np.arange(T)
    return np.vstack([np.sin(2 * np.pi * t / (20 + 5 * j)) + 0.1 * rng.normal(size=T) for j in range(d)])


def test_tix_ranks_anomalous_channels_first():
    rng = np.random.default_rng(0)
    X = _series(rng)
    w = 64
    window = X[:, 2000:2000 + w].copy()
    window[[1, 4]] += 2.0 * rng.normal(size=(2, w))  # channels 1 and 4 broken
    starts = rng.choice(1900, size=300, replace=False)
    refs = np.stack([X[:, s:s + w] for s in starts])
    C = channel_contributions(window, refs)
    assert C.shape == (300, 6)
    for scores in (tix(C, n_subsamples=10, rng=1), tix_refined(C, rng=1), marginal_scores(C, rng=1)):
        assert set(np.argsort(scores)[-2:]) == {1, 4}, scores


def test_contributions_sum_to_manhattan():
    rng = np.random.default_rng(1)
    x, R = rng.normal(size=(3, 32)), rng.normal(size=(5, 3, 32))
    np.testing.assert_allclose(channel_contributions(x, R, rep="raw").sum(axis=1), np.abs(R - x).sum(axis=(1, 2)))


def test_time_boundary_search_finds_anomaly():
    rng = np.random.default_rng(2)
    X = _series(rng, d=2, T=2400)
    Z, Ztr = X[:, 1200:].T.copy(), X[:, :1200].T  # the boundary search is time-first
    Z[500:540, 0] += 2.0
    factory = lambda k: WindowScorer(Z, Ztr, [0], np.random.default_rng(10 + k), psi=64, rep="raw", score="isolation")
    res = grid_search(factory, peak=520, domain=(400, 650), n_sets=2, n_coarse=20, min_len=4, max_len=200)
    s, e = res["best"]
    inter = max(0, min(e, 540) - max(s, 500))
    assert inter / (max(e, 540) - min(s, 500)) > 0.5, res["best"]

    occ, best = refine_window(factory(0), init=(510, 530), domain=(400, 650), rng=np.random.default_rng(3),
                              n_iter=200, max_len=200)
    assert occ.shape == (250,) and best[0] < best[1]
