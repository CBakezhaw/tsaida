# checks for tsaida.stream: batched pieces match the batch code and every
# reference mode is causal (nothing after t is used)
import numpy as np

from tsaida.aida import isolation_moments
from tsaida.dft import dft_feature_map
from tsaida.stream import StreamTSAIDA, causal_threshold, dft_batch_feature_map, isolation_moments_batch


def test_isolation_moments_batch_matches_scalar():
    rng = np.random.default_rng(0)
    for alpha in (0.5, 1.0, 2.0):
        D = rng.exponential(size=(40, 25))
        D[:5, :3] = 0.0  # exact duplicates exercise repeated_left
        valid = rng.random(D.shape) > 0.3
        valid[7] = False  # only self left
        E, V = isolation_moments_batch(D, valid, alpha)
        for i in range(D.shape[0]):
            e, v = isolation_moments(np.concatenate([[0.0], D[i, valid[i]]]), alpha)
            assert np.isclose(E[i], e) and np.isclose(V[i], v), (alpha, i)


def test_dft_batch_matches_per_window():
    rng = np.random.default_rng(1)
    W = rng.normal(size=(12, 3, 50))
    for kw in ({}, {"top_k": 5}, {"threshold_ratio": 0.5}, {"top_k": 8, "taper": "hann"}):
        single = dft_feature_map(**kw)
        np.testing.assert_allclose(dft_batch_feature_map(**kw)(W), np.stack([single(w) for w in W]))


def _series(rng, d=3, T=1500):
    t = np.arange(T)
    return np.vstack([np.sin(2 * np.pi * t / (20 + 7 * j)) + 0.1 * rng.normal(size=T) for j in range(d)])


def test_causal_no_look_forward():
    rng = np.random.default_rng(2)
    X = _series(rng)
    train, test = X[:, :600], X[:, 600:].copy()
    cut = 333
    for ref, extra in (("frozen", {}), ("reservoir", {"guard_quantile": 0.95}), ("recent", {}),
                       ("frozen", {"adaptive": "robust", "adaptive_window": 200, "adaptive_gap": 20})):
        for chunk, stride in ((1, 1), (64, 1), (50, 3)):
            kw = dict(n_subsamples=8, window_min=10, window_max=60, reference=ref,
                      feature_map_batch=dft_batch_feature_map(top_k=5),
                      chunk_size=chunk, stride=stride, random_state=3, **extra)
            a = StreamTSAIDA(**kw); a.fit(train); sa = a.score_stream(test)
            perturbed = test.copy(); perturbed[:, cut:] += 50 * rng.normal(size=perturbed[:, cut:].shape)
            b = StreamTSAIDA(**kw); b.fit(train); sb = b.score_stream(perturbed)
            np.testing.assert_array_equal(sa[:cut], sb[:cut], err_msg=f"{ref} chunk={chunk} stride={stride}")
            assert not np.array_equal(sa[cut:], sb[cut:])
            if "adaptive" not in extra:
                assert not np.isnan(sa).any()  # train tail fills the first windows


def test_chunking_does_not_change_frozen_scores():
    rng = np.random.default_rng(4)
    X = _series(rng)
    kw = dict(n_subsamples=6, window_min=10, window_max=50, reference="frozen", random_state=5)
    out = []
    for chunk in (1, 17, 256):
        m = StreamTSAIDA(chunk_size=chunk, **kw); m.fit(X[:, :500]); out.append(m.score_stream(X[:, 500:]))
    np.testing.assert_allclose(out[0], out[1]); np.testing.assert_allclose(out[0], out[2])


def test_spike_scores_high():
    rng = np.random.default_rng(6)
    X = _series(rng, T=2000)
    test = X[:, 800:].copy(); test[:, 600:620] += 4.0
    m = StreamTSAIDA(n_subsamples=20, window_min=10, window_max=60, random_state=7)
    m.fit(X[:, :800]); s, delayed = m.score_stream(test, return_delayed=True)
    assert s[600:680].max() > np.quantile(s[:550], 0.99)
    assert np.nanargmax(delayed) in range(560, 680)


def test_sparse_lp_matches_dense():
    from tsaida.stream import _lp_to_reference
    rng = np.random.default_rng(9)
    R = rng.normal(size=(25, 400))
    Q = np.zeros((60, 400))
    for i in range(60):
        Q[i, rng.choice(400, size=rng.integers(1, 12), replace=False)] = rng.normal(size=1)
    for p in (0.5, 1.0, 2.0, 3.0):
        dense = np.array([[np.sum(np.abs(q - r) ** p) ** (1 / p) for r in R] for q in Q])
        np.testing.assert_allclose(_lp_to_reference(Q, R, p), dense, rtol=1e-9)


def test_holdout_calibration_fpr_close_to_alpha():
    """On anomaly-free stationary data, an empirical (1-a) threshold from the
    held-out train profile should alarm on roughly a of the test stream."""
    from tsaida.thresholds import empirical_threshold
    rng = np.random.default_rng(10)
    X = _series(rng, d=3, T=6000)
    train, test = X[:, :3000], X[:, 3000:]
    for ref in ("frozen", "reservoir", "recent"):
        m = StreamTSAIDA(n_subsamples=20, window_min=10, window_max=60, reference=ref,
                         feature_map_batch=dft_batch_feature_map(top_k=5), random_state=11)
        tr = m.fit(train)
        assert np.isnan(tr[:2100]).all() and (~np.isnan(tr[2100:])).sum() > 500  # only the held-out 30%
        thr = empirical_threshold(tr, alpha=0.05)
        fpr = float(np.mean(m.score_stream(test) > thr))
        assert fpr < 0.15, (ref, fpr)


def test_adaptive_absorbs_level_shift_keeps_spike():
    """A persistent train -> test level shift alarms everywhere under a fixed
    reference; adaptive normalisation absorbs it but still flags a later spike."""
    from tsaida.thresholds import empirical_threshold
    rng = np.random.default_rng(12)
    X = _series(rng, d=3, T=8000)
    train, test = X[:, :3000], X[:, 3000:].copy()
    test *= 1.8  # amplitude shift: changes every DFT magnitude
    test[:, 4000:4030] += 5.0
    res = {}
    for adaptive in (None, "robust"):
        m = StreamTSAIDA(n_subsamples=20, window_min=10, window_max=60, adaptive=adaptive,
                         adaptive_window=1000, adaptive_gap=100,
                         feature_map_batch=dft_batch_feature_map(top_k=5), random_state=13)
        thr = empirical_threshold(m.fit(train), alpha=0.02)
        s = m.score_stream(test)
        res[adaptive] = (float(np.mean(s[1500:3900] > thr)), bool((s[4000:4100] > thr).any()))
    assert res[None][0] > 0.5, res
    assert res["robust"][0] < 0.1 and res["robust"][1], res


def test_causal_threshold_no_look_forward_and_tracks_drift():
    rng = np.random.default_rng(11)
    train = rng.normal(size=3000)
    test = rng.normal(size=8000); test[2000:] += 3.0      # persistent level shift
    test[6000:6020] += 8.0                                # spike after the shift
    for mode in ("static", "quantile", "shift"):
        a = causal_threshold(train, test, alpha=0.01, mode=mode, window=1000, gap=50)
        pert = test.copy(); pert[4000:] += rng.normal(size=4000) * 20
        b = causal_threshold(train, pert, alpha=0.01, mode=mode, window=1000, gap=50)
        np.testing.assert_array_equal(a[:4000 + 51], b[:4000 + 51], err_msg=mode)
        late = slice(3500, 6000)
        fpr = (test[late] > a[late]).mean()
        assert (fpr > 0.5) if mode == "static" else (fpr < 0.05), (mode, fpr)
        assert (test[6000:6020] > a[6000:6020]).any(), mode


def test_dft_reference_stream_matches_batch_algorithm6():
    from tsaida.dft import dft_reference_distance
    from tsaida.stream import dft_reference_stream
    W = np.random.default_rng(4).normal(size=(20, 4, 64))
    for metric, p in [("magnitude", 2.0), ("magnitude", 0.5), ("log_spectral_l2", 2.0), ("wasserstein1", 1.0), ("hellinger", 2.0)]:
        for k in (None, 3, 10):
            s = dft_reference_stream(top_k=k, metric=metric)
            S = s(W)
            np.testing.assert_allclose(s(S, S, p), dft_reference_distance(top_k=k, metric=metric)(W, p))


def test_reference_distance_staggered_stride_no_look_forward():
    from tsaida.stream import dft_reference_stream
    rng = np.random.default_rng(5)
    X = _series(rng, T=3000)
    train, test = X[:, :1200], X[:, 1200:].copy()
    cut = 777
    pert = test.copy()
    pert[:, cut:] += 5 * rng.normal(size=pert[:, cut:].shape)
    for ref in ("frozen", "reservoir", "recent"):
        f = dft_reference_stream(top_k=5, metric="hellinger")
        kw = dict(feature_map_batch=f, distance=f, n_subsamples=12, window_min=20, window_max=80, reference=ref,
                  random_state=3, stride=7, stride_phase="staggered", chunk_size=64)
        a, b = StreamTSAIDA(**kw), StreamTSAIDA(**kw)
        a.fit(train)
        b.fit(train)
        sa, sb = a.score_stream(test), b.score_stream(pert)
        np.testing.assert_allclose(sa[:cut], sb[:cut])
        assert not np.allclose(sa[cut:], sb[cut:])
