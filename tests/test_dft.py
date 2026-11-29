import numpy as np
import pytest

from tsaida.aida import _pairwise_lp_distances
from tsaida.dft import dft_denoise, dft_feature_map, dft_reference_distance
from tsaida.ts_aida import ts_aida_score

METRIC_PS = {
    "magnitude": [2.0, 1.0, 0.5],
    "log_spectral_l2": [2.0],
    "wasserstein1": [1.0],
    "hellinger": [2.0],
}


def _windows(seed=0, m=9, d=3, w=40):
    return np.random.default_rng(seed).normal(size=(m, d, w))


def _shared_matrix(windows, p, **kw):
    fm = dft_feature_map(**kw)
    mapped = np.stack([fm(x) for x in windows])
    return _pairwise_lp_distances(mapped, mapped, p, np.ones(mapped.shape[1]))


def test_equals_shared_version_without_thresholding():
    W = _windows()
    for metric, ps in METRIC_PS.items():
        for taper in (None, "hann"):
            for p in ps:
                got = dft_reference_distance(metric=metric, taper=taper)(W, p)
                want = _shared_matrix(W, p, metric=metric, taper=taper)
                np.testing.assert_allclose(got, want, atol=1e-9)


def test_magnitude_matches_algorithm_6_brute_force():
    W = _windows(1)
    F = np.abs(np.fft.rfft(W, axis=2)).reshape(len(W), -1)
    for kw in ({"top_k": 4}, {"threshold_ratio": 0.7}):
        n_keep = kw["top_k"] if "top_k" in kw else int(np.ceil((1 - kw["threshold_ratio"]) * F.shape[1]))
        for p in (2.0, 1.0, 0.5):
            got = dft_reference_distance(**kw)(W, p)
            for i in range(len(W)):
                bins = np.argsort(F[i])[-n_keep:]  # reference i's own top frequencies
                for j in range(len(W)):
                    want = np.sum(np.abs(F[i, bins] - F[j, bins]) ** p) ** (1 / p)
                    assert np.isclose(got[i, j], want), (kw, p, i, j)


def test_asymmetric_with_zero_diagonal():
    W = _windows(2)
    W = np.concatenate([W, W[:1]])  # last window duplicates the first
    ref = dft_reference_distance(top_k=4)(W, 2.0)
    assert np.allclose(np.diag(ref), 0.0)
    assert ref[0, -1] == 0.0 and ref[-1, 0] == 0.0
    assert not np.allclose(ref, ref.T)


def test_shift_invariance():
    t = np.arange(64)
    a = np.sin(2 * np.pi * t / 16)[None, :]
    b = np.roll(a, 4, axis=1)  # whole-period-compatible circular shift
    fm = dft_feature_map(top_k=3)
    np.testing.assert_allclose(fm(a), fm(b), atol=1e-9)


def test_denoise_keeps_shape_and_removes_noise():
    rng = np.random.default_rng(0)
    t = np.arange(128)
    clean = np.sin(2 * np.pi * t / 16)[None, :]
    noisy = clean + 0.3 * rng.normal(size=clean.shape)
    out = dft_denoise(top_k=1)(noisy)
    assert out.shape == noisy.shape
    assert np.mean((out - clean) ** 2) < np.mean((noisy - clean) ** 2)


def test_ts_aida_score_hook():
    X = np.random.default_rng(3).normal(size=(2, 600))
    common = dict(n_subsamples=20, window_min=20, window_max=40, m_min=10, m_max=15, random_state=0)
    a = ts_aida_score(X, feature_map=dft_feature_map(), **common)
    b = ts_aida_score(X, profile_distance=dft_reference_distance(), **common)
    np.testing.assert_allclose(a, b, atol=1e-9, equal_nan=True)

    c = ts_aida_score(X, feature_map=dft_feature_map(top_k=3), **common)
    d = ts_aida_score(X, profile_distance=dft_reference_distance(top_k=3), **common)
    assert not np.allclose(c, d, equal_nan=True)

    with pytest.raises(ValueError):
        ts_aida_score(X, feature_map=dft_feature_map(), profile_distance=dft_reference_distance(), **common)


@pytest.mark.parametrize("kw", [{"top_k": 0}, {"threshold_ratio": 1.0}, {"top_k": 3, "threshold_ratio": 0.5},
                                {"metric": "nope"}, {"taper": "nope"}])
def test_rejects_bad_arguments(kw):
    with pytest.raises(ValueError):
        dft_reference_distance(**kw)
