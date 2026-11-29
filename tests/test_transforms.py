import numpy as np
import pytest

from tsaida import ts_aida_score
from tsaida import transforms as tf
from tsaida.dft import dft_denoise

pywt = pytest.importorskip("pywt")
pytest.importorskip("scipy")

W = 64


def _window(seed=0, d=3, w=W):
    rng = np.random.default_rng(seed)
    t = np.arange(w)
    return np.vstack([np.sin(2 * np.pi * t / (8 + 3 * j)) for j in range(d)]) + 0.2 * rng.normal(size=(d, w))


FEATURE_MAPS = {
    "chebyshev": lambda: tf.chebyshev_feature_map(degree=12, top_k=5),
    "dct": lambda: tf.dct_feature_map(top_k=10),
    "dft_cross_only": lambda: tf.dft_cross_only_feature_map(top_k=10),
    "dft_plus_cross": lambda: tf.dft_plus_cross_feature_map(top_k=10),
    "dft_cross_phase": lambda: tf.dft_cross_phase_feature_map(top_k=3),
    "dft_plus_cross_phase": lambda: tf.dft_plus_cross_phase_feature_map(mag_top_k=10, phase_top_k=3),
    "eigenvalue_spectrum_gini": lambda: tf.eigenvalue_spectrum_feature_map(correlation="gini"),
    "eigenvalue_spectrum_pearson": lambda: tf.eigenvalue_spectrum_feature_map(correlation="pearson"),
    "eigenvalue_random_signature": lambda: tf.eigenvalue_random_signature_feature_map(random_state=0),
    "fourier_summary_random_signature": lambda: tf.fourier_summary_random_signature_feature_map(random_state=0),
    "random_signature": lambda: tf.random_signature_feature_map(random_state=0),
    "random_signature_summary": lambda: tf.random_signature_feature_map(random_state=0, append_summary_stats=True),
    "random_signature_rolling_stats": lambda: tf.random_signature_rolling_stats_feature_map(random_state=0),
    "correlation_random_signature": lambda: tf.correlation_random_signature_feature_map(random_state=0),
    "gini_correlation_random_signature": lambda: tf.correlation_random_signature_feature_map(kind="gini", random_state=0),
    "asymmetry_random_signature": lambda: tf.asymmetry_random_signature_feature_map(random_state=0),
    "summary_stats": lambda: tf.summary_stats_feature_map(),
    "wavelet": lambda: tf.wavelet_feature_map(top_k=10),
    "wavelet_swt": lambda: tf.wavelet_swt_feature_map(level=2, top_k=10),
    "wavelet_cross_only": lambda: tf.wavelet_cross_only_feature_map(),
    "wavelet_plus_cross": lambda: tf.wavelet_plus_cross_feature_map(top_k=10),
    "wavelet_log": lambda: tf.wavelet_log_magnitude_feature_map(),
    "wavelet_cdf": lambda: tf.wavelet_cdf_feature_map(),
    "wavelet_sqrt": lambda: tf.wavelet_sqrt_feature_map(),
    "compose_denoise_dct": lambda: tf.compose(dft_denoise(top_k=6), tf.dct_feature_map()),
}


@pytest.mark.parametrize("name", sorted(FEATURE_MAPS))
def test_feature_map_shape_finite_deterministic(name):
    a, b = _window(0), _window(1)
    fm1, fm2 = FEATURE_MAPS[name](), FEATURE_MAPS[name]()
    va, vb = fm1(a), fm1(b)
    assert va.ndim == 1 and va.shape == vb.shape and va.size > 0
    assert np.isfinite(va).all()
    np.testing.assert_allclose(fm2(a), va)
    assert not np.allclose(va, vb)


@pytest.mark.parametrize("name", ["dct", "wavelet", "summary_stats", "dft_plus_cross", "random_signature"])
def test_feature_map_plugs_into_ts_aida(name):
    rng = np.random.default_rng(3)
    t = np.arange(1200)
    X = np.vstack([np.sin(2 * np.pi * t / 30), np.cos(2 * np.pi * t / 30)]) + 0.1 * rng.normal(size=(2, 1200))
    X[:, 600:640] = rng.normal(size=(2, 40))  # pattern break
    s = ts_aida_score(X, n_subsamples=40, window_min=32, window_max=64, m_min=15, m_max=25,
                      feature_map=FEATURE_MAPS[name](), random_state=0)
    assert np.nanargmax(s) in range(560, 700), name


@pytest.mark.parametrize("make", [lambda: tf.dct_denoise(top_k=6), lambda: tf.chebyshev_denoise(degree=15)])
def test_denoisers_keep_shape_and_reduce_noise(make):
    t = np.arange(W)
    clean = np.vstack([np.sin(2 * np.pi * t / 16), np.cos(2 * np.pi * t / 32)])
    noisy = clean + 0.3 * np.random.default_rng(0).normal(size=clean.shape)
    out = make()(noisy)
    assert out.shape == noisy.shape
    assert np.mean((out - clean) ** 2) < np.mean((noisy - clean) ** 2)


def test_dct_without_threshold_is_lossless():
    x = _window()
    np.testing.assert_allclose(tf.dct_denoise()(x), x, atol=1e-10)


def test_rolling_paths_shapes():
    x = _window(d=3, w=60)
    p = tf.rolling_correlation_path(x, sub_window=20, step=10)
    q = tf.rolling_asymmetry_path(x, sub_window=20, step=10)
    assert p.shape[0] == q.shape[0] and p.shape[0] >= 2
