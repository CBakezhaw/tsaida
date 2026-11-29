import numpy as np

from tsaida import ts_aida_score
from tsaida import measures as ms


def _x(seed=0, d=3, n=200):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=n)
    return np.vstack([base + 0.5 * rng.normal(size=n) for _ in range(d)])


def test_pearson_matches_numpy():
    x = _x()
    np.testing.assert_allclose(ms.pearson_corr(x), np.corrcoef(x), atol=1e-12)


def test_gini_properties():
    x = _x()
    g = ms.gini_corr(x)
    np.testing.assert_allclose(np.diag(g), 1.0)
    assert np.all(np.abs(g) <= 1 + 1e-9)
    # only ranks of the 2nd channel are used, so a monotone transform of it
    # shouldn't change anything
    y = x.copy()
    y[1] = np.exp(y[1])
    np.testing.assert_allclose(ms.gini_corr(y)[0, 1], g[0, 1])


def test_gini_asymmetry():
    x = _x()
    a = ms.asymmetry.asymmetry_matrix(x)
    assert np.isfinite(a).all()
    np.testing.assert_allclose(a, -a.T)
    assert np.abs(a).max() > 0


def test_one_shot_flags_outlier_step():
    x = _x(n=100)
    clean = ms.one_shot.one_shot_score(x)
    x[:, -1] = [6.0, -6.0, 6.0]
    assert ms.one_shot.one_shot_score(x) > clean
    windows = np.stack([_x(s, n=50) for s in range(4)])
    assert ms.one_shot.one_shot_scores(windows).shape == (4,)


def test_structural_peaks_at_change():
    rng = np.random.default_rng(1)
    feats = rng.normal(size=(300, 2))
    feats[150:] += 2.0
    # use the covariance from before the change, the full-series one includes
    # the shift and then the shift hardly counts
    s = ms.structural_scores(feats, m=30, covariance=ms.long_run_covariance(feats[:150]))
    assert abs(int(np.argmax(s)) + 30 - 150) <= 5


def test_paradigm_detects_distribution_change():
    rng = np.random.default_rng(2)
    ref = rng.normal(size=(200, 2))
    same = ms.paradigm_score(ref, rng.normal(size=(100, 2)))["combined"]
    shifted = ms.paradigm_score(ref, rng.normal(size=(100, 2)) * 3)["combined"]
    assert shifted > same


def test_feature_map_adapters_plug_into_ts_aida():
    X = _x(n=800)
    X[:, 400:440] = np.random.default_rng(3).normal(size=(3, 40))  # channels decouple
    common = dict(n_subsamples=30, window_min=30, window_max=40, m_min=15, m_max=20, random_state=0)
    for kw in (dict(feature_map=ms.pearson_dependence_feature_map()),
               dict(feature_map=ms.gini_dependence_feature_map()),
               dict(feature_map=ms.gini_asymmetry_feature_map()),
               dict(scorer=ms.pearson_one_shot_scorer()),
               dict(scorer=ms.gini_asymmetry_scorer())):
        s = ts_aida_score(X, **common, **kw)
        assert np.isfinite(s[~np.isnan(s)]).all() and (~np.isnan(s)).sum() > 400
    s = ts_aida_score(X, feature_map=ms.pearson_dependence_feature_map(), **common)
    assert np.nanargmax(s) in range(360, 480)
