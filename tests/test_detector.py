import numpy as np
import pytest

from tsaida import TSAIDA, aida_score, evaluate, isolation_moments


def _series(rng, d=2, T=2000):
    t = np.arange(T)
    return np.vstack([np.sin(2 * np.pi * t / (25 + 9 * j)) + 0.1 * rng.normal(size=T) for j in range(d)])


def _small(**kw):
    return TSAIDA(window_min=20, window_max=80, top_k=10, n_subsamples=40, random_state=0, **kw)


def test_detector_flags_injected_anomaly():
    rng = np.random.default_rng(0)
    X = _series(rng)
    train, test = X[:, :1000], X[:, 1000:].copy()
    labels = np.zeros(test.shape[1], dtype=bool)
    labels[500:540] = True
    test[:, 500:540] = 0.5 * rng.normal(size=(2, 40))  # pattern break: noise instead of the cycle

    det = _small(fpr=0.01).fit(train)
    scores = det.score(test)
    assert scores.shape == (test.shape[1],) and np.isfinite(scores).all()
    m = evaluate(det.train_scores_, scores, labels, alpha=0.01)
    assert m["roc_auc"] > 0.9 and m["pr_auc"] > 0.5, m
    assert m["recall_e"] == 1.0
    assert det.predict(test)[500:540].any()


def test_detector_is_deterministic_and_accepts_1d():
    rng = np.random.default_rng(1)
    x = _series(rng, d=1)[0]
    a = _small().fit(x[:1000]).score(x[1000:])
    b = _small().fit(x[:1000]).score(x[1000:])
    np.testing.assert_array_equal(a, b)
    for method in ("empirical", "pot", "cusum", "rolling"):
        assert _small().fit(x[:1000]).alarms(x[1000:], method=method).dtype == bool


def test_detector_errors():
    rng = np.random.default_rng(2)
    X = _series(rng)
    with pytest.raises(RuntimeError):
        _small().score(X)
    det = _small().fit(X[:, :1000])
    with pytest.raises(ValueError):
        det.score(X[:1, 1000:])
    with pytest.warns(UserWarning):
        _small().fit(X[:, :60])  # shorter than window_max


def test_isolation_moments_and_static_aida():
    e, v = isolation_moments([0.0, 1.0, 2.0, 10.0])
    assert e > 1.0 and v > 0.0
    rng = np.random.default_rng(3)
    pts = rng.normal(size=(300, 2))
    pts[0] = [8.0, 8.0]
    s = aida_score(pts, random_state=0)
    assert np.argmax(s) == 0
