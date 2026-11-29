# properties of the cross-phase features
import numpy as np

from tsaida.transforms.dft_cross_phase import cross_spectrum, dft_cross_phase_feature_map
from tsaida.dft import dft_feature_map


def _window(seed=0, d=3, w=64):
    rng = np.random.default_rng(seed)
    t = np.arange(w)
    common = np.sin(2 * np.pi * 5 * t / w) + 0.5 * np.sin(2 * np.pi * 11 * t / w + 1.0)
    return common + 0.3 * rng.standard_normal((d, w))


def test_common_shift_cancels():
    X = _window()
    for s in (1, 7, 30):
        Xs = np.roll(X, s, axis=1)
        assert np.allclose(cross_spectrum(Xs), cross_spectrum(X))
        for norm in ("raw", "sqrt", "unit"):
            fm = dft_cross_phase_feature_map(top_k=3, norm=norm)
            assert np.allclose(fm(Xs), fm(X))


def test_lag_rotates_by_2pi_f_l_over_w():
    X = _window()
    w = X.shape[1]
    f = np.arange(1, w // 2 + 1)
    for lag in (1, 3, 10):
        Xl = X.copy()
        Xl[2] = np.roll(X[2], lag)
        C0 = cross_spectrum(X, pairs=[(0, 2)])[0]
        C1 = cross_spectrum(Xl, pairs=[(0, 2)])[0]
        assert np.allclose(C1, C0 * np.exp(2j * np.pi * f * lag / w))
        assert np.allclose(np.abs(C1), np.abs(C0))
        # magnitude spectrum blind, cross-phase not
        assert np.allclose(dft_feature_map()(Xl), dft_feature_map()(X))
        assert not np.allclose(dft_cross_phase_feature_map(top_k=3)(Xl), dft_cross_phase_feature_map(top_k=3)(X))
        # the unlagged pair (0,1) is untouched
        assert np.allclose(cross_spectrum(Xl, pairs=[(0, 1)]), cross_spectrum(X, pairs=[(0, 1)]))


def test_blind_lag():
    # f*l/w integer -> rotation by 2 pi, can't be seen
    X = _window()
    w = X.shape[1]
    Xl = X.copy()
    Xl[1] = np.roll(X[1], w)  # trivially blind
    fm = dft_cross_phase_feature_map(top_k=3)
    assert np.allclose(fm(Xl), fm(X))


def test_norms():
    X = _window()
    unit = dft_cross_phase_feature_map(top_k=None, norm="unit")(X).reshape(2, -1)
    assert np.allclose(np.hypot(unit[0], unit[1]), 1.0)
    sq = dft_cross_phase_feature_map(top_k=None, norm="sqrt")(X).reshape(2, -1)
    C = cross_spectrum(X).reshape(-1)
    assert np.allclose(np.hypot(sq[0], sq[1]), np.sqrt(np.abs(C)))
    k3 = dft_cross_phase_feature_map(top_k=3)(X).reshape(2, 3, -1)
    assert ((k3 != 0).any(axis=(0, 1))).sum() == 3
