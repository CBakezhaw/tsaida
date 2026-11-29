import numpy as np

from tsaida.measures.asymmetry import lagged_asymmetry_matrix
from tsaida.measures.gini import gini_corr


def _validate_feature_series(feature_series):
    feature_series = np.asarray(feature_series, dtype=float)
    if feature_series.ndim != 2:
        raise ValueError("feature_series must be a 2D array with shape (t, p)")
    if feature_series.shape[0] < 2:
        raise ValueError("feature_series must contain at least two observations")
    return np.nan_to_num(feature_series)


def _vech_without_diagonal(matrix):
    rows, cols = np.triu_indices(matrix.shape[0], k=1)
    return matrix[rows, cols]


def _lagged_gini_corr(window, h):
    d, n = window.shape
    if h < 0:
        raise ValueError("h must be non-negative")
    if h >= n:
        raise ValueError("h must be smaller than the number of steps")
    if h == 0:
        return gini_corr(window)

    paired = np.vstack((window[:, h:], window[:, :-h]))
    return gini_corr(paired)[:d, d:]


def dependence_signature(window, h_max=0):
    window = np.asarray(window, dtype=float)
    if window.ndim != 2:
        raise ValueError("window must be a 2D array with shape (d, n)")
    if h_max < 0:
        raise ValueError("h_max must be non-negative")
    if h_max >= window.shape[1]:
        raise ValueError("h_max must be smaller than the number of steps")

    g = _lagged_gini_corr(window, 0)
    symmetric = 0.5 * (g + g.T)
    skew = 0.5 * (g - g.T)
    features = [
        _vech_without_diagonal(symmetric),
        _vech_without_diagonal(skew),
    ]
    for h in range(1, h_max + 1):
        features.append(_lagged_gini_corr(window, h).ravel())
    return np.concatenate(features)


def dependence_signature_series(windows, h_max=0):
    windows = np.asarray(windows, dtype=float)
    if windows.ndim != 3:
        raise ValueError("windows must be a 3D array with shape (k, d, n)")
    return np.array([dependence_signature(window, h_max=h_max) for window in windows])


def _validate_reduced_signature_args(window, h_max):
    window = np.asarray(window, dtype=float)
    if window.ndim != 2:
        raise ValueError("window must be a 2D array with shape (d, n)")
    if h_max < 1:
        raise ValueError("h_max must be at least 1 for a reduced signature (h=1..h_max)")
    if h_max >= window.shape[1]:
        raise ValueError("h_max must be smaller than the number of steps")
    return window


def acf_only_signature(window, h_max):
    """Phi^ACF (thesis 3.3): only the per-channel lag-h Gini autocorrelations,
    h = 1..h_max."""
    window = _validate_reduced_signature_args(window, h_max)
    return np.concatenate([np.diag(_lagged_gini_corr(window, h)) for h in range(1, h_max + 1)])


def acf_only_signature_series(windows, h_max):
    windows = np.asarray(windows, dtype=float)
    if windows.ndim != 3:
        raise ValueError("windows must be a 3D array with shape (k, d, n)")
    return np.array([acf_only_signature(window, h_max=h_max) for window in windows])


def d_only_signature(window, h_max):
    """Phi^D (thesis 3.3): vec(D_h) for h = 1..h_max, D_h = G_h - G_{-h}.
    Only the directional part. D_h isn't (anti)symmetric so we keep all of it."""
    window = _validate_reduced_signature_args(window, h_max)
    return np.concatenate([lagged_asymmetry_matrix(window, h).ravel() for h in range(1, h_max + 1)])


def d_only_signature_series(windows, h_max):
    windows = np.asarray(windows, dtype=float)
    if windows.ndim != 3:
        raise ValueError("windows must be a 3D array with shape (k, d, n)")
    return np.array([d_only_signature(window, h_max=h_max) for window in windows])


def long_run_covariance(feature_series, bandwidth=None, ridge=1e-6):
    feature_series = _validate_feature_series(feature_series)
    observations, dimension = feature_series.shape
    centered = feature_series - np.mean(feature_series, axis=0, keepdims=True)

    if bandwidth is None:
        bandwidth = min(observations - 1, max(0, int(np.sqrt(observations))))
    if bandwidth < 0:
        raise ValueError("bandwidth must be non-negative")

    covariance = centered.T @ centered / observations
    for lag in range(1, min(bandwidth, observations - 1) + 1):
        weight = 1.0 - lag / (bandwidth + 1.0)
        gamma = centered[lag:].T @ centered[:-lag] / observations
        covariance += weight * (gamma + gamma.T)

    scale = np.trace(covariance) / dimension if dimension else 1.0
    return covariance + ridge * max(scale, 1.0) * np.eye(dimension)


def structural_score(feature_series, m, tau, covariance=None, inv_covariance=None, bandwidth=None, ridge=1e-6):
    feature_series = _validate_feature_series(feature_series)
    if m <= 0:
        raise ValueError("m must be positive")
    if tau < m or tau + m > feature_series.shape[0]:
        raise ValueError("tau must leave m observations on both sides")

    before = np.mean(feature_series[tau - m:tau], axis=0)
    after = np.mean(feature_series[tau:tau + m], axis=0)
    diff = after - before

    if inv_covariance is None:
        if covariance is None:
            covariance = long_run_covariance(feature_series, bandwidth=bandwidth, ridge=ridge)
        else:
            covariance = np.asarray(covariance, dtype=float)
        inv_covariance = np.linalg.pinv(covariance)

    solved = inv_covariance @ diff
    return float((m / 2.0) * diff @ solved)


def structural_scores(feature_series, m, covariance=None, bandwidth=None, ridge=1e-6):
    feature_series = _validate_feature_series(feature_series)
    if 2 * m > feature_series.shape[0]:
        raise ValueError("feature_series must contain at least 2 * m observations")

    if covariance is None:
        covariance = long_run_covariance(feature_series, bandwidth=bandwidth, ridge=ridge)
    # same covariance for every tau, so only invert once
    inv_covariance = np.linalg.pinv(np.asarray(covariance, dtype=float))

    taus = range(m, feature_series.shape[0] - m + 1)
    return np.array(
        [
            structural_score(
                feature_series,
                m,
                tau,
                inv_covariance=inv_covariance,
            )
            for tau in taus
        ]
    )


def _trailing_covariance_window(feature_series, tau, m, w_cov):
    # the w_cov points just before the before-block
    end = tau - m
    start = max(0, end - w_cov)
    return feature_series[start:end]


def structural_scores_rolling(feature_series, m, w_cov, bandwidth=None, ridge=1e-6):
    """Rolling covariance (thesis 3.5): refit the long-run covariance at each
    tau from the w_cov points before the before-block. NaN while there is no
    history yet."""
    feature_series = _validate_feature_series(feature_series)
    if 2 * m > feature_series.shape[0]:
        raise ValueError("feature_series must contain at least 2 * m observations")

    scores = []
    for tau in range(m, feature_series.shape[0] - m + 1):
        window = _trailing_covariance_window(feature_series, tau, m, w_cov)
        if window.shape[0] < 2:
            scores.append(np.nan)
            continue
        covariance = long_run_covariance(window, bandwidth=bandwidth, ridge=ridge)
        scores.append(
            structural_score(feature_series, m, tau, covariance=covariance, bandwidth=bandwidth, ridge=ridge)
        )
    return np.array(scores)


def _gaussian_kl_zero_mean(cov_candidate, cov_current):
    """KL(N(0, cov_candidate) || N(0, cov_current)) for zero-mean Gaussians."""
    k = cov_candidate.shape[0]
    inv_current = np.linalg.pinv(cov_current)
    trace_term = float(np.trace(inv_current @ cov_candidate))
    sign_c, logdet_c = np.linalg.slogdet(cov_candidate)
    sign_0, logdet_0 = np.linalg.slogdet(cov_current)
    if sign_c <= 0 or sign_0 <= 0:
        return np.inf
    return 0.5 * (trace_term - k + (logdet_0 - logdet_c))


def structural_scores_gated(feature_series, m, w_cov, kl_threshold, bandwidth=None, ridge=1e-6):
    """Gated covariance (thesis 3.5): keep the covariance fixed and only refit
    (from the trailing w_cov points) when the KL divergence to the current one
    is above kl_threshold. Returns (scores, refit_mask)."""
    feature_series = _validate_feature_series(feature_series)
    if 2 * m > feature_series.shape[0]:
        raise ValueError("feature_series must contain at least 2 * m observations")

    scores = []
    refit_mask = []
    current_covariance = None
    for tau in range(m, feature_series.shape[0] - m + 1):
        window = _trailing_covariance_window(feature_series, tau, m, w_cov)
        if window.shape[0] < 2:
            scores.append(np.nan)
            refit_mask.append(False)
            continue

        candidate = long_run_covariance(window, bandwidth=bandwidth, ridge=ridge)
        if current_covariance is None:
            current_covariance = candidate
            refit_mask.append(True)
        else:
            kl = _gaussian_kl_zero_mean(candidate, current_covariance)
            if kl > kl_threshold:
                current_covariance = candidate
                refit_mask.append(True)
            else:
                refit_mask.append(False)

        scores.append(
            structural_score(
                feature_series, m, tau, covariance=current_covariance, bandwidth=bandwidth, ridge=ridge
            )
        )
    return np.array(scores), np.array(refit_mask)


def calibrate_gated_kl_threshold(
    train_feature_series, m, w_cov, target_refit_rate=0.05, bandwidth=None, ridge=1e-6, iters=25
):
    """Bisect kl_threshold so the refit rate on train is <= target_refit_rate
    (same idea as the CUSUM h calibration)."""
    feature_series = _validate_feature_series(train_feature_series)
    if 2 * m > feature_series.shape[0]:
        return np.nan

    def _refit_rate(kl_threshold):
        _, refit_mask = structural_scores_gated(feature_series, m, w_cov, kl_threshold, bandwidth=bandwidth, ridge=ridge)
        return float(np.mean(refit_mask)) if refit_mask.size else np.nan

    lo, hi = 0.0, 1.0
    for _ in range(10):
        rate = _refit_rate(hi)
        if np.isnan(rate) or rate <= target_refit_rate:
            break
        hi *= 2
    best = hi
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        rate = _refit_rate(mid)
        if np.isnan(rate):
            break
        if rate > target_refit_rate:
            lo = mid
        else:
            hi = mid
            best = mid
    return float(best)
