import numpy as np

from tsaida.measures.gini import gini_corr


def _validate_features(features, name):
    features = np.asarray(features, dtype=float)
    if features.ndim != 2:
        raise ValueError(f"{name} must be a 2D array with shape (t, p)")
    if features.shape[0] == 0:
        raise ValueError(f"{name} must contain at least one observation")
    return np.nan_to_num(features)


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


def _standardize(reference, recent):
    center = np.mean(reference, axis=0, keepdims=True)
    ddof = 1 if reference.shape[0] > 1 else 0
    scale = np.std(reference, axis=0, ddof=ddof, keepdims=True)
    scale = np.where(scale == 0, 1.0, scale)
    return (reference - center) / scale, (recent - center) / scale


def _median_bandwidth(values):
    if values.shape[0] < 2:
        return 1.0
    sq_distances = _squared_distances(values, values)
    distances = np.sqrt(sq_distances[np.triu_indices(values.shape[0], k=1)])
    distances = distances[distances > 0]
    if distances.size == 0:
        return 1.0
    return float(np.median(distances))


def _squared_distances(x, y):
    x_norm = np.sum(x * x, axis=1)[:, np.newaxis]
    y_norm = np.sum(y * y, axis=1)[np.newaxis, :]
    return np.maximum(x_norm + y_norm - 2.0 * x @ y.T, 0.0)


def _gaussian_kernel(x, y, bandwidth):
    if bandwidth <= 0:
        raise ValueError("bandwidth must be positive")
    return np.exp(-_squared_distances(x, y) / (2.0 * bandwidth * bandwidth))


def mmd2(reference, recent, bandwidth=None, standardize=True, unbiased=False):
    reference = _validate_features(reference, "reference")
    recent = _validate_features(recent, "recent")
    if reference.shape[1] != recent.shape[1]:
        raise ValueError("reference and recent must have the same number of features")

    if standardize:
        reference, recent = _standardize(reference, recent)
    if bandwidth is None:
        bandwidth = _median_bandwidth(np.vstack((reference, recent)))

    k_xx = _gaussian_kernel(reference, reference, bandwidth)
    k_yy = _gaussian_kernel(recent, recent, bandwidth)
    k_xy = _gaussian_kernel(reference, recent, bandwidth)

    if unbiased:
        if reference.shape[0] < 2 or recent.shape[0] < 2:
            raise ValueError("unbiased MMD requires at least two observations per sample")
        xx = (np.sum(k_xx) - np.trace(k_xx)) / (reference.shape[0] * (reference.shape[0] - 1))
        yy = (np.sum(k_yy) - np.trace(k_yy)) / (recent.shape[0] * (recent.shape[0] - 1))
    else:
        xx = np.mean(k_xx)
        yy = np.mean(k_yy)

    return float(max(xx + yy - 2.0 * np.mean(k_xy), 0.0))


def paradigm_marginal(reference, recent, bandwidth=None, standardize=True, unbiased=False):
    return mmd2(
        reference,
        recent,
        bandwidth=bandwidth,
        standardize=standardize,
        unbiased=unbiased,
    )


def _dynamic_pairs(features):
    if features.shape[0] < 2:
        raise ValueError("dynamic score requires at least two observations")
    return np.hstack((features[:-1], features[1:]))


def paradigm_dynamic(reference, recent, bandwidth=None, standardize=True, unbiased=False):
    reference = _validate_features(reference, "reference")
    recent = _validate_features(recent, "recent")
    return mmd2(
        _dynamic_pairs(reference),
        _dynamic_pairs(recent),
        bandwidth=bandwidth,
        standardize=standardize,
        unbiased=unbiased,
    )


def paradigm_score(
    reference,
    recent,
    bandwidth=None,
    dynamic_bandwidth=None,
    dynamic_weight=1.0,
    standardize=True,
    unbiased=False,
):
    marginal = paradigm_marginal(
        reference,
        recent,
        bandwidth=bandwidth,
        standardize=standardize,
        unbiased=unbiased,
    )
    dynamic = paradigm_dynamic(
        reference,
        recent,
        bandwidth=dynamic_bandwidth,
        standardize=standardize,
        unbiased=unbiased,
    )
    return {
        "marginal": marginal,
        "dynamic": dynamic,
        "combined": marginal + dynamic_weight * dynamic,
    }
