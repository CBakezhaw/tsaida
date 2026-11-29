import numpy as np

from tsaida.measures.gini import gini_corr


def _validate_window(window):
    window = np.asarray(window, dtype=float)
    if window.ndim != 2:
        raise ValueError("window must be a 2D array with shape (d, n)")
    if window.shape[1] == 0:
        raise ValueError("window must contain at least one step")
    return window


def _lagged_gini_corr(window, h, remove_index=None):
    window = _validate_window(window)
    d, n = window.shape

    if h < 0:
        raise ValueError("h must be non-negative")
    if h >= n:
        raise ValueError("h must be smaller than the number of steps")

    if h == 0:
        if remove_index is None:
            return gini_corr(window)
        mask = np.ones(n, dtype=bool)
        mask[remove_index] = False
        return gini_corr(window[:, mask])

    current_indices = np.arange(h, n)
    lagged_indices = current_indices - h
    if remove_index is not None:
        keep = (current_indices != remove_index) & (lagged_indices != remove_index)
        current_indices = current_indices[keep]
        lagged_indices = lagged_indices[keep]

    if current_indices.size == 0:
        return np.full((d, d), np.nan)

    paired = np.vstack((window[:, current_indices], window[:, lagged_indices]))
    return gini_corr(paired)[:d, d:]


def _vech_without_diagonal(matrix):
    rows, cols = np.triu_indices(matrix.shape[0], k=1)
    return matrix[rows, cols]


def dependence_signature(window, h_max=0, remove_index=None):
    window = _validate_window(window)
    if h_max < 0:
        raise ValueError("h_max must be non-negative")
    if h_max >= window.shape[1]:
        raise ValueError("h_max must be smaller than the number of steps")
    if remove_index is not None and not -window.shape[1] <= remove_index < window.shape[1]:
        raise IndexError("remove_index is out of bounds")

    if remove_index is not None:
        remove_index %= window.shape[1]

    g0 = _lagged_gini_corr(window, 0, remove_index=remove_index)
    symmetric = 0.5 * (g0 + g0.T)
    skew = 0.5 * (g0 - g0.T)

    features = [
        _vech_without_diagonal(symmetric),
        _vech_without_diagonal(skew),
    ]
    for h in range(1, h_max + 1):
        features.append(_lagged_gini_corr(window, h, remove_index=remove_index).ravel())

    return np.concatenate(features)


def _weighted_norm(values, W=None):
    values = np.nan_to_num(np.asarray(values, dtype=float))
    if W is None:
        return float(np.linalg.norm(values))

    W = np.asarray(W, dtype=float)
    if W.ndim == 1:
        if W.shape[0] != values.shape[0]:
            raise ValueError("W has incompatible shape")
        return float(np.sqrt(np.sum(W * values * values)))
    if W.shape != (values.shape[0], values.shape[0]):
        raise ValueError("W has incompatible shape")
    return float(np.sqrt(values @ W @ values))


def one_shot_score(window, h_max=0, remove_index=-1, W=None):
    signature = dependence_signature(window, h_max=h_max)
    deleted_signature = dependence_signature(
        window,
        h_max=h_max,
        remove_index=remove_index,
    )
    return _weighted_norm(signature - deleted_signature, W=W)


def one_shot_scores(windows, h_max=0, remove_index=-1, W=None):
    windows = np.asarray(windows, dtype=float)
    if windows.ndim != 3:
        raise ValueError("windows must be a 3D array with shape (k, d, n)")

    return np.array(
        [
            one_shot_score(window, h_max=h_max, remove_index=remove_index, W=W)
            for window in windows
        ]
    )
