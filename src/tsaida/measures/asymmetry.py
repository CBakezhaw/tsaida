import numpy as np

from tsaida.measures.gini import gini_corr


def _average_ranks(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(values.size, dtype=float)

    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and sorted_values[end] == sorted_values[start]:
            end += 1

        ranks[order[start:end]] = (start + end + 1) / 2.0
        start = end

    return ranks / values.size


def gini_corr_lagged(window_1, window_2):
    window_1 = np.asarray(window_1, dtype=float)
    window_2 = np.asarray(window_2, dtype=float)

    if window_1.ndim != 2 or window_2.ndim != 2:
        raise ValueError("window_1 and window_2 must be 2D arrays with shape (d, n)")
    if window_1.shape != window_2.shape:
        raise ValueError("window_1 and window_2 must have the same shape")
    if window_1.shape[1] == 0:
        raise ValueError("windows must contain at least one step")

    centered_1 = window_1 - np.mean(window_1, axis=1, keepdims=True)
    ranks_1 = np.apply_along_axis(_average_ranks, 1, window_1)
    ranks_2 = np.apply_along_axis(_average_ranks, 1, window_2)
    centered_ranks_1 = ranks_1 - np.mean(ranks_1, axis=1, keepdims=True)
    centered_ranks_2 = ranks_2 - np.mean(ranks_2, axis=1, keepdims=True)

    base_covariance = centered_1 @ centered_ranks_1.T / window_1.shape[1]
    lagged_covariance = centered_1 @ centered_ranks_2.T / window_1.shape[1]

    with np.errstate(divide="ignore", invalid="ignore"):
        return lagged_covariance[:, np.newaxis, :] / base_covariance[:, :, np.newaxis]


def _validate_window(window):
    window = np.asarray(window, dtype=float)
    if window.ndim != 2:
        raise ValueError("window must be a 2D array with shape (d, n)")
    if window.shape[1] == 0:
        raise ValueError("window must contain at least one step")
    return window


def asymmetry_matrix(window):
    window = _validate_window(window)
    gini = gini_corr(window)
    return gini - gini.T


def asymmetry_score(window):
    asymmetry = np.nan_to_num(asymmetry_matrix(window))
    rows, cols = np.triu_indices(asymmetry.shape[0], k=1)
    return float(np.linalg.norm(asymmetry[rows, cols]))


def lagged_asymmetry_matrix(window, h):
    window = _validate_window(window)
    d, n = window.shape

    if h < 0:
        raise ValueError("h must be non-negative")
    if h >= n:
        raise ValueError("h must be smaller than the number of steps")
    if h == 0:
        return asymmetry_matrix(window)

    paired = np.vstack((window[:, h:], window[:, :-h]))
    paired_gini = gini_corr(paired)
    current_with_lagged = paired_gini[:d, d:]
    lagged_with_current = paired_gini[d:, :d]
    return current_with_lagged - lagged_with_current


def lagged_asymmetry_score(window, h):
    asymmetry = np.nan_to_num(lagged_asymmetry_matrix(window, h))
    return float(np.linalg.norm(asymmetry))


def lagged_asymmetry_profile(window, h_max):
    window = _validate_window(window)
    if h_max < 0:
        raise ValueError("h_max must be non-negative")
    if h_max >= window.shape[1]:
        raise ValueError("h_max must be smaller than the number of steps")

    return np.array(
        [lagged_asymmetry_matrix(window, h) for h in range(h_max + 1)]
    )
