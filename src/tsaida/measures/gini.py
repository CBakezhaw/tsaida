import numpy as np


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



def gini_corr(window):
    window = np.asarray(window, dtype=float)

    if window.ndim != 2:
        raise ValueError("window must be a 2D array with shape (d, n)")
    if window.shape[1] == 0:
        raise ValueError("window must contain at least one step")

    centered = window - np.mean(window, axis=1, keepdims=True)
    ranks = np.apply_along_axis(_average_ranks, 1, window)
    centered_ranks = ranks - np.mean(ranks, axis=1, keepdims=True)

    covariance = centered @ centered_ranks.T / window.shape[1]
    denominator = np.diag(covariance)[:, np.newaxis]

    with np.errstate(divide="ignore", invalid="ignore"):
        return covariance / denominator
