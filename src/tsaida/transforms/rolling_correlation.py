"""Rolling correlation path + random signature.

A correlation matrix is static, so slide a sub-window over the window,
take the correlation (upper triangle) at each step and treat that sequence
as a path for random_signature_from_path.
"""

import numpy as np

from tsaida.transforms.random_signature import _RandomMatrixCache, random_signature_from_path
from tsaida.measures.gini import gini_corr
from tsaida.measures.pearson import pearson_corr

_CORR_FNS = {"pearson": pearson_corr, "gini": gini_corr}


def rolling_correlation_path(window, sub_window, step, kind="pearson"):
    window = np.asarray(window, dtype=float)
    d, w = window.shape
    if sub_window > w:
        raise ValueError("sub_window cannot exceed the window length")
    corr_fn = _CORR_FNS[kind]
    rows, cols = np.triu_indices(d, k=1)

    columns = []
    start = 0
    while start + sub_window <= w:
        corr = np.nan_to_num(corr_fn(window[:, start:start + sub_window]), nan=0.0, posinf=0.0, neginf=0.0)
        columns.append(corr[rows, cols])
        start += step

    if not columns:
        # window too short for one sub-window, just use the whole thing
        corr = np.nan_to_num(corr_fn(window), nan=0.0, posinf=0.0, neginf=0.0)
        columns.append(corr[rows, cols])

    return np.stack(columns, axis=1)


def correlation_random_signature_feature_map(
    kind="pearson", sub_window=20, step=5, state_dim=16, scale=None, random_state=None
):
    """feature_map: random signature of the rolling correlation path"""
    if kind not in _CORR_FNS:
        raise ValueError("kind must be 'pearson' or 'gini'")

    matrices = _RandomMatrixCache(state_dim, scale, random_state)

    def feature_map(window):
        path = rolling_correlation_path(window, sub_window, step, kind=kind)
        return random_signature_from_path(path, _matrices=matrices)

    return feature_map
