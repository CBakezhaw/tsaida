"""Rolling Gini asymmetry path + random signature.

Same idea as rolling_correlation.py, but each sub-window gives the
asymmetry matrix gini_corr - gini_corr.T instead of the correlation matrix.
Only the upper triangle is kept since the matrix is skew-symmetric.

(There used to be a Pearson option here too, but Pearson correlation is
symmetric so its asymmetry matrix is always zero.)
"""

import numpy as np

from tsaida.transforms.random_signature import _RandomMatrixCache, random_signature_from_path
from tsaida.measures.asymmetry import asymmetry_matrix as gini_asymmetry_matrix


def rolling_asymmetry_path(window, sub_window, step):
    window = np.asarray(window, dtype=float)
    d, w = window.shape
    if sub_window > w:
        raise ValueError("sub_window cannot exceed the window length")
    rows, cols = np.triu_indices(d, k=1)

    columns = []
    start = 0
    while start + sub_window <= w:
        asymmetry = np.nan_to_num(gini_asymmetry_matrix(window[:, start:start + sub_window]), nan=0.0, posinf=0.0, neginf=0.0)
        columns.append(asymmetry[rows, cols])
        start += step

    if not columns:
        # window too short for one sub-window, just use the whole thing
        asymmetry = np.nan_to_num(gini_asymmetry_matrix(window), nan=0.0, posinf=0.0, neginf=0.0)
        columns.append(asymmetry[rows, cols])

    return np.stack(columns, axis=1)


def asymmetry_random_signature_feature_map(sub_window=20, step=5, state_dim=16, scale=None, random_state=None):
    """feature_map: random signature of the rolling Gini asymmetry path."""
    matrices = _RandomMatrixCache(state_dim, scale, random_state)

    def feature_map(window):
        path = rolling_asymmetry_path(window, sub_window, step)
        return random_signature_from_path(path, _matrices=matrices)

    return feature_map
