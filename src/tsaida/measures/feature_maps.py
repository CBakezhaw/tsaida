"""Wrap the correlation measures so they can be passed to ts_aida_score.

feature maps: window -> vector (dependence signature, asymmetry matrix),
then the usual Lp distance + isolation score.
scorers: window -> float, skips the distance profile completely.

structural.py and paradigm.py work on a series of per-window features, not
on one window, so they don't fit here.
"""

from functools import partial

import numpy as np

from tsaida.measures import asymmetry as Assymetry, one_shot as One_shot, pearson as Pearson


def _finite_feature_map(signature_fn, h_max):
    def feature_map(window):
        # constant channel -> zero denominator -> nan/inf. Use 0 for inf too,
        # the default fill (1e308) overflows once two of them get subtracted
        return np.nan_to_num(signature_fn(window, h_max=h_max), nan=0.0, posinf=0.0, neginf=0.0)

    return feature_map


def pearson_dependence_feature_map(h_max=0):
    return _finite_feature_map(Pearson.dependence_signature, h_max)


def gini_dependence_feature_map(h_max=0):
    return _finite_feature_map(One_shot.dependence_signature, h_max)


def _finite_scorer(score_fn):
    # the scores call nan_to_num themselves but with the default inf fill,
    # which can square to inf again inside np.linalg.norm
    def scorer(window):
        value = float(score_fn(window))
        return 0.0 if not np.isfinite(value) else value

    return scorer


def _vech_without_diagonal(matrix):
    rows, cols = np.triu_indices(matrix.shape[0], k=1)
    return matrix[rows, cols]


def _finite_asymmetry_feature_map(asymmetry_matrix_fn):
    def feature_map(window):
        asymmetry = np.nan_to_num(asymmetry_matrix_fn(window), nan=0.0, posinf=0.0, neginf=0.0)
        return _vech_without_diagonal(asymmetry)  # skew-symmetric, upper triangle is enough

    return feature_map


def gini_asymmetry_feature_map():
    """Gini asymmetry matrix (upper triangle) as a feature map."""
    return _finite_asymmetry_feature_map(Assymetry.asymmetry_matrix)


def gini_asymmetry_scorer():
    return _finite_scorer(Assymetry.asymmetry_score)


def pearson_one_shot_scorer(h_max=0):
    return _finite_scorer(partial(Pearson.one_shot_score, h_max=h_max))


def gini_one_shot_scorer(h_max=0):
    return _finite_scorer(partial(One_shot.one_shot_score, h_max=h_max))
