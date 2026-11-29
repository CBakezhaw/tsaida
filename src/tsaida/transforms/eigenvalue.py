"""Eigenvalue spectrum of the channel correlation matrix as features.

Gini correlation isn't symmetric so the eigenvalues can be complex, we
return real and imag parts (imag = 0 for Pearson). Sorted by |lambda| since
eigenvalues have no channel identity. top_k keeps the largest ones.

eigenvalue_random_signature_feature_map: spectra of sliding sub-windows form
a path, which goes into the random signature.
"""

import numpy as np

from tsaida.transforms.random_signature import random_signature_feature_map
from tsaida.measures.gini import gini_corr
from tsaida.measures.pearson import pearson_corr

_CORRELATION_FNS = {"gini": gini_corr, "pearson": pearson_corr}


def _correlation_eigenvalues(window, correlation, top_k=None):
    """(real, imag) sorted by |lambda|, cut to top_k"""
    if correlation not in _CORRELATION_FNS:
        raise ValueError("correlation must be 'gini' or 'pearson'")

    corr = _CORRELATION_FNS[correlation](window)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)

    if correlation == "pearson":
        # symmetric -> eigvalsh
        eigenvalues = np.linalg.eigvalsh(corr)[::-1]
        real, imag = eigenvalues, np.zeros_like(eigenvalues)
    else:
        eigenvalues = np.linalg.eigvals(corr)
        order = np.argsort(-np.abs(eigenvalues))
        eigenvalues = eigenvalues[order]
        real, imag = eigenvalues.real, eigenvalues.imag

    if top_k is not None:
        real, imag = real[:top_k], imag[:top_k]
    return real, imag


def eigenvalue_spectrum_feature_map(correlation="gini", top_k=None):

    def feature_map(window):
        real, imag = _correlation_eigenvalues(window, correlation, top_k=top_k)
        return np.concatenate([real, imag])

    return feature_map


def _eigenvalue_path(window, correlation, corr_window, stride, top_k):
    """(2k, n_positions), one spectrum per sub-window"""
    window = np.asarray(window, dtype=float)
    w = window.shape[1]

    columns = [
        np.concatenate(_correlation_eigenvalues(window[:, start:start + corr_window], correlation, top_k=top_k))
        for start in range(0, w - corr_window + 1, stride)
    ]
    return np.array(columns).T


def eigenvalue_random_signature_feature_map(
    correlation="gini", corr_window=10, stride=5, top_k=None, state_dim=16, scale=None, random_state=None,
):
    """needs at least 2 sub-window positions in w"""
    signature_map = random_signature_feature_map(state_dim=state_dim, scale=scale, random_state=random_state)

    def feature_map(window):
        path = _eigenvalue_path(window, correlation, corr_window, stride, top_k)
        return signature_map(path)

    return feature_map
