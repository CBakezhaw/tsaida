"""Chebyshev-series feature map.

Each channel is rescaled to x in [-1, 1] and least-squares fitted with
a degree-n Chebyshev series, the coefficients are the features.

Why try this instead of DFT/DCT:
- always n+1 coefficients per channel whatever the window length, and
  coefficient k means the same thing at every length (T1 trend, T2 curvature...)
- no periodic extension, so no leakage at the window edges
- NOT shift invariant. absolute=True drops the signs.

The pinv of the Vandermonde matrix is cached per window length. If
degree >= w we fit degree w-1 and zero-pad.
"""

from functools import lru_cache

import numpy as np
from numpy.polynomial import chebyshev as C

from tsaida.dft import _validate_threshold_args, apply_taper


@lru_cache(maxsize=256)
def _cheb_operators(w, degree):
    """(pinv, vander) for window length w, degree clipped to w - 1"""
    deg_eff = min(int(degree), w - 1)
    x = np.linspace(-1.0, 1.0, w) if w > 1 else np.zeros(1)
    vander = C.chebvander(x, deg_eff)
    pinv = np.linalg.pinv(vander)
    pinv.setflags(write=False)
    vander.setflags(write=False)
    return pinv, vander


def _cheb_coeffs(window, degree):
    d, w = window.shape
    pinv, _ = _cheb_operators(w, degree)
    coeffs = window @ pinv.T
    if coeffs.shape[1] < degree + 1:
        coeffs = np.pad(coeffs, ((0, 0), (0, degree + 1 - coeffs.shape[1])))
    return coeffs


def _keep_mask(magnitude, threshold_ratio, top_k):
    flat = magnitude.reshape(-1)
    if top_k is not None:
        n_keep = max(1, min(int(top_k), flat.size))
    else:
        n_keep = max(1, int(np.ceil((1.0 - threshold_ratio) * flat.size)))
    if n_keep >= flat.size:
        return np.ones_like(magnitude, dtype=bool)
    cutoff = np.partition(flat, flat.size - n_keep)[flat.size - n_keep]
    return magnitude >= cutoff


def _validate_degree(degree):
    if int(degree) != degree or degree < 0:
        raise ValueError("degree must be a non-negative integer")


def chebyshev_feature_map(degree=20, threshold_ratio=0.0, top_k=None, absolute=False,
                          skip_constant=False, taper=None):
    """skip_constant zeroes T0 (the mean) so level shifts are ignored.
    taper is there for symmetry with the DFT, probably not useful here.
    """
    _validate_degree(degree)
    _validate_threshold_args(threshold_ratio, top_k)
    degree = int(degree)

    def feature_map(window):
        window = np.asarray(window, dtype=float)
        window = apply_taper(window, taper)
        coeffs = _cheb_coeffs(window, degree)
        if skip_constant:
            coeffs[:, 0] = 0.0
        magnitude = np.abs(coeffs)
        if top_k is not None or threshold_ratio > 0.0:
            coeffs = np.where(_keep_mask(magnitude, threshold_ratio, top_k), coeffs, 0.0)
        if absolute:
            coeffs = np.abs(coeffs)
        return coeffs.reshape(-1)

    return feature_map


def chebyshev_denoise(degree=20, threshold_ratio=0.0, top_k=None):
    """fit, drop the small coefficients, evaluate back on the grid"""
    _validate_degree(degree)
    _validate_threshold_args(threshold_ratio, top_k)
    degree = int(degree)

    def transform(window):
        window = np.asarray(window, dtype=float)
        w = window.shape[1]
        pinv, vander = _cheb_operators(w, degree)
        coeffs = window @ pinv.T
        if top_k is not None or threshold_ratio > 0.0:
            coeffs = np.where(_keep_mask(np.abs(coeffs), threshold_ratio, top_k), coeffs, 0.0)
        return coeffs @ vander.T

    return transform
