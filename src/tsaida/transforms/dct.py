"""DCT-II feature map (|coefficients|), same idea as dft_feature_map.
dct_denoise does the inverse for use with compose().
"""

import numpy as np

from tsaida._optional import lazy_module
from tsaida.dft import _select_top, _validate_threshold_args, apply_taper

_scipy_fft = lazy_module("scipy.fft", "scipy", "transforms")


def dct_feature_map(threshold_ratio=0.0, top_k=None, taper=None):
    _validate_threshold_args(threshold_ratio, top_k)

    def feature_map(window):
        window = np.asarray(window, dtype=float)
        window = apply_taper(window, taper)
        spectrum = np.abs(_scipy_fft.dct(window, type=2, norm="ortho", axis=1))
        if top_k is not None or threshold_ratio > 0.0:
            spectrum = _select_top(spectrum, threshold_ratio, top_k)
        return spectrum.reshape(-1)

    return feature_map


def dct_denoise(threshold_ratio=0.0, top_k=None):
    _validate_threshold_args(threshold_ratio, top_k)

    def transform(window):
        window = np.asarray(window, dtype=float)
        coeffs = _scipy_fft.dct(window, type=2, norm="ortho", axis=1)
        magnitude = np.abs(coeffs)

        if top_k is not None or threshold_ratio > 0.0:
            flat_mag = magnitude.reshape(-1)
            if top_k is not None:
                n_keep = max(1, min(int(top_k), flat_mag.size))
            else:
                n_keep = max(1, int(np.ceil((1.0 - threshold_ratio) * flat_mag.size)))
            if n_keep < flat_mag.size:
                cutoff = np.partition(flat_mag, flat_mag.size - n_keep)[flat_mag.size - n_keep]
                coeffs = np.where(magnitude >= cutoff, coeffs, 0.0)

        return _scipy_fft.idct(coeffs, type=2, norm="ortho", axis=1)

    return transform
