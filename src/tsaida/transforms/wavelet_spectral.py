"""Log / Wasserstein-1 / Hellinger versions of the wavelet feature map,
same idea as the DFT metrics in tsaida.dft but on |wavelet coefficients|.

log:   log(|c| + eps), use p=2
cdf:   per channel normalise to sum 1 and cumsum, use p=1 (= W1)
sqrt:  per channel normalise, sqrt, use p=2 (= sqrt(2) * Hellinger)

Note the "distribution" is over coefficient position, which mixes scale and
location, so it's not quite the same thing as for the DFT.
"""

import numpy as np

from tsaida.dft import _select_top, _validate_threshold_args
from tsaida.transforms.wavelet_cross_channel import _channel_coeffs


def _thresholded_wavelet_magnitude(window, wavelet, level, mode, threshold_ratio, top_k):
    coeffs = _channel_coeffs(np.asarray(window, dtype=float), wavelet, level, mode)
    magnitude = np.abs(coeffs)
    if top_k is not None or threshold_ratio > 0.0:
        magnitude = _select_top(magnitude, threshold_ratio, top_k)
    return magnitude


def wavelet_log_magnitude_feature_map(wavelet="db4", level=None, mode="symmetric", threshold_ratio=0.0, top_k=None, eps=1e-6):
    """log(|c| + eps). Use with p=2."""
    _validate_threshold_args(threshold_ratio, top_k)

    def feature_map(window):
        magnitude = _thresholded_wavelet_magnitude(window, wavelet, level, mode, threshold_ratio, top_k)
        return np.log(magnitude + eps).reshape(-1)

    return feature_map


def wavelet_cdf_feature_map(wavelet="db4", level=None, mode="symmetric", threshold_ratio=0.0, top_k=None, eps=1e-12):
    """CDF of the normalised |c| per channel. Use with p=1."""
    _validate_threshold_args(threshold_ratio, top_k)

    def feature_map(window):
        magnitude = _thresholded_wavelet_magnitude(window, wavelet, level, mode, threshold_ratio, top_k)
        totals = magnitude.sum(axis=1, keepdims=True)
        dist = magnitude / np.where(totals > eps, totals, eps)
        return np.cumsum(dist, axis=1).reshape(-1)

    return feature_map


def wavelet_sqrt_feature_map(wavelet="db4", level=None, mode="symmetric", threshold_ratio=0.0, top_k=None, eps=1e-12):
    """sqrt of the normalised |c| per channel. Use with p=2."""
    _validate_threshold_args(threshold_ratio, top_k)

    def feature_map(window):
        magnitude = _thresholded_wavelet_magnitude(window, wavelet, level, mode, threshold_ratio, top_k)
        totals = magnitude.sum(axis=1, keepdims=True)
        dist = magnitude / np.where(totals > eps, totals, eps)
        return np.sqrt(dist).reshape(-1)

    return feature_map
