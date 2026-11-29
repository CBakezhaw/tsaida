"""Wavelet (DWT) feature map for ts_aida_score.

Unlike the DFT magnitudes this keeps some time localisation, so it might do
better on short bursts / steps inside a window. Each channel is decomposed
with pywt.wavedec and the bands are concatenated. Thresholding (top_k or
threshold_ratio) zeroes the smallest |coefficients|, like the DFT version.
"""

import numpy as np

from tsaida._optional import lazy_module
from tsaida.dft import _select_top, _validate_threshold_args

pywt = lazy_module("pywt", "PyWavelets", "transforms")


def wavelet_feature_map(wavelet="db4", level=None, mode="symmetric", threshold_ratio=0.0, top_k=None):
    """level=None uses pywt.dwt_max_level for the window length, capped at 4.
    threshold_ratio / top_k: same as dft_feature_map, pass at most one.
    """
    _validate_threshold_args(threshold_ratio, top_k)

    def feature_map(window):
        window = np.asarray(window, dtype=float)
        d, w = window.shape
        lvl = level if level is not None else min(4, pywt.dwt_max_level(w, pywt.Wavelet(wavelet).dec_len))
        lvl = max(lvl, 1)

        per_channel = []
        for ch in range(d):
            coeffs = pywt.wavedec(window[ch], wavelet, mode=mode, level=lvl)
            per_channel.append(np.concatenate(coeffs))
        spectrum = np.stack(per_channel)

        if top_k is not None or threshold_ratio > 0.0:
            spectrum = _select_top(np.abs(spectrum), threshold_ratio, top_k) * np.sign(spectrum)
        return spectrum.reshape(-1)

    return feature_map
