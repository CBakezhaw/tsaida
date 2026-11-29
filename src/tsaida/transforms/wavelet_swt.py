"""Stationary wavelet transform (pywt.swt) feature map.

wavedec runs into boundary effects quickly on short windows (we couldn't
go past level 3), swt doesn't decimate so it doesn't have that problem.
Downside: the vector is (level + 1) * w per channel, so thresholding
matters more. swt needs len % 2**level == 0, so windows get edge-padded.
"""

import numpy as np

from tsaida._optional import lazy_module
from tsaida.dft import _select_top, _validate_threshold_args

pywt = lazy_module("pywt", "PyWavelets", "transforms")


def wavelet_swt_feature_map(wavelet="db4", level=2, threshold_ratio=0.0, top_k=None):
    """No level=None here: swt_max_level grows with the window length, which would
    make the feature length depend on w.
    """
    _validate_threshold_args(threshold_ratio, top_k)
    if level < 1:
        raise ValueError("level must be at least 1")

    def feature_map(window):
        window = np.asarray(window, dtype=float)
        d, w = window.shape
        pad = (-w) % (2 ** level)
        if pad:
            window = np.pad(window, ((0, 0), (0, pad)), mode="edge")

        per_channel = []
        for ch in range(d):
            coeffs = pywt.swt(window[ch], wavelet, level=level, trim_approx=True)
            per_channel.append(np.concatenate(coeffs))
        spectrum = np.stack(per_channel)

        if top_k is not None or threshold_ratio > 0.0:
            spectrum = _select_top(np.abs(spectrum), threshold_ratio, top_k) * np.sign(spectrum)
        return spectrum.reshape(-1)

    return feature_map
