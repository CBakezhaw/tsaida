"""DFT magnitude features for TS-AIDA.

dft_reference_distance: "Fourier thresholding" (thesis Alg. 6). For every
reference window i keep the top k bins of its own spectrum (over all
channels) and compare every other window to it on those bins only:

    d(i, j) = Lp( T(F_i * 1[S_i]), T(F_j * 1[S_i]) )

Not symmetric, so it goes in ts_aida_score(profile_distance=...).

dft_feature_map: every window thresholded on its own spectrum and the other
bins set to 0, one shared symmetric distance matrix. Same as the above when
there is no thresholding.

metric picks T: "magnitude" (any p), "log_spectral_l2" (p=2),
"wasserstein1" (p=1) or "hellinger" (p=2).
taper="hann" for less leakage on short windows.
"""

import numpy as np

_TAPERS = {"hann": np.hanning}


def _normalise(spectrum, eps):
    totals = spectrum.sum(axis=-1, keepdims=True)
    return spectrum / np.where(totals > eps, totals, eps)


_TRANSFORMS = {
    "magnitude": lambda s: s,
    "log_spectral_l2": lambda s: np.log(s + 1e-6),
    "wasserstein1": lambda s: np.cumsum(_normalise(s, 1e-12), axis=-1),
    "hellinger": lambda s: np.sqrt(_normalise(s, 1e-12)),
}

METRICS = tuple(_TRANSFORMS)


def apply_taper(window, taper):
    if taper is None:
        return window
    try:
        taper_fn = _TAPERS[taper]
    except KeyError:
        raise ValueError(f"unknown taper {taper!r}, expected one of {sorted(_TAPERS)}")
    return window * taper_fn(window.shape[1])[np.newaxis, :]


def _top_mask(spectrum, threshold_ratio, top_k):
    """top_k entries (or top 1 - threshold_ratio fraction), ties at the cutoff kept"""
    flat = spectrum.reshape(-1)
    if top_k is not None:
        n_keep = max(1, min(int(top_k), flat.size))
    else:
        n_keep = max(1, int(np.ceil((1.0 - threshold_ratio) * flat.size)))

    if n_keep >= flat.size:
        return np.ones(spectrum.shape, dtype=bool)
    cutoff = np.partition(flat, flat.size - n_keep)[flat.size - n_keep]
    return spectrum >= cutoff


def _select_top(spectrum, threshold_ratio, top_k):
    return np.where(_top_mask(spectrum, threshold_ratio, top_k), spectrum, 0.0)


def _validate_threshold_args(threshold_ratio, top_k):
    if top_k is not None and threshold_ratio:
        raise ValueError("pass at most one of threshold_ratio, top_k")
    if top_k is None and not (0.0 <= threshold_ratio < 1.0):
        raise ValueError("threshold_ratio must be in [0, 1)")
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be at least 1")


def _validate_metric_taper(metric, taper):
    if metric not in _TRANSFORMS:
        raise ValueError(f"unknown metric {metric!r}, expected one of {sorted(_TRANSFORMS)}")
    if taper is not None and taper not in _TAPERS:
        raise ValueError(f"unknown taper {taper!r}, expected one of {sorted(_TAPERS)}")


def dft_reference_distance(top_k=None, threshold_ratio=0.0, taper=None, metric="magnitude"):
    """Fourier-thresholded distance, returns distance(windows, p) -> (m, m)
    for ts_aida_score(profile_distance=...). windows is (m, d, w), row i is
    compared on window i's own top bins.
    """
    _validate_threshold_args(threshold_ratio, top_k)
    _validate_metric_taper(metric, taper)
    transform = _TRANSFORMS[metric]
    thresholded = top_k is not None or threshold_ratio > 0.0

    def distance(windows, p):
        windows = np.asarray(windows, dtype=float)
        if taper is not None:
            windows = windows * _TAPERS[taper](windows.shape[2])[np.newaxis, np.newaxis, :]
        spectra = np.abs(np.fft.rfft(windows, axis=2))  # (m, d, bins)
        m = spectra.shape[0]

        out = np.empty((m, m), dtype=float)
        for i in range(m):
            kept = spectra * _top_mask(spectra[i], threshold_ratio, top_k) if thresholded else spectra
            feats = transform(kept).reshape(m, -1)
            diff = np.abs(feats - feats[i])
            out[i] = np.max(diff, axis=1) if np.isinf(p) else np.sum(diff ** p, axis=1) ** (1.0 / p)
        return out

    return distance


def dft_feature_map(top_k=None, threshold_ratio=0.0, taper=None, metric="magnitude"):
    """(d, w) window -> flattened magnitude spectrum, each window thresholded on its own."""
    _validate_threshold_args(threshold_ratio, top_k)
    _validate_metric_taper(metric, taper)
    transform = _TRANSFORMS[metric]

    def feature_map(window):
        window = apply_taper(np.asarray(window, dtype=float), taper)
        spectrum = np.abs(np.fft.rfft(window, axis=1))
        if top_k is not None or threshold_ratio > 0.0:
            spectrum = _select_top(spectrum, threshold_ratio, top_k)
        return transform(spectrum).reshape(-1)

    return feature_map


def dft_denoise(top_k=None, threshold_ratio=0.0):
    """DFT, drop the small terms, inverse DFT. Same shape out, use with compose()."""
    _validate_threshold_args(threshold_ratio, top_k)

    def transform(window):
        window = np.asarray(window, dtype=float)
        coeffs = np.fft.rfft(window, axis=1)
        if top_k is not None or threshold_ratio > 0.0:
            coeffs = np.where(_top_mask(np.abs(coeffs), threshold_ratio, top_k), coeffs, 0.0)
        return np.fft.irfft(coeffs, n=window.shape[1], axis=1)

    return transform
