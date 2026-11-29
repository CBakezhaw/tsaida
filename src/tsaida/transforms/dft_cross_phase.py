"""Relative phase between channels: Re/Im of the cross-spectrum
C_ij(f) = X_i(f) conj(X_j(f)) at the strongest bins.

The magnitude spectrum can't see one channel lagging another. C_ij can:
a common shift of all channels cancels out, a lag l in channel j rotates
C_ij(f) by exp(2 pi i f l / w). Re/Im instead of the angle so there's no
wrap-around at +-pi.

norm: "raw" (C itself), "sqrt" (C / sqrt|C|, same units as the magnitude
spectrum) or "unit" (only the phase).
DC is dropped (no phase). A lag is invisible at f when f*l/w is an integer,
so better to keep a few bins than one.
"""

import numpy as np

from tsaida.dft import _select_top, _validate_threshold_args, apply_taper

_NORMS = ("raw", "sqrt", "unit")


def _pair_index(d, pairs):
    if pairs is None:
        i, j = np.triu_indices(d, k=1)
        return i, j
    pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
    return pairs[:, 0], pairs[:, 1]


def cross_spectrum(window, pairs=None, taper=None):
    """(d, w) -> (n_pairs, n_freq - 1) complex, DC dropped"""
    window = apply_taper(np.asarray(window, dtype=float), taper)
    coeffs = np.fft.rfft(window, axis=1)[:, 1:]
    i, j = _pair_index(window.shape[0], pairs)
    return coeffs[i] * np.conj(coeffs[j])


def _normalise(C, norm, eps):
    if norm == "raw":
        return C
    mag = np.abs(C)
    safe = np.where(mag > eps, mag, 1.0)
    if norm == "sqrt":
        out = C / np.sqrt(safe)
    elif norm == "unit":
        out = C / safe
    else:
        raise ValueError(f"unknown norm {norm!r}, expected one of {_NORMS}")
    return np.where(mag > eps, out, 0.0)


def _cross_phase_vector(window, top_k, norm, pairs, taper, eps):
    C = cross_spectrum(window, pairs, taper)
    if C.shape[0] == 0:
        return np.zeros(0)
    if top_k is not None and top_k < C.shape[1]:
        power = np.abs(C).sum(axis=0)
        keep = np.zeros(C.shape[1], bool)
        keep[np.argsort(power)[::-1][:top_k]] = True
        C = np.where(keep[None, :], C, 0.0)
    C = _normalise(C, norm, eps)
    return np.concatenate([C.real.reshape(-1), C.imag.reshape(-1)])


def dft_cross_phase_feature_map(top_k=3, norm="sqrt", pairs=None, taper=None, eps=1e-12):
    """Re and Im of the cross-spectra, top_k bins by total cross power (None = all)."""
    if norm not in _NORMS:
        raise ValueError(f"unknown norm {norm!r}, expected one of {_NORMS}")
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be at least 1")

    def feature_map(window):
        return _cross_phase_vector(window, top_k, norm, pairs, taper, eps)

    return feature_map


def dft_plus_cross_phase_feature_map(mag_top_k=None, phase_top_k=3, norm="sqrt", weight=1.0,
                                     pairs=None, taper=None, eps=1e-12):
    """magnitude spectrum (top mag_top_k) + weight * cross-phase features"""
    _validate_threshold_args(0.0, mag_top_k)
    phase_fm = dft_cross_phase_feature_map(phase_top_k, norm, pairs, taper, eps)

    def feature_map(window):
        w = apply_taper(np.asarray(window, dtype=float), taper)
        mag = np.abs(np.fft.rfft(w, axis=1))
        if mag_top_k is not None:
            mag = _select_top(mag, 0.0, mag_top_k)
        return np.concatenate([mag.reshape(-1), weight * phase_fm(window)])

    return feature_map
