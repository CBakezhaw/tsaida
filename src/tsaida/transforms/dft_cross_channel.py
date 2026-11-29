"""DFT magnitudes + a cross-channel phase alignment term.

The per-channel magnitude spectrum ignores how channels relate to each
other, which is probably why DFT lost to the correlation-based maps on SMD,
PSM and MSL. This adds one number per frequency bin:

    R(f) = (|sum_i X_i(f)|^2 - sum_i |X_i(f)|^2) / sum_i |X_i(f)|^2
         = sum_{i != j} Re(X_i conj(X_j)) / sum_i |X_i|^2

R -> d-1 if all channels are in phase at f, ~0 for random phases, negative
if mostly out of phase. Cheap (no pairwise spectra needed). R = 0 for d = 1.
"""

import numpy as np

from tsaida.dft import _select_top, _validate_threshold_args, apply_taper


def _select_top_signed(values, threshold_ratio, top_k):
    """top-k by |value| but keep the sign (R can be negative)"""
    flat_abs = np.abs(values.reshape(-1))
    if top_k is not None:
        n_keep = max(1, min(int(top_k), flat_abs.size))
    else:
        n_keep = max(1, int(np.ceil((1.0 - threshold_ratio) * flat_abs.size)))
    if n_keep >= flat_abs.size:
        return values
    cutoff = np.partition(flat_abs, flat_abs.size - n_keep)[flat_abs.size - n_keep]
    return np.where(flat_abs >= cutoff, values, 0.0)


def _cross_phase_ratio(coeffs, eps, signed=True):
    """coeffs: (d, n_freq) complex rfft. signed=False gives |R|.
    (the signed version got worse the more weight it got, hence the option)
    """
    d = coeffs.shape[0]
    if d < 2:
        return np.zeros(coeffs.shape[1])
    total_power = np.abs(coeffs.sum(axis=0)) ** 2
    per_channel_power = np.sum(np.abs(coeffs) ** 2, axis=0)
    cross = total_power - per_channel_power
    ratio = cross / np.where(per_channel_power > eps, per_channel_power, eps)
    return ratio if signed else np.abs(ratio)


def dft_cross_only_feature_map(threshold_ratio=0.0, top_k=None, taper=None, eps=1e-12, signed=True):
    """Only R(f)."""
    _validate_threshold_args(threshold_ratio, top_k)

    def feature_map(window):
        window = apply_taper(np.asarray(window, dtype=float), taper)
        coeffs = np.fft.rfft(window, axis=1)
        ratio = _cross_phase_ratio(coeffs, eps, signed)
        if top_k is not None or threshold_ratio > 0.0:
            ratio = _select_top_signed(ratio, threshold_ratio, top_k)
        return ratio

    return feature_map


def _resolve_cross_weight(cross_weight, d):
    """number, or "sqrt_d" / "d" / "5d" to scale with the channel count
    (the magnitude block has d * n_freq entries vs n_freq for R)
    """
    if not isinstance(cross_weight, str):
        return float(cross_weight)
    if cross_weight == "sqrt_d":
        return float(np.sqrt(d))
    if cross_weight == "d":
        return float(d)
    if cross_weight == "5d":
        return 5.0 * d
    raise ValueError(f"unknown cross_weight {cross_weight!r}, expected a number or one of 'sqrt_d'/'d'/'5d'")


def dft_plus_cross_feature_map(threshold_ratio=0.0, top_k=None, taper=None, eps=1e-12, cross_weight=1.0, signed=True):
    """Magnitude spectrum with R(f) appended. top_k / threshold_ratio are
    applied to both parts separately.
    """
    _validate_threshold_args(threshold_ratio, top_k)

    def feature_map(window):
        window = apply_taper(np.asarray(window, dtype=float), taper)
        coeffs = np.fft.rfft(window, axis=1)
        magnitude = np.abs(coeffs)
        if top_k is not None or threshold_ratio > 0.0:
            magnitude = _select_top(magnitude, threshold_ratio, top_k)
        ratio = _cross_phase_ratio(coeffs, eps, signed)
        if top_k is not None or threshold_ratio > 0.0:
            ratio = _select_top_signed(ratio, threshold_ratio, top_k)
        weight = _resolve_cross_weight(cross_weight, coeffs.shape[0])
        return np.concatenate([magnitude.reshape(-1), weight * ratio])

    return feature_map
