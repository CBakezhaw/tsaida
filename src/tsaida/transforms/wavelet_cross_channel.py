"""Wavelet version of dft_cross_channel.py.

There's no phase for a real DWT, but the same ratio works on the real
coefficients, per coefficient position k:

    R(k) = ((sum_i c_i)^2 - sum_i c_i^2) / sum_i c_i^2

so how much the channels move together at that time-frequency location.
"""

import numpy as np

from tsaida._optional import lazy_module
from tsaida.transforms.dft_cross_channel import _resolve_cross_weight, _select_top_signed
from tsaida.dft import _select_top, _validate_threshold_args

pywt = lazy_module("pywt", "PyWavelets", "transforms")


def _channel_coeffs(window, wavelet, level, mode):
    """(d, w) -> (d, L) wavedec coefficients, levels concatenated"""
    d, w = window.shape
    lvl = level if level is not None else min(4, pywt.dwt_max_level(w, pywt.Wavelet(wavelet).dec_len))
    lvl = max(lvl, 1)
    return np.stack([np.concatenate(pywt.wavedec(window[ch], wavelet, mode=mode, level=lvl)) for ch in range(d)])


def _cross_coefficient_ratio(coeffs, eps, signed=True):
    """R(k) for (d, L) real coefficients, |R| if signed=False"""
    d = coeffs.shape[0]
    if d < 2:
        return np.zeros(coeffs.shape[1])
    total_power = coeffs.sum(axis=0) ** 2
    per_channel_power = np.sum(coeffs ** 2, axis=0)
    cross = total_power - per_channel_power
    ratio = cross / np.where(per_channel_power > eps, per_channel_power, eps)
    return ratio if signed else np.abs(ratio)


def wavelet_cross_only_feature_map(wavelet="db4", level=None, mode="symmetric", threshold_ratio=0.0, top_k=None, eps=1e-12, signed=True):
    """Only R(k)."""
    _validate_threshold_args(threshold_ratio, top_k)

    def feature_map(window):
        coeffs = _channel_coeffs(np.asarray(window, dtype=float), wavelet, level, mode)
        ratio = _cross_coefficient_ratio(coeffs, eps, signed)
        if top_k is not None or threshold_ratio > 0.0:
            ratio = _select_top_signed(ratio, threshold_ratio, top_k)
        return ratio

    return feature_map


def wavelet_plus_cross_feature_map(wavelet="db4", level=None, mode="symmetric", threshold_ratio=0.0, top_k=None, eps=1e-12, cross_weight=1.0, signed=True):
    """wavelet coefficients with R(k) appended (see dft_plus_cross_feature_map)"""
    _validate_threshold_args(threshold_ratio, top_k)

    def feature_map(window):
        coeffs = _channel_coeffs(np.asarray(window, dtype=float), wavelet, level, mode)
        per_channel = coeffs
        if top_k is not None or threshold_ratio > 0.0:
            per_channel = _select_top(np.abs(coeffs), threshold_ratio, top_k) * np.sign(coeffs)
        ratio = _cross_coefficient_ratio(coeffs, eps, signed)
        if top_k is not None or threshold_ratio > 0.0:
            ratio = _select_top_signed(ratio, threshold_ratio, top_k)
        weight = _resolve_cross_weight(cross_weight, coeffs.shape[0])
        return np.concatenate([per_channel.reshape(-1), weight * ratio])

    return feature_map
