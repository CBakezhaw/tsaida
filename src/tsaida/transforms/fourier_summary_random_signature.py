"""Experiment: Fourier-denoise the window, add running moments as extra
channels, then random signature. Not one of the thesis variants.
"""

import numpy as np

from tsaida.transforms.random_signature import random_signature_feature_map


def _fourier_denoise(window, threshold_ratio):
    """rfft, drop the smallest threshold_ratio of bins *per channel* (dft_feature_map
    thresholds over all channels together), irfft
    """
    if not 0.0 <= threshold_ratio < 1.0:
        raise ValueError("threshold_ratio must be in [0, 1)")

    window = np.asarray(window, dtype=float)
    w = window.shape[1]
    spectrum = np.fft.rfft(window, axis=1)

    if threshold_ratio > 0.0:
        magnitude = np.abs(spectrum)
        n_freq = magnitude.shape[1]
        n_keep = max(1, int(np.ceil((1.0 - threshold_ratio) * n_freq)))
        if n_keep < n_freq:
            cutoff = np.partition(magnitude, n_freq - n_keep, axis=1)[:, n_freq - n_keep][:, None]
            spectrum = np.where(magnitude >= cutoff, spectrum, 0.0)

    return np.fft.irfft(spectrum, n=w, axis=1)


def _running_moments(window, eps=1e-12):
    """expanding-window mean/std/skew/kurt per channel, (4d, w)"""
    window = np.asarray(window, dtype=float)
    w = window.shape[1]
    n = np.arange(1, w + 1, dtype=float)

    s1 = np.cumsum(window, axis=1)
    s2 = np.cumsum(window ** 2, axis=1)
    s3 = np.cumsum(window ** 3, axis=1)
    s4 = np.cumsum(window ** 4, axis=1)

    mean = s1 / n
    var = np.clip(s2 / n - mean ** 2, 0.0, None)
    std = np.sqrt(var)
    has_spread = std > eps
    std_safe = np.where(has_spread, std, 1.0)

    third_central = s3 / n - 3.0 * mean * s2 / n + 2.0 * mean ** 3
    fourth_central = s4 / n - 4.0 * mean * s3 / n + 6.0 * mean ** 2 * s2 / n - 3.0 * mean ** 4

    skew = np.where(has_spread, third_central / std_safe ** 3, 0.0)
    kurtosis = np.where(has_spread, fourth_central / std_safe ** 4 - 3.0, 0.0)

    stats = np.concatenate([mean, std, skew, kurtosis], axis=0)
    return np.nan_to_num(stats, nan=0.0, posinf=0.0, neginf=0.0)


def fourier_summary_random_signature_feature_map(
    threshold_ratio=0.5, state_dim=16, scale=None, random_state=None
):
    signature_map = random_signature_feature_map(
        state_dim=state_dim, scale=scale, random_state=random_state
    )

    def feature_map(window):
        denoised = _fourier_denoise(window, threshold_ratio)
        augmented = np.vstack([denoised, _running_moments(denoised)])
        return signature_map(augmented)

    return feature_map
