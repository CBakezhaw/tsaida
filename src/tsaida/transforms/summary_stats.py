"""mean / std / skew / kurtosis per channel (4d features). Mostly a baseline:
if this works, the anomalies are plain distribution shifts.
"""

import numpy as np


def _standardized_moment(window, order):
    mean = np.mean(window, axis=1, keepdims=True)
    std = np.std(window, axis=1, keepdims=True)
    std = np.where(std > 1e-12, std, 1.0)
    return np.mean(((window - mean) / std) ** order, axis=1)


def summary_stats_feature_map():
    def feature_map(window):
        window = np.asarray(window, dtype=float)
        mean = np.mean(window, axis=1)
        std = np.std(window, axis=1)
        skew = _standardized_moment(window, 3)
        kurtosis = _standardized_moment(window, 4) - 3.0
        features = np.concatenate([mean, std, skew, kurtosis])
        return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    return feature_map
