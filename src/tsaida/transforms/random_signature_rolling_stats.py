"""Random signature of the window + running moments (no denoising).
Same as fourier_summary_random_signature with threshold_ratio=0, kept as a
separate name for the ablation.
"""

import numpy as np

from tsaida.transforms.fourier_summary_random_signature import _running_moments
from tsaida.transforms.random_signature import random_signature_feature_map


def random_signature_rolling_stats_feature_map(state_dim=16, scale=None, random_state=None):
    signature_map = random_signature_feature_map(state_dim=state_dim, scale=scale, random_state=random_state)

    def feature_map(window):
        window = np.asarray(window, dtype=float)
        augmented = np.vstack([window, _running_moments(window)])
        return signature_map(augmented)

    return feature_map
