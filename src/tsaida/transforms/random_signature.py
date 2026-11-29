"""Randomized signatures (Cuchiero et al., "Discrete-time signatures and
randomness in reservoir computing") as a cheap stand-in for the truncated
path signature (TS-AIDA-Sig in the thesis).

    Z_0 = z0,  Z_t = Z_{t-1} + tanh(sum_i A_i Z_{t-1} dX_t^i)

and Z_{w-1} is the feature. A_i, z0 are random but fixed per map.
random_signature_feature_map adds a time channel (and optionally the
summary stats as constant channels). random_signature_from_path runs the
recursion on any (k, n) path you give it, no extra channels.
"""

import numpy as np

from tsaida.transforms.summary_stats import summary_stats_feature_map as _summary_stats_feature_map


class _RandomMatrixCache:
    def __init__(self, state_dim, scale, random_state):
        self.state_dim = state_dim
        self.scale = scale if scale is not None else 1.0 / np.sqrt(state_dim)
        self.rng = np.random.default_rng(random_state)
        self.cache = {}

    def params(self, d):
        if d not in self.cache:
            A = self.rng.normal(0.0, self.scale, size=(d, self.state_dim, self.state_dim))
            z0 = self.rng.normal(0.0, 1.0, size=self.state_dim)
            self.cache[d] = (A, z0)
        return self.cache[d]


def _run_recursion(path, matrices):
    d, w = path.shape
    increments = np.diff(path, axis=1)
    A, z0 = matrices.params(d)
    z = z0.copy()
    for t in range(increments.shape[1]):
        drive = np.tensordot(increments[:, t], A, axes=(0, 0)) @ z
        z = z + np.tanh(drive)
    return z


def random_signature_from_path(path, state_dim=16, scale=None, random_state=None, _matrices=None):
    """Recursion over a ready-made (k, n) path. Pass _matrices to reuse the
    same random matrices across windows, otherwise they're redrawn every call.
    """
    matrices = _matrices if _matrices is not None else _RandomMatrixCache(state_dim, scale, random_state)
    return _run_recursion(np.asarray(path, dtype=float), matrices)


def random_signature_feature_map(state_dim=16, scale=None, random_state=None, append_summary_stats=False):
    """append_summary_stats: also feed mean/std/skew/kurtosis of each channel
    in as constant channels.
    """
    matrices = _RandomMatrixCache(state_dim, scale, random_state)
    stats_fn = _summary_stats_feature_map() if append_summary_stats else None

    def feature_map(window):
        window = np.asarray(window, dtype=float)
        d, w = window.shape

        channels = [window]
        if stats_fn is not None:
            # 4d stats, each one becomes a constant channel
            stats = stats_fn(window).reshape(-1, 1)
            channels.append(np.repeat(stats, w, axis=1))

        time_channel = np.arange(w, dtype=float).reshape(1, w)
        path = np.vstack(channels + [time_channel])
        return _run_recursion(path, matrices)

    return feature_map
