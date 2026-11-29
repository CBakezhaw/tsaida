"""Random subsamples for TS-AIDA (thesis 3.1.1, 3.2.2-3.2.4). Only indices,
the data itself is sliced in ts_aida.py.
"""

import numpy as np
from dataclasses import dataclass


@dataclass(frozen=True)
class Subsample:

    window_length: int
    dims: np.ndarray
    starts: np.ndarray


def _sample_scaled_count(lo, hi, rng, scheme):
    """integer in [lo, hi], uniform (Def. 3.2/3.3) or corrected (Def. 3.11/3.12,
    Prop 3.1) so E[count * value] is the same for every value
    """
    if lo <= 0 or hi < lo:
        raise ValueError("require 0 < lo <= hi")

    values = np.arange(lo, hi + 1, dtype=float)
    if scheme == "uniform":
        return int(rng.integers(lo, hi + 1))
    if scheme == "corrected":
        v0 = values[0]
        tail = np.sum(v0 / values[1:]) if values.size > 1 else 0.0
        p0 = 1.0 / (1.0 + tail)
        probs = p0 * v0 / values
        probs[0] = p0
        return int(rng.choice(values.astype(int), p=probs))

    raise ValueError("scheme must be 'uniform' or 'corrected'")


def sample_window_length(window_min, window_max, rng, scheme="uniform"):
    """Def. 3.2 (uniform) / Def. 3.11 (corrected)."""
    return _sample_scaled_count(window_min, window_max, rng, scheme)


def sample_subspace(d_total, rng, enabled=False, dim_min=None, dim_max=None, scheme="uniform"):
    """Def. 3.3 / 3.12. enabled=False just returns all dims."""
    if not enabled:
        return np.arange(d_total)

    dim_min = 1 if dim_min is None else dim_min
    dim_max = d_total if dim_max is None else dim_max
    if dim_min <= 0 or dim_max > d_total or dim_min > dim_max:
        raise ValueError("require 0 < dim_min <= dim_max <= d_total")

    r = _sample_scaled_count(dim_min, dim_max, rng, scheme)
    return np.sort(rng.choice(d_total, size=r, replace=False))


def draw_starts_global(T, window_length, m, rng):
    """Alg. 2 steps 4-5, m starts without replacement"""
    n_positions = T - window_length + 1
    if n_positions <= 0:
        raise ValueError("window_length exceeds series length")

    m = min(m, n_positions)
    return np.sort(rng.choice(n_positions, size=m, replace=False))


def draw_starts_local(T, window_length, m, rng, delta):
    """Def. 3.10, m starts within delta * w of a random centre"""
    n_positions = T - window_length + 1
    if n_positions <= 0:
        raise ValueError("window_length exceeds series length")

    center = rng.integers(0, T)
    lo = max(0, int(center - delta * window_length))
    hi = min(n_positions - 1, int(center + delta * window_length))
    if hi < lo:
        lo, hi = 0, n_positions - 1

    available = hi - lo + 1
    m = min(m, available)
    return np.sort(lo + rng.choice(available, size=m, replace=False))


def generate_subsamples(
    T,
    d_total,
    n_subsamples,
    window_min,
    window_max,
    m_min,
    m_max,
    dimensional_subsampling=False,
    dim_min=None,
    dim_max=None,
    window_sampling="uniform",
    subspace_sampling="uniform",
    local_search=False,
    delta=3.0,
    random_state=None,
):
    """Algorithm 2 (``local_search=False``) / Algorithm 4 (``local_search=True``)."""
    if n_subsamples <= 0:
        raise ValueError("n_subsamples must be positive")
    if window_max > T:
        raise ValueError("window_max cannot exceed the series length")
    if m_min <= 0 or m_min > m_max:
        raise ValueError("require 0 < m_min <= m_max")

    rng = np.random.default_rng(random_state)
    subsamples = []
    for _ in range(n_subsamples):
        w = sample_window_length(window_min, window_max, rng, scheme=window_sampling)
        dims = sample_subspace(
            d_total, rng,
            enabled=dimensional_subsampling,
            dim_min=dim_min, dim_max=dim_max,
            scheme=subspace_sampling,
        )
        m = int(rng.integers(m_min, m_max + 1))

        if local_search:
            starts = draw_starts_local(T, w, m, rng, delta)
        else:
            starts = draw_starts_global(T, w, m, rng)

        subsamples.append(Subsample(window_length=w, dims=dims, starts=starts))

    return subsamples
