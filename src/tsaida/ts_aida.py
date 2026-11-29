"""TS-AIDA (thesis section 3.1-3.2): AIDA on random subsequences.

For each of the N subsamples:
  1. draw a window length, the dims and m window starts (sampling.py)
  2. map windows to vectors (raw by default, or feature_map / scorer /
     profile_distance)
  3. isolation score per window, leaving out windows that overlap too much
     (Def. 3.6)
  4. spread the window scores over the time points (Def. 3.5 global,
     Def. 3.9 local)
then average over the subsamples (eq. 8).

One difference with the thesis: for local aggregation we divide by the
number of subsamples that actually covered a point instead of by N, otherwise
rarely covered points get pulled towards 0.
"""

import numpy as np

from .aida import isolation_moments, _pairwise_lp_distances
from .sampling import generate_subsamples


def _slice_windows(X, dims, starts, window_length):
    subspace = X[dims]
    return np.stack([subspace[:, start:start + window_length] for start in starts])


def _flatten_windows(windows):
    return windows.reshape(windows.shape[0], -1)


def _overlap_ratio_matrix(starts, window_length):
    """Def. 3.6: shared fraction of the window between every pair of starts"""
    starts = np.asarray(starts, dtype=float)
    ends = starts + window_length
    inter_start = np.maximum(starts[:, None], starts[None, :])
    inter_end = np.minimum(ends[:, None], ends[None, :])
    overlap = np.clip(inter_end - inter_start, 0.0, None)
    return overlap / window_length


def _subsequence_scores(distances, starts, window_length, exclusion_ratio, alpha, score):
    """one isolation score per window, overlapping windows excluded (the diagonal is the self-distance and stays)"""
    m = distances.shape[0]
    exclude = _overlap_ratio_matrix(starts, window_length) > exclusion_ratio
    np.fill_diagonal(exclude, False)

    scores = np.empty(m, dtype=float)
    # TODO: vectorize like isolation_moments_batch in stream.py
    for i in range(m):
        profile = distances[i, ~exclude[i]]
        expectation, variance = isolation_moments(profile, alpha=alpha)
        scores[i] = -variance if score == "variance" else -expectation
    return scores


def _local_subsample_profile(f, starts, window_length, T):
    """Def. 3.9: mean over the windows covering each point, NaN if none"""
    totals = np.zeros(T, dtype=float)
    covering = np.zeros(T, dtype=int)
    for score, start in zip(f, starts):
        totals[start:start + window_length] += score
        covering[start:start + window_length] += 1

    profile = np.full(T, np.nan)
    has_cover = covering > 0
    profile[has_cover] = totals[has_cover] / covering[has_cover]
    return profile


def _global_subsample_profile(f, starts, window_length, T):
    """Def. 3.5: divide by the max possible number of windows covering the point"""
    totals = np.zeros(T, dtype=float)
    for score, start in zip(f, starts):
        totals[start:start + window_length] += score

    t = np.arange(T)
    theoretical_max = np.minimum(window_length, np.minimum(t + 1, T - t))
    return totals / theoretical_max


def ts_aida_score(
    X,
    n_subsamples=100,
    window_min=10,
    window_max=100,
    m_min=20,
    m_max=30,
    p=2.0,
    alpha=1.0,
    score="variance",
    aggregate="local",
    exclusion_ratio=0.5,
    dimensional_subsampling=False,
    dim_min=None,
    dim_max=None,
    window_sampling="uniform",
    subspace_sampling="uniform",
    local_search=False,
    delta=3.0,
    feature_map=None,
    scorer=None,
    profile_distance=None,
    random_state=None,
):
    """Score profile (T,) for a (d, T) series. Higher = more anomalous.

    feature_map(window) -> vector replaces the raw window before the Lp distance.
    scorer(window) -> float skips the distance profile and scores windows directly.
    profile_distance(windows, p) -> (m, m) gives the whole distance matrix, row i
    = distances from window i. Doesn't need to be symmetric (that's what
    dft_reference_distance uses). Pass at most one of the three.

    dimensional_subsampling is off by default (all dims in every subsample).
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a 2D array with shape (d, T)")
    if aggregate not in ("local", "global"):
        raise ValueError("aggregate must be 'local' or 'global'")
    if score not in ("variance", "expectation"):
        raise ValueError("score must be 'variance' or 'expectation'")
    if sum(x is not None for x in (feature_map, scorer, profile_distance)) > 1:
        raise ValueError("pass at most one of feature_map, scorer, profile_distance")

    d_total, T = X.shape
    subsamples = generate_subsamples(
        T, d_total, n_subsamples, window_min, window_max, m_min, m_max,
        dimensional_subsampling=dimensional_subsampling,
        dim_min=dim_min, dim_max=dim_max,
        window_sampling=window_sampling, subspace_sampling=subspace_sampling,
        local_search=local_search, delta=delta,
        random_state=random_state,
    )

    totals = np.zeros(T, dtype=float)
    counts = np.zeros(T, dtype=float)

    for sub in subsamples:
        windows = _slice_windows(X, sub.dims, sub.starts, sub.window_length)

        if scorer is not None:
            f = np.array([scorer(windows[i]) for i in range(windows.shape[0])])
        elif profile_distance is not None:
            distances = np.asarray(profile_distance(windows, p), dtype=float)
            f = _subsequence_scores(distances, sub.starts, sub.window_length, exclusion_ratio, alpha, score)
        else:
            mapped = (
                np.stack([feature_map(windows[i]) for i in range(windows.shape[0])])
                if feature_map is not None
                else _flatten_windows(windows)
            )
            weights = np.ones(mapped.shape[1])
            distances = _pairwise_lp_distances(mapped, mapped, p, weights)
            f = _subsequence_scores(distances, sub.starts, sub.window_length, exclusion_ratio, alpha, score)

        if aggregate == "local":
            profile = _local_subsample_profile(f, sub.starts, sub.window_length, T)
            covered = ~np.isnan(profile)
            totals[covered] += profile[covered]
            counts[covered] += 1.0
        else:
            totals += _global_subsample_profile(f, sub.starts, sub.window_length, T)
            counts += 1.0

    result = np.full(T, np.nan)
    covered = counts > 0
    result[covered] = totals[covered] / counts[covered]
    return result
