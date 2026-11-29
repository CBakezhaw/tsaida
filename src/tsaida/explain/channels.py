"""TIX (Souto Arias, Oosterlee & Cirillo, arXiv 2212.02645, Alg. 3 and 4).

Score f_J = -V[h] of the distance profile in feature subset J, Manhattan
distance so dropping a feature just subtracts its column. Features are
removed one at a time with the simulated annealing rule

    accept if f_new >= f, else with prob exp((f_new - f) / (|f| T))
    T = Delta / log(10/9), Delta ~ U(0.01, 0.015)

The paper has f instead of |f| in the denominator, but f = -V <= 0 so that
would accept everything. Also read the loop condition "(l < L) or (|J| > 1)"
as "and". Path length of a feature = iteration it got removed at.

Here a "feature" can be a group of coordinates, e.g. all DFT bins of a channel.
"""

import numpy as np

from tsaida.aida import isolation_moments

_EPS = 1e-12


def channel_contributions(window, references, rep="dft"):
    """(d, w) window, (n, d, w) references -> (n, d) per-channel Manhattan
    distances, over DFT magnitudes (rep="dft") or raw values (rep="raw").
    This is the contrib input for tix().
    """
    window = np.asarray(window, dtype=float)
    references = np.asarray(references, dtype=float)
    if references.ndim != 3 or references.shape[1:] != window.shape:
        raise ValueError("references must have shape (n, d, w) matching window (d, w)")
    if rep == "dft":
        fx = np.abs(np.fft.rfft(window, axis=-1))
        fr = np.abs(np.fft.rfft(references, axis=-1))
        return np.abs(fr - fx).sum(axis=-1)
    if rep == "raw":
        return np.abs(references - window).sum(axis=-1)
    raise ValueError("rep must be 'dft' or 'raw'")


def _score(distances):
    _, variance = isolation_moments(np.concatenate(([0.0], distances)), alpha=1.0)
    return -variance


def tix_path_lengths(contrib, rng, delta_min=0.01, delta_max=0.015, max_iter_per_feature=50,
                     return_active=False, return_trace=False):
    """One TIX run. contrib: (psi, d) per-feature contributions to the distance
    from the point to each reference. Returns the path lengths (d,).

    return_trace also gives (f0, [(iteration, feature, score_after), ...]),
    useful to try other stopping rules on the same run.
    """
    trace = []
    psi, d = contrib.shape
    active = np.ones(d, bool)
    path = np.zeros(d)
    current = contrib.sum(axis=1)
    f_cur = _score(current)
    f0 = f_cur
    temperature = rng.uniform(delta_min, delta_max) / np.log(10.0 / 9.0)
    max_iter = max_iter_per_feature * d
    it = 0
    while it < max_iter and active.sum() > 1:
        j = rng.choice(np.flatnonzero(active))
        cand = np.maximum(current - contrib[:, j], 0.0)
        f_new = _score(cand)
        accept = f_new >= f_cur
        if not accept:
            p = np.exp((f_new - f_cur) / (max(abs(f_cur), _EPS) * temperature))
            accept = p > rng.random()
        if accept:
            active[j] = False
            path[j] = it
            current, f_cur = cand, f_new
            trace.append((it, int(j), float(f_new)))
        it += 1
    path[active] = it
    out = (path,)
    if return_active:
        out += (active,)
    if return_trace:
        out += ((f0, trace),)
    return out if len(out) > 1 else path


def tix(contrib, n_subsamples=20, psi_min=50, psi_max=256, n_repeats=1, rng=None, **kw):
    """Alg. 3: path lengths averaged over n_subsamples x n_repeats, psi drawn
    in [psi_min, psi_max]. contrib is (n_ref, d).
    """
    rng = np.random.default_rng(rng)
    n_ref, d = contrib.shape
    lo, hi = min(psi_min, n_ref), min(psi_max, n_ref)
    total = np.zeros(d)
    for _ in range(n_repeats):
        for _ in range(n_subsamples):
            idx = rng.choice(n_ref, size=int(rng.integers(lo, hi + 1)), replace=False)
            total += tix_path_lengths(contrib[idx], rng, **kw)
    return total / (n_repeats * n_subsamples)


def tix_refined(contrib, beta=1.5, k_min=1, rng=None, combine="offset", **kw):
    """Alg. 4: rerun on the top len(J) / beta features until k_min are left.
    combine="offset" adds d - |J| per level (paper), "rank" puts every
    feature of a later level above the earlier ones.
    """
    if combine not in ("offset", "rank"):
        raise ValueError("combine must be 'offset' or 'rank'")
    rng = np.random.default_rng(rng)
    d = contrib.shape[1]
    k_min = int(min(max(k_min, 1), d))
    final = np.zeros(d)
    J = np.arange(d)
    level = 0
    while True:
        raw = tix(contrib[:, J], rng=rng, **kw)
        if combine == "offset":
            scores = raw + (d - len(J))
        else:  # level dominates; path length (< 1e6) breaks ties inside a level
            scores = level * 1e6 + raw
        level += 1
        k_next = max(int(np.floor(len(J) / beta)), k_min)
        if len(J) <= k_min or k_next >= len(J):
            final[J] = scores
            return final
        order = np.argsort(scores)[::-1]
        final[J[order[k_next:]]] = scores[order[k_next:]]
        J = J[order[:k_next]]


def marginal_scores(contrib, n_subsamples=20, psi_min=50, psi_max=256, rng=None):
    """baseline: -V[h] of each feature on its own"""
    rng = np.random.default_rng(rng)
    n_ref, d = contrib.shape
    lo, hi = min(psi_min, n_ref), min(psi_max, n_ref)
    total = np.zeros(d)
    for _ in range(n_subsamples):
        idx = rng.choice(n_ref, size=int(rng.integers(lo, hi + 1)), replace=False)
        total += np.array([_score(contrib[idx, j]) for j in range(d)])
    return total / n_subsamples
