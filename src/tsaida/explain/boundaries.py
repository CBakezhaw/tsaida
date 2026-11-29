"""Refine an alarm's start/end with the TIX annealing rule, but moving the
window boundaries instead of removing features.

Each step moves the start or the end by a step from STEPS (or a fraction of
the length, REL_STEPS) and scores the new window against psi train windows
of the same length. Acceptance as in TIX.

refine_window returns the occupancy (fraction of iterations each point was
inside the window) and the best window seen. grid_search is the
deterministic version, gate() checks a candidate on fresh references.

In our tests this only helped when the alarm was badly placed, and it
made good alarms worse fairly often, so use gate().
"""

from collections import OrderedDict

import numpy as np

from tsaida.aida import isolation_moments
from tsaida.dft import _top_mask

STEPS = (1, 2, 4, 8, 16)
REL_STEPS = (0.05, 0.1, 0.25, 0.5)  # fractions of the current window length
_EPS = 1e-12


class WindowScorer:
    """Scores Z[s:e] against train windows of the same length.

    NOTE: Z and Ztr are (T, d) here, time first, unlike everything else.
    channels picks the columns to use.

    score:
      "isolation"      -V[h]. Use with rep="raw"; with DFT features it is not
                       comparable across lengths so the search never shrinks.
      "excess"         z-score of the mean distance vs the references' own
      "isolation_cal"  -V[h] z-scored per length against the references.
                       Tends to under-cover.
      "contrast"       isolation_cal minus the worse of the two flanks
                       (same length, just outside the window)

    rep: "raw", "dft", "dft_hann" or "dft_thr" (Fourier thresholding with
    thr_ratio = fraction of bins dropped).
    """

    def __init__(self, Z, Ztr, channels, rng, psi=256, rep="dft", score="excess", min_flank=2,
                 ref_cache_bytes=16 * 2**20, thr_ratio=None):
        if score not in ("isolation", "excess", "isolation_cal", "contrast"):
            raise ValueError("score must be 'isolation', 'excess', 'isolation_cal' or 'contrast'")
        self.min_flank = min_flank
        # LRU cache of reference features per length, capped in bytes
        # (a grid search touches hundreds of lengths)
        self.ref_cache_bytes = ref_cache_bytes
        self.chunk_bytes = 4 * 2**20  # size of one temporary block of reference windows
        self._ref_bytes = 0
        self._cal = {}
        self.Z = Z[:, channels]
        self.Ztr = Ztr[:, channels]
        self.rep = rep
        if rep == "dft_thr" and not (thr_ratio is not None and 0.0 < thr_ratio < 1.0):
            raise ValueError("rep='dft_thr' needs thr_ratio in (0, 1)")
        self.thr_ratio = thr_ratio
        self.score = score
        self._null = {}
        # reference start positions as fractions, fixed for the whole run
        self.u = rng.random(psi)
        self._ref = OrderedDict()
        self.cache = {}

    def _features(self, X, axis):
        if self.rep in ("dft", "dft_thr"):
            return np.abs(np.fft.rfft(X, axis=axis))
        if self.rep == "dft_hann":
            shape = [1] * X.ndim
            shape[axis] = X.shape[axis]
            return np.abs(np.fft.rfft(X * np.hanning(X.shape[axis]).reshape(shape), axis=axis))
        return X

    def _refs(self, length, cache=True):
        if length in self._ref:
            self._ref.move_to_end(length)
            return self._ref[length]
        starts = self._starts(length)
        R = np.stack([self.Ztr[s : s + length] for s in starts])  # (psi, L, c)
        F = self._features(R, axis=1)
        if not cache:
            return F
        self._ref[length] = F
        self._ref_bytes += F.nbytes
        while self._ref_bytes > self.ref_cache_bytes and len(self._ref) > 1:
            _, old = self._ref.popitem(last=False)
            self._ref_bytes -= old.nbytes
        return F

    def _mask(self, f):
        """own top bins for dft_thr, else None"""
        if self.rep != "dft_thr":
            return None
        return _top_mask(f, self.thr_ratio, None).astype(float)

    def _starts(self, length):
        return np.floor(self.u * (len(self.Ztr) - length + 1)).astype(int)

    def _dist(self, length, fx, chunk=32):
        """distance from fx to every reference of this length, in chunks.
        raw references aren't cached (cheap to recut, caching them blew up memory).
        """
        # chunk by bytes, long windows with many channels get huge otherwise
        chunk = max(1, min(chunk, int(self.chunk_bytes // max(1, length * self.Ztr.shape[1] * 8))))
        ref_bytes = len(self.u) * length * self.Ztr.shape[1] * 8
        w = self._mask(fx)
        if w is not None:
            fx = fx * w  # distance over the scored window's kept bins only

        def d(block):
            return np.abs((block * w if w is not None else block) - fx).sum(axis=(1, 2))
        if self.rep == "raw" or (length not in self._ref and ref_bytes > self.ref_cache_bytes):
            # cut on the fly
            starts = self._starts(length)
            offs = np.arange(length)
            out = np.empty(len(starts))
            for i in range(0, len(starts), chunk):
                block = self._features(self.Ztr[starts[i:i + chunk, None] + offs[None, :]], axis=1)
                out[i:i + chunk] = d(block)
            return out
        F = self._refs(length)
        out = np.empty(len(F))
        for i in range(0, len(F), chunk):
            out[i:i + chunk] = d(F[i:i + chunk])
        return out

    def _null_stats(self, length, kind=None):
        """mean/std of the references scored against each other"""
        kind = kind or ("excess" if self.score == "excess" else "isolation")
        key = (length, kind)
        if key not in self._null:
            fits = len(self.u) * length * self.Ztr.shape[1] * 8 <= self.ref_cache_bytes
            F = self._refs(length, cache=fits).reshape(len(self.u), -1)
            n = len(F)
            D = np.zeros((n, n))
            ch = max(1, int(self.chunk_bytes // max(1, F.shape[1] * 8)))
            for i in range(n):  # row by row, in byte-sized chunks, to bound temporaries
                w = self._mask(F[i])  # row i is reference i's profile, on its own bins
                fi = F[i] if w is None else F[i] * w
                for j in range(0, n, ch):
                    blk = F[j:j + ch] if w is None else F[j:j + ch] * w
                    D[i, j:j + ch] = np.abs(blk - fi).sum(axis=1)
            if kind == "excess":
                m = D.sum(axis=1) / (n - 1)
            else:
                m = np.array([-isolation_moments(np.concatenate(([0.0], np.delete(D[i], i))), alpha=1.0)[1]
                              for i in range(n)])
            self._null[key] = (m.mean(), max(m.std(), _EPS))
        return self._null[key]

    def calibrated(self, s, e):
        key = (s, e)
        if key not in self._cal:
            fx = self._features(self.Z[s:e], axis=0)
            dist = self._dist(e - s, fx)
            _, var = isolation_moments(np.concatenate(([0.0], dist)), alpha=1.0)
            mu, sd = self._null_stats(e - s, kind="isolation")
            self._cal[key] = (-var - mu) / sd
        return self._cal[key]

    def __call__(self, s, e):
        key = (s, e)
        if key not in self.cache and self.score == "contrast":
            L, T = e - s, len(self.Z)
            flanks = [(max(0, s - L), s), (e, min(T, e + L))]
            zf = [self.calibrated(a, b) for a, b in flanks if b - a >= self.min_flank]
            self.cache[key] = self.calibrated(s, e) - (max(zf) if zf else 0.0)
        if key not in self.cache:
            fx = self._features(self.Z[s:e], axis=0)
            dist = self._dist(e - s, fx)
            if self.score in ("isolation", "isolation_cal"):
                _, var = isolation_moments(np.concatenate(([0.0], dist)), alpha=1.0)
                f = -var
                if self.score == "isolation_cal":
                    mu, sd = self._null_stats(e - s)
                    f = (f - mu) / sd
                self.cache[key] = f
            else:
                mu, sd = self._null_stats(e - s)
                self.cache[key] = (dist.mean() - mu) / sd
        return self.cache[key]


def refine_window(scorer, init, domain, rng, n_iter=600, min_len=4, max_len=None,
                  delta_min=0.01, delta_max=0.015):
    """One annealing run. Returns (occupancy over domain, best (s, e))."""
    lo, hi = domain
    s, e = max(init[0], lo), min(init[1], hi)
    max_len = max_len or (hi - lo)
    if e - s > max_len:  # centre-crop an over-long start (e.g. reference series shorter than the alarm)
        c = (s + e) // 2
        s, e = c - max_len // 2, c - max_len // 2 + max_len
    if e - s < min_len:
        c = (s + e) // 2
        s, e = max(lo, c - min_len // 2), min(hi, c - min_len // 2 + min_len)
    f = scorer(s, e)
    best, f_best = (s, e), f
    T = rng.uniform(delta_min, delta_max) / np.log(10.0 / 9.0)
    occ = np.zeros(hi - lo)
    for _ in range(n_iter):
        if rng.random() < 0.5:
            step = int(rng.choice(STEPS))
        else:
            step = max(1, int(round(rng.choice(REL_STEPS) * (e - s))))
        side, grow = rng.integers(2), rng.integers(2)
        ns, ne = s, e
        if side == 0:
            ns = s - step if grow else s + step
        else:
            ne = e + step if grow else e - step
        ns, ne = max(ns, lo), min(ne, hi)
        if min_len <= ne - ns <= max_len and (ns, ne) != (s, e):
            fn = scorer(ns, ne)
            accept = fn >= f or np.exp((fn - f) / (max(abs(f), _EPS) * T)) > rng.random()
            if accept:
                s, e, f = ns, ne, fn
                if f > f_best or (f == f_best and e - s < best[1] - best[0]):
                    best, f_best = (s, e), f
        occ[s - lo : e - lo] += 1
    return occ / n_iter, best


def gate(scorer_factory, candidate, base, n_val=10, min_wins=8, max_len=None):
    """Accept candidate over base only if it wins on >= min_wins of n_val fresh
    reference sets (8/10 ~ sign test at 5%). Returns (accepted, wins, mean diff).
    """
    if candidate is None or candidate[1] - candidate[0] < 1:
        return False, 0, np.nan
    if max_len is not None and max(candidate[1] - candidate[0], base[1] - base[0]) > max_len:
        return False, 0, np.nan
    if tuple(candidate) == tuple(base):
        return False, 0, 0.0
    diffs = []
    for k in range(n_val):
        sc = scorer_factory(k)
        diffs.append(sc(*candidate) - sc(*base))
    diffs = np.array(diffs)
    wins = int((diffs > 0).sum())
    return wins >= min_wins, wins, float(diffs.mean())


def grid_search(scorer_factory, peak, domain, n_sets=5, n_coarse=40, min_len=2, max_len=None):
    """Score every [s, e) with s <= peak < e on a coarse grid (~n_coarse per
    axis), averaged over n_sets reference sets, then refine around the best.
    """
    lo, hi = domain
    max_len = max_len or (hi - lo)
    scorers = [scorer_factory(k) for k in range(n_sets)]
    cache = {}

    def f(s, e):
        if (s, e) not in cache:
            cache[(s, e)] = float(np.mean([sc(s, e) for sc in scorers]))
        return cache[(s, e)]

    def axis(a, b, n):  # inclusive range a..b in ~n steps, both ends included
        step = max(1, (b - a) // n)
        pts = list(range(a, b + 1, step))
        if pts[-1] != b:
            pts.append(b)
        return pts, step

    starts, step_s = axis(lo, peak, n_coarse)
    ends, step_e = axis(peak + 1, hi, n_coarse)
    F = np.full((len(starts), len(ends)), np.nan)
    # score grouped by window length, so each length's reference windows are
    # built once and can then be evicted from the scorers' bounded caches
    cells = [(e - s, i, j) for i, s in enumerate(starts) for j, e in enumerate(ends) if min_len <= e - s <= max_len]
    for _, i, j in sorted(cells):
        F[i, j] = f(starts[i], ends[j])
    if np.all(np.isnan(F)):
        return None

    def better(a, b):  # (score, length) comparison: higher score, then shorter
        return a[0] > b[0] or (a[0] == b[0] and a[1] < b[1])

    i, j = np.unravel_index(np.nanargmax(F), F.shape)
    best = (starts[i], ends[j])
    fb = (F[i, j], best[1] - best[0])
    for s in range(max(lo, best[0] - step_s), min(peak, best[0] + step_s) + 1):
        for e in range(max(peak + 1, best[1] - step_e), min(hi, best[1] + step_e) + 1):
            if min_len <= e - s <= max_len:
                cand = (f(s, e), e - s)
                if better(cand, fb):
                    best, fb = (s, e), cand
    return dict(best=best, score=fb[0], edge_start=best[0] == lo, edge_end=best[1] == hi,
                starts=np.array(starts), ends=np.array(ends), surface=F, n_evals=len(cache))
