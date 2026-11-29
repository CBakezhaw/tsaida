"""Causal (streaming) version of TS-AIDA.

ts_aida_score draws windows from the whole series, so the score at t uses
data after t. Here every subsample scores the window ending at t as soon as
it's complete, against reference windows from the past only, and the
score at t is the mean of the (train z-scored) subsample scores.

reference:
  "frozen"     m_k windows from train, never updated (default)
  "reservoir"  start from frozen, then reservoir sampling (Algorithm R) over
               everything seen. guard_quantile keeps high-scoring windows
               out so long anomalies don't become normal.
  "recent"     redraw from [s - 2*delta*w, s) every chunk (causal local search)

chunk_size points are scored together against the references as they were
at the start of the chunk (still causal, chunk_size=1 for exact updates).
stride scores every stride-th window end and holds the value in between.

return_delayed=True also gives the "delayed" score (average of all windows
covering t, available at t + window_max - 1). Not real time.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .dft import _TRANSFORMS, apply_taper
from .sampling import sample_subspace, sample_window_length


def _pandas():
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError(
            "this function needs pandas for rolling statistics; install it with "
            "`pip install tsaida[stream]` or `pip install pandas`"
        ) from exc
    return pd


def isolation_moments_batch(distances, valid, alpha=1.0):
    """Vectorized isolation_moments for rows of unequal length (valid masks
    the entries kept after the overlap exclusion). The self-distance 0 is
    added like in aida._raw_score_from_distances.
    """
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    n, m = distances.shape
    z = np.where(valid, distances, np.inf)
    z = np.concatenate([np.zeros((n, 1)), z], axis=1)
    z.sort(axis=1)
    length = 1 + valid.sum(axis=1)

    repeated_left = np.maximum((z == 0.0).sum(axis=1) - 1, 0)
    with np.errstate(invalid="ignore"):
        deltas = np.diff(z, axis=1)
    deltas = np.where(np.arange(m)[None, :] < (length - 1)[:, None], deltas, 0.0)
    powered = deltas ** alpha
    cumulative = np.cumsum(powered, axis=1)

    p_tail, c_tail = powered[:, 1:], cumulative[:, 1:]
    pos = c_tail > 0
    ratios = np.where(pos, p_tail / np.where(pos, c_tail, 1.0), 0.0)

    expectation = 1.0 + ratios.sum(axis=1) + repeated_left
    variance = (ratios * (1.0 - ratios)).sum(axis=1) + 0.25 * repeated_left
    short = length < 2
    expectation[short] = 0.0
    variance[short] = 0.0
    return expectation, variance


def _lp_to_reference(queries, reference, p, ref_pnorm=None):
    """(n, F) x (m, F) -> (n, m) Lp distances.
    Sparse queries (DFT top_k) take a shortcut:
    ||q - r||^p = ||r||^p + sum over supp(q) of (|q_j - r_j|^p - |r_j|^p)
    """
    n, F = queries.shape
    if not np.isinf(p) and n:
        nnz = (queries != 0).sum(axis=1)
        K = int(nnz.max())
        if 0 < K <= F // 8:
            if ref_pnorm is None:
                ref_pnorm = (np.abs(reference) ** p).sum(axis=1)
            idx = np.argpartition(queries != 0, F - K, axis=1)[:, F - K:]  # (n, K) superset of support
            qv = np.take_along_axis(queries, idx, axis=1)                    # (n, K)
            rv = reference[:, idx]                                           # (m, n, K)
            corr = (np.abs(qv[None] - rv) ** p - np.abs(rv) ** p).sum(axis=2)  # (m, n)
            dp = np.clip(ref_pnorm[:, None] + corr, 0.0, None).T
            return np.sqrt(dp) if p == 2.0 else dp ** (1.0 / p)
    out = np.empty((queries.shape[0], reference.shape[0]))
    for j in range(reference.shape[0]):
        diff = np.abs(queries - reference[j])
        if np.isinf(p):
            out[:, j] = diff.max(axis=1)
        elif p == 2.0:
            out[:, j] = np.sqrt(np.einsum("ij,ij->i", diff, diff))
        else:
            out[:, j] = (diff ** p).sum(axis=1) ** (1.0 / p)
    return out


def _overlap_valid(query_starts, ref_starts, window_length, exclusion_ratio):
    gap = np.abs(query_starts[:, None] - ref_starts[None, :])
    overlap = np.clip(window_length - gap, 0, None) / window_length
    return overlap <= exclusion_ratio


def _select_top_rows(spectrum, threshold_ratio, top_k):
    """row-wise _select_top"""
    F = spectrum.shape[1]
    if top_k is not None:
        n_keep = max(1, min(int(top_k), F))
    else:
        n_keep = max(1, int(np.ceil((1.0 - threshold_ratio) * F)))
    if n_keep >= F:
        return spectrum
    cutoff = np.partition(spectrum, F - n_keep, axis=1)[:, F - n_keep]
    return np.where(spectrum >= cutoff[:, None], spectrum, 0.0)


class dft_batch_feature_map:
    """Batched dft_feature_map, (n, d, w) -> (n, d * (w // 2 + 1)).
    (tried a sliding DFT, was slower than just calling rfft)
    """

    def __init__(self, top_k=None, threshold_ratio=0.0, taper=None):
        self.top_k, self.threshold_ratio, self.taper = top_k, threshold_ratio, taper

    def _threshold(self, spectrum):
        if self.top_k is None and self.threshold_ratio <= 0.0:
            return spectrum
        return _select_top_rows(spectrum, self.threshold_ratio, self.top_k)

    def __call__(self, windows):
        windows = np.asarray(windows, dtype=float)
        if self.taper is not None and windows.size:
            windows = np.stack([apply_taper(w, self.taper) for w in windows])
        spectrum = np.abs(np.fft.rfft(windows, axis=2)).reshape(windows.shape[0], -1)
        return self._threshold(spectrum)


def adaptive_normalise(scores, history=None, window=2000, gap=200, scale=True, min_periods=None):
    """Subtract the rolling median (and divide by IQR/1.349 if scale) of the
    past scores in [t - gap - window, t - gap). history is prepended as past.
    NaN while there are fewer than min_periods (default 100) past values.
    """
    pd = _pandas()

    scores = np.asarray(scores, dtype=float)
    hist = np.empty(0) if history is None else np.asarray(history, dtype=float)
    full = pd.Series(np.concatenate([hist, scores]))
    min_periods = min(100, window) if min_periods is None else min_periods
    roll = full.rolling(window, min_periods=min_periods)
    center = roll.median().shift(gap + 1)
    out = full - center
    if scale:
        spread = (roll.quantile(0.75) - roll.quantile(0.25)).shift(gap + 1) / 1.349
        spread = spread.where(spread > 0)
        out = out / spread
    return out.to_numpy()[hist.size:]



def causal_threshold(train_scores, test_scores, alpha=0.01, mode="static", window=5000, gap=200,
                     min_periods=100):
    """Per-point threshold, alarm if score[t] > threshold[t]. Only uses train
    scores and test scores up to t - gap - 1.

    mode:
      "static"    POT on the train scores
      "quantile"  rolling 1 - alpha quantile of the past scores
      "shift"     static threshold + (rolling median - train median), follows drift

    Rolling modes use the static threshold until min_periods values exist.
    Only the alarms change, the scores (so PR-AUC) stay the same.
    """
    from .thresholds import pot_threshold

    if mode not in ("static", "quantile", "shift"):
        raise ValueError("mode must be 'static', 'quantile' or 'shift'")
    train = np.asarray(train_scores, dtype=float)
    test = np.asarray(test_scores, dtype=float)
    static = pot_threshold(train, alpha=alpha)
    if mode == "static":
        return np.full(test.size, static)
    pd = _pandas()
    roll = pd.Series(np.concatenate([train, test])).rolling(window, min_periods=min_periods)
    if mode == "quantile":
        thr = roll.quantile(1 - alpha).shift(gap + 1).to_numpy()[train.size:]
    else:
        thr = static + (roll.median().shift(gap + 1).to_numpy()[train.size:] - np.nanmedian(train))
    return np.where(np.isnan(thr), static, thr)


class dft_reference_stream:
    """Streaming version of dft_reference_distance (Fourier thresholding).
    Use as StreamTSAIDA(feature_map_batch=f, distance=f). The query window's
    own top bins are used, like the reference row in the batch version.
    """

    def __init__(self, top_k=None, threshold_ratio=0.0, metric="magnitude"):
        if metric not in _TRANSFORMS:
            raise ValueError(f"unknown metric {metric!r}")
        self.top_k, self.threshold_ratio = top_k, threshold_ratio
        self.transform = _TRANSFORMS[metric]

    def __call__(self, windows, ref_feats=None, p=None):
        if ref_feats is not None:
            return self.distance(windows, ref_feats, p)
        return np.abs(np.fft.rfft(np.asarray(windows, dtype=float), axis=2))

    def _masks(self, spectra):
        n = spectra.shape[0]
        flat = spectra.reshape(n, -1)
        F = flat.shape[1]
        if self.top_k is None and self.threshold_ratio <= 0.0:
            return None
        n_keep = max(1, min(int(self.top_k), F)) if self.top_k is not None else \
            max(1, int(np.ceil((1.0 - self.threshold_ratio) * F)))
        if n_keep >= F:
            return None
        cutoff = np.partition(flat, F - n_keep, axis=1)[:, F - n_keep]
        return (flat >= cutoff[:, None]).reshape(spectra.shape)

    def distance(self, q, refs, p):
        """(n, d, b) query spectra, (m, d, b) reference spectra -> (n, m)"""
        mask = self._masks(q)
        tq = self.transform(q if mask is None else q * mask).reshape(q.shape[0], -1)
        out = np.empty((q.shape[0], refs.shape[0]))
        for j in range(refs.shape[0]):
            r = refs[j][None] if mask is None else refs[j][None] * mask
            diff = np.abs(self.transform(np.broadcast_to(r, q.shape)).reshape(q.shape[0], -1) - tq)
            if np.isinf(p):
                out[:, j] = diff.max(axis=1)
            elif p == 2.0:
                out[:, j] = np.sqrt(np.einsum("ij,ij->i", diff, diff))
            else:
                out[:, j] = (diff ** p).sum(axis=1) ** (1.0 / p)
        return out

class _Sub:

    __slots__ = ("w", "dims", "m", "ref_feats", "ref_starts", "n_seen", "mu", "sd", "guard")

    def __init__(self, w, dims, m):
        self.w, self.dims, self.m = w, dims, m
        self.ref_feats = None
        self.ref_starts = None
        self.n_seen = 0
        self.mu, self.sd, self.guard = 0.0, 1.0, np.inf


class StreamTSAIDA:
    """Causal streaming TS-AIDA::

        model = StreamTSAIDA(feature_map_batch=dft_batch_feature_map(top_k=10))
        train_scores = model.fit(X_train)        # (d, T_train) -> (T_train,)
        test_scores = model.score_stream(X_test) # (d, T_test)  -> (T_test,)

    Assumes test continues right after train, so the first test windows use
    the end of train. score_stream(..., continue_from_train=False) to start cold.

    By default the last 30% of train is held out and streamed like test, so the
    calibration scores (z-scores, guard, threshold profile) are out of sample.

    adaptive="center" / "robust" re-centres (and scales) the score by the
    rolling median (IQR) of past scores. Absorbs level shifts between train and
    test, but also slowly absorbs anomalies longer than ~gap + window / 2.
    Made PR-AUC worse in our tests so it's off by default.
    """

    def __init__(
        self,
        n_subsamples=50,
        window_min=10,
        window_max=100,
        m_min=15,
        m_max=30,
        p=2.0,
        alpha=1.0,
        score="variance",
        exclusion_ratio=0.5,
        dimensional_subsampling=False,
        dim_min=None,
        dim_max=None,
        window_sampling="uniform",
        subspace_sampling="uniform",
        reference="frozen",
        delta=3.0,
        guard_quantile=None,
        feature_map=None,
        feature_map_batch=None,
        chunk_size=256,
        stride=1,
        stride_phase="aligned",
        distance=None,
        calib_max_windows=2000,
        calibration="holdout",
        holdout_frac=0.3,
        adaptive=None,
        adaptive_window=2000,
        adaptive_gap=200,
        random_state=None,
    ):
        if reference not in ("frozen", "reservoir", "recent"):
            raise ValueError("reference must be 'frozen', 'reservoir' or 'recent'")
        if score not in ("variance", "expectation"):
            raise ValueError("score must be 'variance' or 'expectation'")
        if feature_map is not None and feature_map_batch is not None:
            raise ValueError("pass at most one of feature_map, feature_map_batch")
        if guard_quantile is not None and reference != "reservoir":
            raise ValueError("guard_quantile only applies to reference='reservoir'")
        if calibration not in ("holdout", "insample"):
            raise ValueError("calibration must be 'holdout' or 'insample'")
        if not 0.0 < holdout_frac < 1.0:
            raise ValueError("holdout_frac must be in (0, 1)")
        if adaptive not in (None, "center", "robust"):
            raise ValueError("adaptive must be None, 'center' or 'robust'")
        if chunk_size < 1 or stride < 1:
            raise ValueError("chunk_size and stride must be >= 1")
        if stride_phase not in ("aligned", "staggered"):
            raise ValueError("stride_phase must be 'aligned' or 'staggered'")
        # distance(q, refs, p) -> (n, m) replaces the Lp distance (dft_reference_stream).
        # staggered: subsample k is offset by k * stride // n_subsamples so the combined
        # score still moves every few steps when stride > 1
        self.stride_phase, self.distance = stride_phase, distance
        self.n_subsamples = n_subsamples
        self.window_min, self.window_max = window_min, window_max
        self.m_min, self.m_max = m_min, m_max
        self.p, self.alpha, self.score = p, alpha, score
        self.exclusion_ratio = exclusion_ratio
        self.dimensional_subsampling = dimensional_subsampling
        self.dim_min, self.dim_max = dim_min, dim_max
        self.window_sampling, self.subspace_sampling = window_sampling, subspace_sampling
        self.reference, self.delta = reference, delta
        self.guard_quantile = guard_quantile
        self.feature_map, self.feature_map_batch = feature_map, feature_map_batch
        self.chunk_size, self.stride = chunk_size, stride
        self.calib_max_windows = calib_max_windows
        self.calibration, self.holdout_frac = calibration, holdout_frac
        self.adaptive, self.adaptive_window, self.adaptive_gap = adaptive, adaptive_window, adaptive_gap
        self.random_state = random_state

    def _features(self, windows):
        if self.feature_map_batch is not None:
            return self.feature_map_batch(windows)
        if self.feature_map is not None:
            return np.stack([self.feature_map(win) for win in windows])
        return windows.reshape(windows.shape[0], -1)

    def _raw_scores(self, sub, feats, starts):
        valid = _overlap_valid(starts, sub.ref_starts, sub.w, self.exclusion_ratio)
        if self.distance is not None:
            dist = self.distance(feats, sub.ref_feats, self.p)
        else:
            dist = _lp_to_reference(feats, sub.ref_feats, self.p)
        expectation, variance = isolation_moments_batch(dist, valid, self.alpha)
        return -variance if self.score == "variance" else -expectation

    def _features_at(self, sub, starts):
        return self._features(self._windows_from_history(sub, starts))

    def _windows_from_history(self, sub, starts):
        rel = starts - self._hist_t0
        if rel.size and (rel.min() < 0 or rel.max() + sub.w > self._hist.shape[1]):
            raise RuntimeError("window outside the history buffer")
        if rel.size == 0:
            return np.empty((0, len(sub.dims), sub.w))
        lo, hi = int(rel.min()), int(rel.max()) + sub.w
        view = sliding_window_view(self._hist[sub.dims, lo:hi], sub.w, axis=1)  # (d', n_pos, w), no copy
        return view[:, rel - lo, :].transpose(1, 0, 2)

    def _history_needed(self):
        span = self.window_max
        if self.reference == "recent":
            span = int(np.ceil((2 * self.delta + 1) * self.window_max))
        return span + self.chunk_size

    def fit(self, X_train):
        """Draw the subsamples, pick reference windows and calibrate. Returns the
        train score profile for threshold calibration (NaN where not scored).

        calibration="holdout": references from the first 70% of train, the rest is
        streamed through like test (no reservoir updates).
        calibration="insample": references from all of train, scored with only the
        overlap exclusion like batch TS-AIDA. Train scores come out too optimistic.
        """
        X_train = np.asarray(X_train, dtype=float)
        if X_train.ndim != 2:
            raise ValueError("X_train must have shape (d, T)")
        d, T = X_train.shape
        if self.window_max > T:
            raise ValueError("window_max cannot exceed the train length")
        self.d_ = d
        self._rng = np.random.default_rng(self.random_state)

        self.subs_ = []
        for _ in range(self.n_subsamples):
            w = sample_window_length(self.window_min, self.window_max, self._rng, scheme=self.window_sampling)
            dims = sample_subspace(d, self._rng, enabled=self.dimensional_subsampling,
                                   dim_min=self.dim_min, dim_max=self.dim_max, scheme=self.subspace_sampling)
            m = int(self._rng.integers(self.m_min, self.m_max + 1))
            self.subs_.append(_Sub(w, dims, m))

        if self.calibration == "holdout":
            n_cal = int(round(self.holdout_frac * T))
            n_ref = T - n_cal
            if n_ref < self.window_max or n_cal < 1:
                raise ValueError("train too short for holdout calibration with this window_max")
        else:
            n_ref = T

        # references: windows fully inside train[:, :n_ref]
        self._hist, self._hist_t0 = X_train[:, :n_ref], 0
        for sub in self.subs_:
            n_pos = n_ref - sub.w + 1
            sub.ref_starts = np.sort(self._rng.choice(n_pos, size=min(sub.m, n_pos), replace=False))
            sub.ref_feats = self._features_at(sub, sub.ref_starts)
            sub.n_seen = n_pos
            sub.mu, sub.sd, sub.guard = 0.0, 1.0, np.inf

        raw = np.full((len(self.subs_), T), np.nan)
        if self.calibration == "holdout":
            step = max(self.stride, int(np.ceil(n_cal / self.calib_max_windows)) if self.calib_max_windows else 1)
            self._t = n_ref
            raw[:, n_ref:] = self._run(X_train[:, n_ref:], stride=step, update=False)
        else:
            self._hist, self._hist_t0 = X_train, 0
            n_ends = T - self.window_max + 1
            step = max(self.stride, int(np.ceil(n_ends / self.calib_max_windows)) if self.calib_max_windows else 1)
            calib_ends = np.arange(self.window_max - 1, T, step)
            for k, sub in enumerate(self.subs_):
                starts = calib_ends - sub.w + 1
                raw[k, calib_ends] = np.concatenate([
                    self._raw_scores(sub, self._features_at(sub, st), st)
                    for st in np.array_split(starts, max(1, int(np.ceil(starts.size / 512))))
                ])

        for k, sub in enumerate(self.subs_):
            r = raw[k][~np.isnan(raw[k])]
            if r.size:
                sub.mu, sub.sd = float(r.mean()), float(r.std()) or 1.0
                if self.guard_quantile is not None:
                    sub.guard = float(np.quantile(r, self.guard_quantile))
        z = self._zscore(raw)
        causal_train = self._combine_last(z, fill=False)
        delayed_train = self._combine_delayed(z)
        self._adapt_hist = {"causal": causal_train, "delayed": delayed_train}
        # for adaptive mode normalise the holdout by its own median/IQR (steady state).
        # normalising it causally gave too high POT thresholds (few past values at
        # the start) and about half the recall
        self.train_scores_ = self._calib_profile(causal_train)
        self.train_scores_delayed_ = self._calib_profile(delayed_train)

        keep = self._history_needed()
        self._hist, self._hist_t0 = X_train[:, -keep:].copy(), max(0, T - keep)
        self._t = T  # absolute index of the next point to arrive
        return self.train_scores_

    def _zscore(self, raw):
        mu = np.array([s.mu for s in self.subs_])[:, None]
        sd = np.array([s.sd for s in self.subs_])[:, None]
        raw -= mu  # in place, raw can be big (n_sub x T)
        raw /= sd
        return raw

    def score_stream(self, X, continue_from_train=True, return_delayed=False):
        """Returns the causal score per point (NaN until a window is full), or
        (causal, delayed) with return_delayed=True.
        """
        if not hasattr(self, "subs_"):
            raise RuntimeError("call fit first")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[0] != self.d_:
            raise ValueError("X must have shape (d, T) with the train channel count")
        if not continue_from_train:
            self._hist = np.empty((self.d_, 0))
            self._hist_t0 = self._t
        z = self._zscore(self._run(X, stride=self.stride, update=True))
        causal = self._adapt(self._combine_last(z), "causal")  # forward fill uses only earlier points
        if not return_delayed:
            return causal
        return causal, self._adapt(self._combine_delayed(z), "delayed")

    def _calib_profile(self, scores):
        if self.adaptive is None:
            return scores
        v = scores[~np.isnan(scores)]
        if v.size == 0:
            return scores
        out = scores - np.median(v)
        if self.adaptive == "robust":
            q1, q3 = np.quantile(v, [0.25, 0.75])
            spread = (q3 - q1) / 1.349
            out = out / spread if spread > 0 else out
        return out

    def _adapt(self, scores, key, update=True, history="stored"):
        if self.adaptive is None:
            return scores
        past = self._adapt_hist[key] if history == "stored" else history
        out = adaptive_normalise(scores, history=past, window=self.adaptive_window,
                                 gap=self.adaptive_gap, scale=self.adaptive == "robust")
        if update:
            keep = self.adaptive_window + self.adaptive_gap + 1
            self._adapt_hist[key] = np.concatenate([self._adapt_hist[key], scores])[-keep:]
        return out

    def _run(self, X, stride, update):
        """Main loop. Adds X to the history chunk by chunk and returns raw window
        scores (n_sub, T) at the window ends, NaN where not scored.
        """
        t_first = self._t
        T = X.shape[1]
        raw_all = np.full((len(self.subs_), T), np.nan)

        for c0 in range(0, T, self.chunk_size):
            chunk = X[:, c0:c0 + self.chunk_size]
            n_new = chunk.shape[1]
            self._hist = np.concatenate([self._hist, chunk], axis=1)
            t_lo, t_hi = self._t, self._t + n_new  # absolute ends in [t_lo, t_hi)

            for k, sub in enumerate(self.subs_):
                ends = np.arange(t_lo, t_hi)
                phase = (k * stride) // len(self.subs_) if self.stride_phase == "staggered" else 0
                ends = ends[(ends - t_first - phase) % stride == 0]
                ends = ends[ends - sub.w + 1 >= self._hist_t0]
                if ends.size == 0:
                    continue
                starts = ends - sub.w + 1
                if self.reference == "recent":
                    self._redraw_recent(sub, starts[0])
                if sub.ref_starts is None or sub.ref_starts.size == 0:
                    continue
                feats = self._features_at(sub, starts)
                raw = self._raw_scores(sub, feats, starts)
                raw_all[k, ends - t_first] = raw
                if update and self.reference == "reservoir":
                    self._reservoir_insert(sub, feats, starts, raw)

            self._t = t_hi
            keep = self._history_needed()
            if self._hist.shape[1] > keep:
                drop = self._hist.shape[1] - keep
                self._hist = self._hist[:, drop:]
                self._hist_t0 += drop

        return raw_all

    def _reservoir_insert(self, sub, feats, starts, raw):
        """Algorithm R, in arrival order"""
        for i in range(starts.size):
            if raw[i] > sub.guard:
                continue
            sub.n_seen += 1
            if sub.ref_starts.size < sub.m:
                sub.ref_feats = np.concatenate([sub.ref_feats, feats[i][None]])
                sub.ref_starts = np.append(sub.ref_starts, starts[i])
                continue
            j = int(self._rng.integers(0, sub.n_seen))
            if j < sub.m:
                sub.ref_feats[j] = feats[i]
                sub.ref_starts[j] = starts[i]

    def _redraw_recent(self, sub, first_start):
        """m references from [first_start - 2*delta*w, first_start)"""
        lo = max(self._hist_t0, int(first_start - 2 * self.delta * sub.w))
        hi = first_start  # exclusive; those windows end before first_start + w - 1
        if hi <= lo:
            return  # keep whatever reference set it had
        take = min(sub.m, hi - lo)
        sub.ref_starts = np.sort(lo + self._rng.choice(hi - lo, size=take, replace=False))
        sub.ref_feats = self._features_at(sub, sub.ref_starts)

    def _combine_last(self, z, fill=True):
        """mean over subsamples; with fill each subsample's last score is held
        until the next one (forward fill, causal)
        """
        n_sub, T = z.shape
        total, count = np.zeros(T), np.zeros(T)
        for lo in range(0, n_sub, 16):  # 16 rows at a time to save memory
            block = z[lo:lo + 16]
            if fill:  # forward fill: index of the last non-NaN at or before t
                idx = np.where(np.isnan(block), 0, np.arange(T)[None, :])
                np.maximum.accumulate(idx, axis=1, out=idx)
                block = np.take_along_axis(block, idx, axis=1)  # leading NaNs stay NaN (idx 0 is NaN)
            ok = ~np.isnan(block)
            total += np.where(ok, block, 0.0).sum(axis=0)
            count += ok.sum(axis=0)
        out = np.full(T, np.nan)
        out[count > 0] = total[count > 0] / count[count > 0]
        return out

    def _combine_delayed(self, z_all):
        """dense local aggregation, windows covering t"""
        n_sub, T = z_all.shape
        out_sum = np.zeros(T)
        out_cnt = np.zeros(T)
        for k, sub in enumerate(self.subs_):
            z = z_all[k]
            ok = ~np.isnan(z)
            cs = np.concatenate([[0.0], np.cumsum(np.where(ok, z, 0.0))])
            cc = np.concatenate([[0], np.cumsum(ok)])
            t = np.arange(T)
            hi = np.minimum(t + sub.w, T)
            s, c = cs[hi] - cs[t], cc[hi] - cc[t]
            has = c > 0
            out_sum[has] += s[has] / c[has]
            out_cnt[has] += 1
        res = np.full(T, np.nan)
        res[out_cnt > 0] = out_sum[out_cnt > 0] / out_cnt[out_cnt > 0]
        return res
