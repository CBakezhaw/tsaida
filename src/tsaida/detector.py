"""TSAIDA: batch detector with Fourier thresholding.

Defaults = the one config that worked best over all 19 mTSBench datasets
(window 40-400, top 20 bins, Euclidean, local aggregation, corrected window
sampling). Tuning windows / top_k / metric per dataset usually helps.
"""

import warnings

import numpy as np

from .dft import dft_reference_distance
from .metrics import compute_alarms
from .thresholds import empirical_threshold, pot_threshold
from .ts_aida import ts_aida_score


def as_channels_first(X):
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        return X[np.newaxis, :]
    if X.ndim != 2:
        raise ValueError("X must have shape (T,) or (d, T)")
    return X


class TSAIDA:
    """Batch TS-AIDA detector. X is (d, T) or (T,)::

        det = TSAIDA(fpr=0.01).fit(X_train)   # train assumed anomaly free
        scores = det.score(X_test)
        alarms = det.predict(X_test)

    The score isn't causal (windows are drawn from the whole series), use
    StreamTSAIDA for that. fit() scores the train series and puts a POT (or
    empirical) threshold on it at false alarm rate fpr. Points that no window
    covered get the lowest train score.
    """

    def __init__(
        self,
        window_min=40,
        window_max=400,
        top_k=20,
        metric="magnitude",
        p=2.0,
        n_subsamples=200,
        m_min=15,
        m_max=30,
        aggregate="local",
        window_sampling="corrected",
        exclusion_ratio=0.5,
        alpha=1.0,
        fpr=0.05,
        threshold="pot",
        random_state=42,
        **ts_aida_kwargs,
    ):
        self.window_min, self.window_max = window_min, window_max
        self.top_k, self.metric, self.p = top_k, metric, p
        self.n_subsamples, self.m_min, self.m_max = n_subsamples, m_min, m_max
        self.aggregate, self.window_sampling = aggregate, window_sampling
        self.exclusion_ratio, self.alpha = exclusion_ratio, alpha
        self.fpr, self.threshold = fpr, threshold
        self.random_state = random_state
        self.ts_aida_kwargs = ts_aida_kwargs

    def _kwargs(self, T):
        wmax = self.window_max
        wmin = self.window_min
        if wmax > T:
            new_max = max(2, T // 2)
            warnings.warn(f"window_max={wmax} exceeds the series length {T}; using {new_max}", stacklevel=3)
            wmax = new_max
            wmin = min(wmin, wmax)
        return dict(
            n_subsamples=self.n_subsamples, window_min=wmin, window_max=wmax,
            m_min=self.m_min, m_max=self.m_max, p=self.p, alpha=self.alpha,
            aggregate=self.aggregate, window_sampling=self.window_sampling,
            exclusion_ratio=self.exclusion_ratio, random_state=self.random_state,
            profile_distance=dft_reference_distance(top_k=self.top_k, metric=self.metric),
            **self.ts_aida_kwargs,
        )

    def raw_score(self, X):
        """NaN where no window covered the point"""
        X = as_channels_first(X)
        return ts_aida_score(X, **self._kwargs(X.shape[1]))

    def fit(self, X_train):
        X_train = as_channels_first(X_train)
        raw = self.raw_score(X_train)
        if not np.any(np.isfinite(raw)):
            raise ValueError("no point of X_train was scored; use a longer series or shorter windows")
        self.n_channels_ = X_train.shape[0]
        self.floor_ = float(np.nanmin(raw))
        self.train_scores_ = np.where(np.isnan(raw), self.floor_, raw)
        if self.threshold == "pot":
            self.threshold_ = pot_threshold(self.train_scores_, alpha=self.fpr)
        elif self.threshold == "empirical":
            self.threshold_ = empirical_threshold(self.train_scores_, alpha=self.fpr)
        else:
            raise ValueError("threshold must be 'pot' or 'empirical'")
        return self

    def _check_fitted(self, X):
        if not hasattr(self, "threshold_"):
            raise RuntimeError("call fit first")
        if X.shape[0] != self.n_channels_:
            raise ValueError(f"X has {X.shape[0]} channels, fit saw {self.n_channels_}")

    def score(self, X):
        X = as_channels_first(X)
        self._check_fitted(X)
        raw = self.raw_score(X)
        return np.where(np.isnan(raw), self.floor_, raw)

    def predict(self, X):
        return self.score(X) > self.threshold_

    def alarms(self, X, method="pot", fpr=None, **kwargs):
        """alarms with any rule from compute_alarms (empirical / pot / cusum / rolling)"""
        return compute_alarms(self.train_scores_, self.score(X), alpha=self.fpr if fpr is None else fpr,
                              method=method, **kwargs)

    def fit_score(self, X_train, X_test):
        return self.fit(X_train).score(X_test)
