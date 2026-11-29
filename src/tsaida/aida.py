"""AIDA for numerical features (Souto Arias, Oosterlee & Cirillo).

Samples are on axis 0: (n,) = n scalars, (n, d), or (n, a, b) which gets
flattened to (n, a*b).
"""

import numpy as np


def _as_2d_samples(samples):
    samples = np.asarray(samples, dtype=float)

    if samples.ndim == 1:
        return samples.reshape(-1, 1)
    if samples.ndim == 2:
        return samples
    if samples.ndim == 3:
        return samples.reshape(samples.shape[0], -1)

    raise ValueError("samples must be a 1D, 2D, or 3D array")


def _validate_weights(weights, n_features):
    if weights is None:
        return np.ones(n_features, dtype=float)

    weights = np.asarray(weights, dtype=float)
    if weights.shape != (n_features,):
        raise ValueError("weights must have one value per feature")
    if np.any(weights < 0):
        raise ValueError("weights must be non-negative")

    return weights


def _pairwise_lp_distances(x, y, p, weights):
    if p <= 0:
        raise ValueError("p must be positive")

    diff = np.abs(x[:, np.newaxis, :] - y[np.newaxis, :, :])
    if np.isinf(p):
        return np.max(diff * weights[np.newaxis, np.newaxis, :], axis=2)

    weighted = weights[np.newaxis, np.newaxis, :] * diff ** p
    return np.sum(weighted, axis=2) ** (1.0 / p)


def isolation_moments(distance_profile, alpha=1.0):
    """Analytic expectation and variance of the isolation depth for one distance profile."""
    if alpha <= 0:
        raise ValueError("alpha must be positive")

    z = np.sort(np.asarray(distance_profile, dtype=float))
    if z.ndim != 1:
        raise ValueError("distance_profile must be 1D")
    if z.size < 2:
        return 0.0, 0.0

    repeated_left = max(int(np.sum(z == z[0])) - 1, 0)
    deltas = np.diff(z)
    powered = deltas ** alpha
    cumulative = np.cumsum(powered)

    valid = cumulative[1:] > 0
    ratios = np.zeros(max(z.size - 2, 0), dtype=float)
    ratios[valid] = powered[1:][valid] / cumulative[1:][valid]

    expectation = 1.0 + np.sum(ratios) + repeated_left
    variance = np.sum(ratios * (1.0 - ratios)) + 0.25 * repeated_left
    return float(expectation), float(variance)


def distance_profile(sample, subsample, p=2.0, weights=None):
    subsample = _as_2d_samples(subsample)
    sample = np.asarray(sample, dtype=float)
    if sample.ndim == 1 and sample.size == subsample.shape[1]:
        sample = sample.reshape(1, -1)
    else:
        sample = _as_2d_samples(sample)
    if sample.shape[0] != 1:
        raise ValueError("sample must contain exactly one observation")

    if sample.shape[1] != subsample.shape[1]:
        raise ValueError("sample and subsample must have the same number of features")

    weights = _validate_weights(weights, sample.shape[1])
    distances = _pairwise_lp_distances(sample, subsample, p, weights).reshape(-1)
    return np.sort(np.concatenate(([0.0], distances)))


def _raw_score_from_distances(distances, alpha, score):
    expectation, variance = isolation_moments(
        np.concatenate(([0.0], distances)),
        alpha=alpha,
    )

    if score == "expectation":
        return -expectation
    if score == "variance":
        return -variance

    raise ValueError("score must be 'expectation' or 'variance'")


def _zscore(values):
    values = np.asarray(values, dtype=float)
    center = np.mean(values)
    scale = np.std(values)
    if scale == 0:
        return np.zeros_like(values)
    return (values - center) / scale


def _aggregate(scores, method):
    if method == "mean":
        return np.mean(scores, axis=1)
    if method == "max":
        return np.max(scores, axis=1)
    if method == "median":
        return np.median(scores, axis=1)

    raise ValueError("aggregate must be 'mean', 'max', or 'median'")


class AIDA:
    def __init__(
        self,
        n_subsamples=100,
        psi_min=None,
        psi_max=None,
        p=2.0,
        alpha=1.0,
        score="variance",
        aggregate="mean",
        weights=None,
        normalize=True,
        random_state=None,
    ):
        self.n_subsamples = n_subsamples
        self.psi_min = psi_min
        self.psi_max = psi_max
        self.p = p
        self.alpha = alpha
        self.score = score
        self.aggregate = aggregate
        self.weights = weights
        self.normalize = normalize
        self.random_state = random_state

    def fit(self, samples):
        samples = _as_2d_samples(samples)
        if samples.shape[0] == 0:
            raise ValueError("samples must contain at least one observation")

        self.n_features_in_ = samples.shape[1]
        self.weights_ = _validate_weights(self.weights, self.n_features_in_)
        self.subsamples_ = self._draw_subsamples(samples)
        return self

    def score_samples(self, samples):
        if not hasattr(self, "subsamples_"):
            raise RuntimeError("AIDA must be fitted before calling score_samples")

        samples = _as_2d_samples(samples)
        if samples.shape[1] != self.n_features_in_:
            raise ValueError("samples must have the same feature count used in fit")

        subsample_scores = np.column_stack(
            [
                self._score_against_subsample(samples, subsample)
                for subsample in self.subsamples_
            ]
        )
        if self.normalize:
            subsample_scores = np.column_stack(
                [_zscore(subsample_scores[:, i]) for i in range(subsample_scores.shape[1])]
            )

        return _aggregate(subsample_scores, self.aggregate)

    def fit_score(self, samples):
        return self.fit(samples).score_samples(samples)

    def _draw_subsamples(self, samples):
        n_samples = samples.shape[0]
        if self.n_subsamples <= 0:
            raise ValueError("n_subsamples must be positive")

        psi_min = self.psi_min if self.psi_min is not None else min(16, n_samples)
        psi_max = self.psi_max if self.psi_max is not None else min(256, n_samples)

        if psi_min <= 0 or psi_max <= 0:
            raise ValueError("psi_min and psi_max must be positive")
        if psi_min > psi_max:
            raise ValueError("psi_min must be smaller than or equal to psi_max")
        if psi_max > n_samples:
            raise ValueError("psi_max cannot exceed the number of samples")

        rng = np.random.default_rng(self.random_state)
        subsamples = []
        for _ in range(self.n_subsamples):
            size = int(rng.integers(psi_min, psi_max + 1))
            indices = rng.choice(n_samples, size=size, replace=False)
            subsamples.append(samples[indices])

        return subsamples

    def _score_against_subsample(self, samples, subsample):
        distances = _pairwise_lp_distances(
            samples,
            subsample,
            self.p,
            self.weights_,
        )
        return np.array(
            [
                _raw_score_from_distances(row, self.alpha, self.score)
                for row in distances
            ]
        )


def aida_score(
    samples,
    n_subsamples=100,
    psi_min=None,
    psi_max=None,
    p=2.0,
    alpha=1.0,
    score="variance",
    aggregate="mean",
    weights=None,
    normalize=True,
    random_state=None,
):
    return AIDA(
        n_subsamples=n_subsamples,
        psi_min=psi_min,
        psi_max=psi_max,
        p=p,
        alpha=alpha,
        score=score,
        aggregate=aggregate,
        weights=weights,
        normalize=normalize,
        random_state=random_state,
    ).fit_score(samples)
