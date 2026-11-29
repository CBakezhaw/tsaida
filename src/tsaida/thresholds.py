"""Alarm thresholds, fit on (anomaly free) train scores. alpha is the target
false alarm rate.

empirical:  1 - alpha quantile
pot:        GPD fit to the exceedances over a pilot quantile, falls back
            to the empirical quantile if the tail is too thin
cusum:      one-sided CUSUM, h bisected so the train alarm rate ~ alpha
rolling:    1 - alpha quantile of the last window_rows scores
"""

import numpy as np

ALPHA = 0.10
POT_PILOT_QUANTILE = 0.20  # pilot threshold = 80% quantile
ROLLING_WINDOW_ROWS = 50   # in rows of the window profile, not time steps
ROLLING_MIN_HISTORY = 20   # no alarms before this many rows


def _clean(values):
    values = np.asarray(values, dtype=float)
    return values[~np.isnan(values)]


def empirical_threshold(train_scores, alpha=ALPHA):
    valid = _clean(train_scores)
    if valid.size == 0:
        return np.nan
    return float(np.quantile(valid, 1 - alpha))


def pot_threshold(train_scores, alpha=ALPHA, phi=POT_PILOT_QUANTILE):
    """Peaks over threshold. Uses the empirical quantile if there are < 2
    exceedances or they have zero variance (fitting noise is worse).
    """
    valid = _clean(train_scores)
    n = valid.size
    if n == 0:
        return np.nan
    t = float(np.quantile(valid, 1 - phi))
    exceed = valid[valid > t] - t
    nt = exceed.size
    if nt < 2:
        return empirical_threshold(train_scores, alpha=alpha)

    y_bar = float(np.mean(exceed))
    s2 = float(np.var(exceed, ddof=1))
    if s2 <= 0 or y_bar <= 0:
        return empirical_threshold(train_scores, alpha=alpha)

    xi = 0.5 * (1 - (y_bar ** 2) / s2)
    sigma = 0.5 * y_bar * ((y_bar ** 2) / s2 + 1)
    if sigma <= 0:
        return empirical_threshold(train_scores, alpha=alpha)

    ratio = alpha * n / nt
    if abs(xi) < 1e-8:
        # xi -> 0 limit (exponential tail)
        c_alpha = t - sigma * np.log(ratio)
    else:
        c_alpha = t + (sigma / xi) * (ratio ** (-xi) - 1)
    return float(c_alpha) if np.isfinite(c_alpha) else empirical_threshold(train_scores, alpha=alpha)


def _cusum_alarm_rate(scores, mu0, k, h):
    g = 0.0
    n_alarms = 0
    n_valid = 0
    for x in scores:
        if np.isnan(x):
            continue
        n_valid += 1
        g = max(0.0, g + (x - mu0 - k))
        if g > h:
            n_alarms += 1
            g = 0.0
    return (n_alarms / n_valid) if n_valid else np.nan, n_valid


def cusum_calibrate(train_scores, alpha=ALPHA, h_search_iters=25):
    """g_t = max(0, g_{t-1} + x_t - mu0 - k), alarm (and reset) when g_t > h.

    mu0 = train mean, k = half of (empirical threshold - mu0). The paper
    calibrates h by simulation, we just bisect on the train scores until the
    alarm rate is about alpha.
    """
    valid = _clean(train_scores)
    if valid.size < 2:
        return {"mu0": np.nan, "k": np.nan, "h": np.nan}

    mu0 = float(np.mean(valid))
    c_alpha = empirical_threshold(valid, alpha=alpha)
    k = max(1e-9, 0.5 * (c_alpha - mu0))

    lo, hi = 0.0, max(1e-6, float(np.max(valid) - mu0) * valid.size)
    # make hi big enough first
    for _ in range(10):
        rate, _ = _cusum_alarm_rate(valid, mu0, k, hi)
        if np.isnan(rate) or rate <= alpha:
            break
        hi *= 2
    best_h = hi
    for _ in range(h_search_iters):
        mid = 0.5 * (lo + hi)
        rate, _ = _cusum_alarm_rate(valid, mu0, k, mid)
        if np.isnan(rate):
            break
        if rate > alpha:
            lo = mid
        else:
            hi = mid
            best_h = mid
    return {"mu0": mu0, "k": k, "h": best_h}


def cusum_alarms(scores, mu0, k, h):
    scores = np.asarray(scores, dtype=float)
    alarms = np.zeros(scores.shape[0], dtype=bool)
    if not (np.isfinite(mu0) and np.isfinite(k) and np.isfinite(h)):
        return alarms
    g = 0.0
    for i, x in enumerate(scores):
        if np.isnan(x):
            continue
        g = max(0.0, g + (x - mu0 - k))
        if g > h:
            alarms[i] = True
            g = 0.0
    return alarms


def rolling_alarms(scores, alpha=ALPHA, window_rows=ROLLING_WINDOW_ROWS, min_history=ROLLING_MIN_HISTORY, warmup=None):
    """Threshold from the trailing window_rows scores at every step.
    warmup (e.g. the end of the train scores) is prepended as history but never alarmed on.
    """
    scores = np.asarray(scores, dtype=float)
    warmup = _clean(warmup) if warmup is not None else np.array([])
    history = np.concatenate([warmup, scores])
    offset = warmup.size

    alarms = np.zeros(scores.shape[0], dtype=bool)
    for i in range(scores.shape[0]):
        pos = offset + i
        x = history[pos]
        if np.isnan(x):
            continue
        trail = history[max(0, pos - window_rows):pos]
        trail = trail[~np.isnan(trail)]
        if trail.size < min_history:
            continue
        c_alpha = float(np.quantile(trail, 1 - alpha))
        if x > c_alpha:
            alarms[i] = True
    return alarms
