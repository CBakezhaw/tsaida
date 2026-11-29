"""Evaluation: PR-AUC, normalized PR-AUC, ROC-AUC and event based scores.
Plain numpy so we don't need sklearn (gives the same numbers).
"""

import numpy as np

from .thresholds import (
    ALPHA,
    cusum_alarms,
    cusum_calibrate,
    empirical_threshold,
    pot_threshold,
    rolling_alarms,
)

ALARM_METHODS = ("empirical", "pot", "cusum", "rolling")


def _labels_scores(labels, scores):
    labels = np.asarray(labels) > 0
    scores = np.asarray(scores, dtype=float)
    if labels.shape != scores.shape:
        raise ValueError("labels and scores must have the same shape")
    ok = np.isfinite(scores)
    return labels[ok], scores[ok]


def average_precision(labels, scores):
    """PR-AUC / average precision, ties handled like sklearn. Non-finite scores are dropped."""
    labels, scores = _labels_scores(labels, scores)
    n_pos = int(labels.sum())
    if n_pos == 0 or n_pos == labels.size:
        return float("nan")

    order = np.argsort(-scores, kind="mergesort")
    s, y = scores[order], labels[order].astype(float)
    tp, fp = np.cumsum(y), np.cumsum(1.0 - y)
    boundary = np.empty(s.size, dtype=bool)
    boundary[:-1] = s[1:] != s[:-1]
    boundary[-1] = True
    tp, fp = tp[boundary], fp[boundary]
    precision, recall = tp / (tp + fp), tp / n_pos
    return float(np.sum(np.diff(np.concatenate(([0.0], recall))) * precision))


def normalized_average_precision(labels, scores):
    """(AP - r) / (1 - r), r = anomaly rate. 0 = random, 1 = perfect."""
    labels_arr = np.asarray(labels) > 0
    r = float(labels_arr.mean()) if labels_arr.size else float("nan")
    ap = average_precision(labels, scores)
    return float((ap - r) / (1.0 - r)) if np.isfinite(ap) and r < 1 else float("nan")


def roc_auc(labels, scores):
    """Mann-Whitney U with average ranks."""
    labels, scores = _labels_scores(labels, scores)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    avg_rank = ends - (counts - 1) / 2.0  # 1-based average rank of each distinct value
    rank_sum = avg_rank[inverse][labels].sum()
    return float((rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def segments(mask):
    """half open (start, end) runs of True"""
    diffs = np.diff(np.concatenate([[0], np.asarray(mask, dtype=bool).astype(int), [0]]))
    return list(zip(np.where(diffs == 1)[0], np.where(diffs == -1)[0]))


def debounce_events(events, min_gap):
    merged = []
    for s, e in events:
        if merged and s - merged[-1][1] <= min_gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [tuple(x) for x in merged]


def compute_alarms(train_scores, test_scores, alpha=ALPHA, method="pot", rolling_kwargs=None):
    """method: "empirical", "pot", "cusum" or "rolling", calibrated on train_scores."""
    test_scores = np.asarray(test_scores, dtype=float)
    if method in ("empirical", "pot"):
        fn = empirical_threshold if method == "empirical" else pot_threshold
        threshold = fn(train_scores, alpha=alpha)
        return np.where(np.isnan(test_scores), False, test_scores > threshold)
    if method == "cusum":
        cal = cusum_calibrate(train_scores, alpha=alpha)
        return cusum_alarms(test_scores, cal["mu0"], cal["k"], cal["h"])
    if method == "rolling":
        return rolling_alarms(test_scores, alpha=alpha, warmup=train_scores, **(rolling_kwargs or {}))
    raise ValueError(f"method must be one of {ALARM_METHODS}")


def _fbeta(precision, recall, beta):
    if not precision or not recall:
        return 0.0
    b2 = beta * beta
    return (1 + b2) * precision * recall / (b2 * precision + recall)


def evaluate(train_scores, test_scores, test_labels, alpha=ALPHA, method="pot", debounce_gap=100,
             rolling_kwargs=None):
    """Metrics for one series.

    tpr / fpr are point wise. recall_e = fraction of labelled segments hit by
    an alarm event (alarms closer than debounce_gap are merged). f05 / f1 use
    precision tp_e / (tp_e + fp_e * (1 - fpr)) so that alarming everywhere
    doesn't pay off.
    """
    test_scores = np.asarray(test_scores, dtype=float)
    labels = np.asarray(test_labels) > 0
    alarms = np.asarray(compute_alarms(train_scores, test_scores, alpha, method, rolling_kwargs), dtype=bool)

    n_normal, n_anom = int((~labels).sum()), int(labels.sum())
    fpr = float((alarms & ~labels).sum() / n_normal) if n_normal else float("nan")
    tpr = float((alarms & labels).sum() / n_anom) if n_anom else float("nan")

    true_events = segments(labels)
    events = debounce_events(segments(alarms), debounce_gap)
    tp_e = sum(1 for s, e in true_events if any(es < e and s < ee for es, ee in events))
    fn_e = len(true_events) - tp_e
    fp_e = sum(1 for es, ee in events if not any(s < ee and es < e for s, e in true_events))
    recall_e = tp_e / (tp_e + fn_e) if true_events else float("nan")

    denom = tp_e + fp_e * (1.0 - fpr) if np.isfinite(fpr) else tp_e + fp_e
    precision_e = tp_e / denom if denom > 0 else 0.0

    return {
        "tpr": tpr,
        "fpr": fpr,
        "recall_e": recall_e,
        "precision_e": precision_e,
        "f05": _fbeta(precision_e, recall_e, 0.5),
        "f1": _fbeta(precision_e, recall_e, 1.0),
        "pr_auc": average_precision(labels, test_scores),
        "pr_auc_norm": normalized_average_precision(labels, test_scores),
        "roc_auc": roc_auc(labels, test_scores),
        "tp_e": tp_e,
        "fp_e": fp_e,
        "fn_e": fn_e,
        "n_alarm_events": len(events),
        "n_true_events": len(true_events),
    }
