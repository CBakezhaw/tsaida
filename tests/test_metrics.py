import numpy as np

from tsaida.metrics import average_precision, evaluate, normalized_average_precision, roc_auc


def _ap_bruteforce(labels, scores):
    labels = np.asarray(labels, bool)
    total = 0.0
    prev_recall = 0.0
    for thr in np.unique(scores)[::-1]:
        pred = scores >= thr
        tp = (pred & labels).sum()
        recall = tp / labels.sum()
        total += (recall - prev_recall) * tp / pred.sum()
        prev_recall = recall
    return total


def _auc_bruteforce(labels, scores):
    pos, neg = scores[labels], scores[~labels]
    return np.mean((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :]))


def test_matches_bruteforce_with_ties():
    rng = np.random.default_rng(0)
    for _ in range(20):
        labels = rng.random(200) < 0.15
        scores = np.round(rng.normal(size=200) + labels, 1)  # rounding creates ties
        assert np.isclose(average_precision(labels, scores), _ap_bruteforce(labels, scores))
        assert np.isclose(roc_auc(labels, scores), _auc_bruteforce(labels, scores))


def test_normalized_ap_bounds():
    labels = np.zeros(100, bool)
    labels[10:20] = True
    assert np.isclose(normalized_average_precision(labels, labels.astype(float)), 1.0)
    rng = np.random.default_rng(1)
    vals = [normalized_average_precision(labels, rng.random(100)) for _ in range(200)]
    assert abs(np.mean(vals)) < 0.1


def test_evaluate_event_counts():
    labels = np.zeros(1000, bool)
    labels[100:120] = True
    labels[600:650] = True
    train = np.random.default_rng(2).normal(size=1000)
    test = np.zeros(1000)
    test[105] = 10.0   # hits the first event
    test[900] = 10.0   # false alarm
    m = evaluate(train, test, labels, alpha=0.01, method="empirical")
    assert (m["tp_e"], m["fn_e"], m["fp_e"]) == (1, 1, 1)
    assert m["recall_e"] == 0.5
