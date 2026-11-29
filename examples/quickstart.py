# Batch + streaming TS-AIDA on a toy 2 channel series.
# python examples/quickstart.py

import numpy as np

from tsaida import TSAIDA, StreamTSAIDA, dft_reference_stream, evaluate, pot_threshold

rng = np.random.default_rng(0)
T = 4000
t = np.arange(T)
X = np.vstack([
    np.sin(2 * np.pi * t / 50) + 0.1 * rng.normal(size=T),
    np.cos(2 * np.pi * t / 80) + 0.1 * rng.normal(size=T),
])  # (d, T)

train, test = X[:, :2000], X[:, 2000:].copy()
labels = np.zeros(test.shape[1], dtype=bool)

# two anomalies: frequency change in channel 0, level shift in both
labels[800:860] = True
test[0, 800:860] = np.sin(2 * np.pi * np.arange(60) / 12)
labels[1500:1530] = True
test[:, 1500:1530] += 1.5

# batch
det = TSAIDA(window_min=40, window_max=200, top_k=20, fpr=0.01).fit(train)
scores = det.score(test)
m = evaluate(det.train_scores_, scores, labels, alpha=0.01)
print("batch : PR-AUC {pr_auc:.3f}  ROC-AUC {roc_auc:.3f}  events hit {tp_e}/{n_true_events}  "
      "false events {fp_e}".format(**m))

# streaming
f = dft_reference_stream(top_k=20)
stream = StreamTSAIDA(window_min=40, window_max=200, feature_map_batch=f, distance=f,
                      reference="frozen", random_state=0)
train_scores = stream.fit(train)
live = stream.score_stream(test)
thr = pot_threshold(train_scores, alpha=0.01)
m = evaluate(train_scores, live, labels, alpha=0.01)
delay = int(np.argmax(live[800:] > thr))
print("stream: PR-AUC {pr_auc:.3f}  ROC-AUC {roc_auc:.3f}  events hit {tp_e}/{n_true_events}".format(**m),
      f" first alarm {delay} points after the anomaly starts")
