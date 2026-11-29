# TS-AIDA on one SMD server machine: batch, streaming, and which channels.
#
#   python examples/smd.py                 # machine-1-1
#   python examples/smd.py machine-2-3
#
# Downloads ~20 MB the first time (cached in examples/data/).
# Plots to examples/smd_<machine>.png if matplotlib is installed.

import sys
import time
from pathlib import Path

import numpy as np

from example_data import load_smd
from tsaida import TSAIDA, StreamTSAIDA, causal_threshold, dft_reference_stream, evaluate
from tsaida.explain import channel_contributions, tix
from tsaida.metrics import segments

machine = sys.argv[1] if len(sys.argv) > 1 else "machine-1-1"
X_train, X_test, labels = load_smd(machine)
print(f"{machine}: {X_train.shape[0]} channels, train {X_train.shape[1]}, test {X_test.shape[1]}, "
      f"{len(segments(labels))} anomalies ({labels.mean():.1%} of test points)")

FPR = 0.01


def report(name, m):
    print(f"{name:8s} PR-AUC {m['pr_auc']:.3f} (norm {m['pr_auc_norm']:.3f})  ROC-AUC {m['roc_auc']:.3f}  "
          f"anomalies found {m['tp_e']}/{m['n_true_events']}  false alarm events {m['fp_e']}  "
          f"point FPR {m['fpr']:.3f}")


# batch: default config, not tuned for SMD
t0 = time.time()
det = TSAIDA(fpr=FPR).fit(X_train)
scores = det.score(X_test)
report("batch", evaluate(det.train_scores_, scores, labels, alpha=FPR))
print(f"         ({time.time() - t0:.0f} s)")

# streaming: score at t only uses data up to t.
# reservoir: references keep getting updated with (non-alarming) windows,
# stride=10: only score every 10th point per subsample (much faster),
# shift: the threshold follows the median when the level drifts.
# Harder than batch here: the test part has a daily pattern train doesn't have.
t0 = time.time()
f = dft_reference_stream(top_k=20)
stream = StreamTSAIDA(window_min=40, window_max=400, feature_map_batch=f, distance=f,
                      reference="reservoir", guard_quantile=0.99,
                      stride=10, stride_phase="staggered", random_state=0)
train_live = stream.fit(X_train)
live = stream.score_stream(X_test)
thr = causal_threshold(train_live, live, alpha=FPR, mode="shift")
alarms = live > thr
m = evaluate(train_live, live, labels, alpha=FPR)
found = sum(alarms[s:e].any() for s, e in segments(labels))
print(f"stream   PR-AUC {m['pr_auc']:.3f} (norm {m['pr_auc_norm']:.3f})  ROC-AUC {m['roc_auc']:.3f}  "
      f"anomalies found {found}/{m['n_true_events']}  point FPR {(alarms & ~labels).mean() / (~labels).mean():.3f}")
print(f"         ({time.time() - t0:.0f} s)")

delays = []
for s, e in segments(labels):
    hit = np.flatnonzero(alarms[s:e])
    if hit.size:
        delays.append(hit[0])
if delays:
    print(f"         first stream alarm after {int(np.median(delays))} points (median over detected anomalies)")

# which channels? TIX on the batch score peak inside each detected anomaly
w = 100
rng = np.random.default_rng(0)
starts = rng.choice(X_train.shape[1] - w, size=256, replace=False)
refs = np.stack([X_train[:, s:s + w] for s in starts])
alarm_b = det.predict(X_test)
print("\ntop channels per detected anomaly (TIX):")
for s, e in segments(labels):
    if not alarm_b[s:e].any():
        continue
    peak = s + int(np.argmax(scores[s:e]))
    a = min(max(0, peak - w // 2), X_test.shape[1] - w)
    ranking = np.argsort(tix(channel_contributions(X_test[:, a:a + w], refs), rng=0))[::-1]
    print(f"  [{s}, {e}): channels {ranking[:3].tolist()}")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit(0)

fig, ax = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
ax[0].plot(X_test.T, lw=0.4)
ax[0].set_ylabel("metrics")
for a, (name, s) in zip(ax[1:], [("batch score", scores), ("stream score", live)]):
    a.plot(s, lw=0.6, color="k")
    a.set_ylabel(name)
ax[2].plot(thr, lw=0.8, color="tab:red", label="threshold")
ax[2].legend(loc="upper left")
for a in ax:
    for s, e in segments(labels):
        a.axvspan(s, e, color="tab:orange", alpha=0.25, lw=0)
ax[-1].set_xlabel("test time step (orange = labelled anomaly)")
fig.suptitle(f"SMD {machine}")
fig.tight_layout()
out = Path(__file__).parent / f"smd_{machine}.png"
fig.savefig(out, dpi=120)
print(f"\nplot saved to {out}")
