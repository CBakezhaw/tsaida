# tsaida

Anomaly detection for (multivariate) time series. It applies the AIDA
isolation score (Souto Arias, Oosterlee & Cirillo) to random subsequences
(TS-AIDA) and compares windows on their Fourier-thresholded magnitude spectra.

What's in here:

- `TSAIDA`: batch detector. Fit on normal data, score a series, get alarms
  at a chosen false alarm rate.
- `StreamTSAIDA`: causal version. The score at t only uses data up to t.
- thresholds: empirical quantile, POT, CUSUM, rolling quantile, and a
  threshold that follows level drift for streams.
- metrics: PR-AUC, normalized PR-AUC, ROC-AUC, and event based recall and F-scores.
- `tsaida.transforms`: other feature maps we tried (wavelets, DCT,
  Chebyshev, random signatures, eigenvalue spectra, cross-channel DFT).
- `tsaida.measures`: Gini / Pearson dependence signatures, one-shot,
  structural and paradigm scores.
- `tsaida.explain`: TIX (which channels are responsible for an alarm) and a
  search that refines the start and end of an alarm.

Only numpy is required. pandas is needed for the rolling stream thresholds,
and PyWavelets / scipy for the wavelet and DCT maps.

## Install

```bash
pip install git+https://github.com/CBakezhaw/tsaida.git
```

With all optional dependencies:

```bash
pip install "tsaida[all] @ git+https://github.com/CBakezhaw/tsaida.git"
```

For development:

```bash
pip install -e ".[dev]"
```

## Usage

Arrays are channels first, `(d, T)`. A 1-d array also works. Higher score =
more anomalous.

```python
from tsaida import TSAIDA, evaluate

det = TSAIDA(fpr=0.01).fit(X_train)   # X_train should be anomaly free
scores = det.score(X_test)
alarms = det.predict(X_test)          # scores > det.threshold_

m = evaluate(det.train_scores_, scores, labels, alpha=0.01)
print(m["pr_auc"], m["roc_auc"], m["recall_e"])
```

Note that `TSAIDA.score` is not causal: the windows are drawn from the whole
series. For online use:

```python
from tsaida import StreamTSAIDA, dft_reference_stream, causal_threshold

f = dft_reference_stream(top_k=20)
model = StreamTSAIDA(window_min=40, window_max=200, feature_map_batch=f, distance=f)
train_scores = model.fit(X_train)   # last 30% of train is streamed for calibration
live = model.score_stream(X_test)
alarms = live > causal_threshold(train_scores, live, alpha=0.01, mode="shift")
```

There's a small runnable example in [examples/quickstart.py](examples/quickstart.py).

## How it works

Roughly:

1. Each subsample draws a window length w in [window_min, window_max] and m
   window positions. With `window_sampling="corrected"`, long and short
   windows end up covering the series equally on average.
2. Every window is turned into its magnitude spectrum per channel. When window
   i is the reference, the others are compared to it only on i's own top_k
   frequencies (Fourier thresholding). Dropping the phase makes this
   insensitive to time shifts.
3. AIDA turns each window's distance profile into an isolation score.
   Windows that overlap too much (`exclusion_ratio`) are left out of each
   other's profiles.
4. Window scores are spread over the points they cover and averaged.

The defaults are the single config that did best over all 19 mTSBench
datasets: windows 40 to 400, `top_k=20`, Euclidean distance, local
aggregation, corrected window sampling, 200 subsamples of 15-30 windows.
Tuning the window range, `top_k` and `metric` per dataset usually helps, but
do that on validation data, not on the test labels.

## Other feature maps

Anything that maps a `(d, w)` window to a vector can go into
`ts_aida_score(feature_map=...)`. Window -> float goes into `scorer=...`.

```python
from tsaida import ts_aida_score
from tsaida.dft import dft_denoise
from tsaida.transforms import wavelet_feature_map, compose, dct_feature_map
from tsaida.measures import gini_dependence_feature_map, pearson_one_shot_scorer

kw = dict(window_min=40, window_max=200, random_state=0)
s_wav = ts_aida_score(X, feature_map=wavelet_feature_map(top_k=20), **kw)
s_dep = ts_aida_score(X, feature_map=gini_dependence_feature_map(h_max=1), **kw)
s_one = ts_aida_score(X, scorer=pearson_one_shot_scorer(), **kw)
s_cmp = ts_aida_score(X, feature_map=compose(dft_denoise(top_k=10), dct_feature_map()), **kw)
```

In `tsaida.transforms`:

- `wavelet`, `wavelet_swt`, `wavelet_spectral`, `wavelet_cross_channel`:
  DWT / SWT coefficients, log / W1 / Hellinger versions, cross-channel term
- `dct`, `chebyshev`: DCT and Chebyshev coefficients, plus `*_denoise`
- `dft_cross_channel`, `dft_cross_phase`: DFT plus a cross-channel phase term
- `random_signature`, `random_signature_rolling_stats`,
  `fourier_summary_random_signature`: randomized path signatures
- `rolling_correlation`, `rolling_asymmetry` (Gini), `eigenvalue`:
  signatures of rolling correlation paths, eigenvalue spectra
- `summary_stats`: mean / std / skew / kurtosis per channel

On mTSBench none of these beat Fourier thresholding on average, but some
do better on specific datasets.

## Explaining an alarm

```python
import numpy as np
from tsaida.explain import channel_contributions, tix, WindowScorer, grid_search

# which channels make X[:, s:s+w] anomalous? (compared to train windows)
starts = np.random.default_rng(0).choice(X_train.shape[1] - w, 256)
refs = np.stack([X_train[:, r:r + w] for r in starts])
C = channel_contributions(X[:, s:s + w], refs)
ranking = np.argsort(tix(C, rng=0))[::-1]

# refine the alarm boundaries on the top channel (note: time first here)
factory = lambda k: WindowScorer(X.T, X_train.T, [ranking[0]], np.random.default_rng(k),
                                 rep="raw", score="isolation")
best = grid_search(factory, peak=s + w // 2, domain=(s - 200, s + w + 200), max_len=400)["best"]
```

Honest caveat: on SMD, TIX was better than picking channels at random, but
not better than just ranking channels by their own score (`marginal_scores`)
or by max |z|. The boundary search helps when an alarm is badly placed, and
can make a good one worse.

## Tests

```bash
pytest
```

## Reference

L. Souto Arias, C. W. Oosterlee, P. Cirillo. AIDA: Analytic Isolation and
Distance-based Anomaly Detection Algorithm. arXiv:2212.02645.
