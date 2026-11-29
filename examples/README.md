# Examples

- `quickstart.py`: toy 2-channel series, no downloads.
- `smd.py`: one machine of the Server Machine Dataset (SMD), batch and
  streaming detection plus TIX channel ranking.
- `example_data.py`: download + cache helper used by the SMD example.

## SMD

SMD (Su et al., "Robust anomaly detection for multivariate time series
through stochastic recurrent neural network", KDD 2019) has 28 server
machines with 38 metrics each, a train part without labels and a labelled
test part. The files come straight from the
[OmniAnomaly repo](https://github.com/NetManAIOps/OmniAnomaly) (MIT license),
about 20 MB per machine, cached in `examples/data/`.

```bash
pip install matplotlib certifi   # optional: plot, and SSL certificates on macOS
python examples/smd.py            # machine-1-1
python examples/smd.py machine-3-7
```

Output for machine-1-1 (default settings, nothing tuned for SMD):

```
machine-1-1: 38 channels, train 28479, test 28479, 8 anomalies (9.5% of test points)
batch    PR-AUC 0.801 (norm 0.780)  ROC-AUC 0.971  anomalies found 4/8  false alarm events 0  point FPR 0.001
stream   PR-AUC 0.529 (norm 0.480)  ROC-AUC 0.927  anomalies found 3/8  point FPR 0.048
         first stream alarm after 134 points (median over detected anomalies)

top channels per detected anomaly (TIX):
  [16963, 17517): channels [33, 29, 26]
  [18071, 18528): channels [0, 19, 12]
  ...
```

Takes about 30 s, almost all of it the streaming part.

The batch score is clearly better than the streaming one here. The second
half of the test data has a daily pattern that never shows up in train, and
a causal detector has to learn that on the fly. The reservoir references and
the `shift` threshold help, but not completely. Batch scoring cheats a bit:
it compares each window with windows from the whole test series, future
included.

If downloading fails with `CERTIFICATE_VERIFY_FAILED` (python.org Python on
macOS), `pip install certifi` or run "Install Certificates.command" from your
Python folder.
