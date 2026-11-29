"""Download helpers for the examples (not part of the tsaida package).

SMD = Server Machine Dataset (Su et al., KDD 2019, OmniAnomaly), MIT license.
28 machines, 38 metrics each, separate train / test files and point labels
for test. Files get cached in examples/data/ on first use.
"""

import shutil
import ssl
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data"
SMD_URL = "https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/ServerMachineDataset"

SMD_MACHINES = [f"machine-1-{i}" for i in range(1, 9)] + \
               [f"machine-2-{i}" for i in range(1, 10)] + \
               [f"machine-3-{i}" for i in range(1, 12)]


def _ssl_context():
    # python.org Python on macOS has no CA certificates by default, certifi fixes that
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _fetch(url, path):
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url}")
    tmp = path.with_suffix(".part")
    try:
        with urllib.request.urlopen(url, context=_ssl_context(), timeout=60) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
    except urllib.error.URLError as exc:
        tmp.unlink(missing_ok=True)
        if isinstance(exc.reason, ssl.SSLCertVerificationError):
            raise RuntimeError("SSL certificate check failed: `pip install certifi` "
                               "(or run 'Install Certificates.command' from your Python folder)") from exc
        raise
    tmp.rename(path)
    return path


def load_smd(machine="machine-1-1", data_dir=DATA_DIR):
    """Returns X_train (38, T_train), X_test (38, T_test), labels (T_test,) bool.

    Channels first, like tsaida expects. The values are already scaled to [0, 1].
    """
    if machine not in SMD_MACHINES:
        raise ValueError(f"unknown machine {machine!r}")
    data_dir = Path(data_dir) / "SMD"
    out = []
    for part in ("train", "test", "test_label"):
        path = _fetch(f"{SMD_URL}/{part}/{machine}.txt", data_dir / part / f"{machine}.txt")
        out.append(np.loadtxt(path, delimiter=","))
    X_train, X_test, labels = out
    return X_train.T, X_test.T, labels.astype(bool)
