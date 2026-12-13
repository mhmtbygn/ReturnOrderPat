"""Shared EEG loading (with a verified cache) and helpers for the analysis scripts."""
import csv
import hashlib
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from run_experiments import get_files

HERE = Path(__file__).resolve().parent
SEED = 7612026


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fieldnames=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_signals(dataset, inventory=None, cache_dir=HERE/".cache"):
    """Return (names, labels, groups, signals[N, 640, 14]) in filename order.

    The cache stores the arrays exactly as run_experiments.py builds them
    (time x channel, C-contiguous float64). If `inventory` (an inventory.csv written
    by run_experiments.py, normally <--original>/inventory.csv) exists, every signal
    is checked against its SHA-256. Otherwise the hashes are computed from the
    dataset and no comparison is made (a note is printed)."""
    paths = get_files(Path(dataset))
    names = [p.name for p in paths]
    cache = Path(cache_dir)/"eeg_signals.npy"
    if cache.exists():
        signals = np.load(cache)
        if signals.shape[0] != len(names):
            signals = None
    else:
        signals = None
    if signals is None:
        signals = np.stack([np.ascontiguousarray(loadmat(p, variable_names=["data"])["data"].T)
                            for p in paths])
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, signals)
    hashes = [hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest() for x in signals]
    if inventory is not None and Path(inventory).exists():
        reference = {r["file"]: r["signal_sha256"] for r in read_csv(inventory)}
        for name, h in zip(names, hashes):
            if reference.get(name) != h:
                raise ValueError(f"Signal hash mismatch for {name}")
    else:
        print(f"note: no inventory file ({inventory}); signal hashes computed from the dataset, not compared",
              flush=True)
    labels = np.array([int(n.split("_")[0]) for n in names])
    groups = np.array([int(n.split("_")[1]) for n in names])
    return names, labels, groups, signals


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (np.nan, np.nan)
    p = k/n
    den = 1 + z*z/n
    c = (p + z*z/(2*n))/den
    h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/den
    return (c-h, c+h)
