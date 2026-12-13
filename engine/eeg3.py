"""EEG encoders for MS-ReturnOrderPat: band projection (circular FFT mask, reflection padding,
zero-phase Butterworth, zero-phase FIR), block length and start offset, dominant or relative-energy symbols."""
import os
import sys
from pathlib import Path

import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eeg_common import load_signals, read_csv  # noqa: E402
from returnorder import ATLAS, BANDS  # noqa: E402

FS = 128
DATA = Path(os.environ.get("RETURNORDER_DATA", str(ROOT / "dataset")))


def signals_and_meta():
    names, lab, grp, sig = load_signals(DATA, ROOT / "results" / "inventory.csv", cache_dir=ROOT / ".cache")
    return sig, list(names), np.asarray(lab), np.asarray(grp)


def band_project(x, band, method):
    lo, hi = BANDS[band]
    x = np.asarray(x, float) - np.mean(x, axis=0)
    n = len(x)
    if method == "circular":
        f = np.fft.rfftfreq(n, 1 / FS)
        return np.fft.irfft(np.fft.rfft(x, axis=0) * ((f >= lo) & (f < hi))[:, None], n=n, axis=0)
    if method == "reflect":
        pad = 128
        xp = np.pad(x, ((pad, pad), (0, 0)), mode="reflect")
        f = np.fft.rfftfreq(len(xp), 1 / FS)
        y = np.fft.irfft(np.fft.rfft(xp, axis=0) * ((f >= lo) & (f < hi))[:, None], n=len(xp), axis=0)
        return y[pad:pad + n]
    if method == "butterworth":
        sos = signal.butter(4, [lo, hi], btype="bandpass", fs=FS, output="sos")
        return signal.sosfiltfilt(sos, x, axis=0, padtype="even", padlen=127)
    if method == "fir":
        taps = signal.firwin(129, [lo, hi], pass_zero=False, fs=FS)
        return signal.filtfilt(taps, [1.0], x, axis=0, padtype="even", padlen=127)
    raise ValueError(method)


def symbolize(y, hop, offset=0, rule="dominant"):
    n = (len(y) - offset) // hop
    seg = y[offset:offset + n * hop]
    blocks = np.square(seg).reshape(n, hop, y.shape[1]).mean(1)
    energy = np.column_stack([blocks[:, list(c)].mean(1) for c in ATLAS])
    if rule == "relative":
        energy = energy / np.maximum(energy.mean(0, keepdims=True), 1e-30)
    return np.argmax(energy, 1).astype(np.uint8)


def encode(x, band=2, hop=4, offset=0, method="circular", rule="dominant"):
    return symbolize(band_project(x, band, method), hop, offset, rule)
