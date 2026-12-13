"""Boundary-control encoder: symmetric reflection padding instead of circular projection.

encode_eeg_reflect follows encode_eeg (returnorder.py) step by step except for the band
projection: the mean-removed segment is extended by PAD samples of whole-sample
symmetric reflection on each side (numpy.pad mode "reflect", which does not repeat the
edge sample), the real symmetric Fourier band mask is applied on the padded length
(640 + 2*PAD), and the result is trimmed back to the original 640 samples before the
block energies and region argmax are computed.  Reflection padding commutes with time
reversal (the left pad of the reversed segment is the reversed right pad), and the
band mask commutes with circular reversal, so reversing the raw EEG reverses the
symbol word in exact arithmetic.
"""
import numpy as np

from returnorder import ATLAS, BANDS, CHANNELS

PAD = 128   # 1 s at 128 Hz on each side


def encode_eeg_reflect(x, hop=4, fs=128, pad=PAD):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != len(CHANNELS) or len(x) % hop or not np.isfinite(x).all():
        raise ValueError("Expected finite time-by-14 EEG with length divisible by hop.")
    if not 0 < pad < len(x):
        raise ValueError("pad must be positive and shorter than the segment")
    n = len(x)
    x = x - x.mean(axis=0)
    xp = np.pad(x, ((pad, pad), (0, 0)), mode="reflect")
    freq = np.fft.rfftfreq(len(xp), 1/fs)
    spectrum = np.fft.rfft(xp, axis=0)
    terms = []
    for lo, hi in BANDS:
        mask = (freq >= lo) & (freq < hi)
        band = np.fft.irfft(spectrum * mask[:, None], n=len(xp), axis=0)[pad:pad+n]
        blocks = np.square(band).reshape(-1, hop, x.shape[1]).mean(axis=1)
        energy = np.column_stack([blocks[:, cols].mean(axis=1) for cols in ATLAS])
        terms.append((np.argmax(energy, axis=1), np.log(blocks.mean(axis=0) + 1e-12)))
    return np.stack([t[0] for t in terms]), np.concatenate([t[1] for t in terms])
