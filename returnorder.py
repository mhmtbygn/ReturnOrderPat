"""Return-order features, exact block-permutation tests and EEG symbolization."""
import ctypes as ct
from pathlib import Path
import subprocess
import os

import numpy as np

BANDS = ((1, 4), (4, 8), (8, 13), (13, 30), (30, 45))
BAND_NAMES = ("delta", "theta", "alpha", "beta", "gamma")
REGIONS = ("FL", "FR", "TL", "TR", "OL", "OR")
ATLAS = ((0, 1, 2, 3), (10, 11, 12, 13), (4,), (9,), (5, 6), (7, 8))
K = len(ATLAS)
CHANNELS = ("AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2",
            "P8", "T8", "FC6", "F4", "F8", "AF4")


class ReturnOrder:
    def __init__(self, build_dir):
        source = Path(__file__).with_suffix(".c")
        build_dir = Path(build_dir).resolve()
        build_dir.mkdir(parents=True, exist_ok=True)
        suffix = ".dylib" if os.uname().sysname == "Darwin" else ".so"
        binary = build_dir / f"returnorder{suffix}"
        if not binary.exists() or binary.stat().st_mtime < source.stat().st_mtime:
            subprocess.run([os.environ.get("CC", "cc"), "-std=c99", "-O3",
                            "-shared", "-fPIC", str(source), "-o", str(binary)], check=True)
        self.lib = ct.CDLL(str(binary))
        word = np.ctypeslib.ndpointer(np.uint8, ndim=1, flags="C_CONTIGUOUS")
        array = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        self.lib.rop_features.argtypes = [word, ct.c_size_t, ct.c_uint, array, array, array]
        self.lib.rop_test.argtypes = [word, ct.c_size_t, ct.c_uint, ct.c_uint,
                                      ct.c_int, ct.c_uint, ct.c_uint64, array]
        self.lib.rop_surrogate.argtypes = [word, ct.c_size_t, ct.c_uint,
                                           ct.c_int, ct.c_uint64, word]
        for name in ("rop_features", "rop_test", "rop_surrogate"):
            getattr(self.lib, name).restype = None

    @staticmethod
    def _word(word, k):
        word = np.asarray(word)
        if (word.ndim != 1 or not 1 <= len(word) <= 16384 or not 2 <= k <= 32
                or not np.issubdtype(word.dtype, np.integer)
                or np.any(word < 0) or np.any(word >= k)):
            raise ValueError("Expected 1–16384 integer symbols in [0, k), with 2 <= k <= 32.")
        return np.ascontiguousarray(word, dtype=np.uint8)

    def features(self, word, k=K):
        word = self._word(word, k)
        arrays = tuple(np.zeros((k, k, k), dtype=np.float64) for _ in range(3))
        self.lib.rop_features(word, len(word), k, *arrays)
        return arrays  # R*, combined pair support, adjacent return-order score

    def surrogate(self, word, anchor, order, seed, k=K):
        word = self._word(word, k)
        if not 0 <= anchor < k or order not in (1, 2):
            raise ValueError("Unknown anchor or order.")
        out = np.empty_like(word)
        self.lib.rop_surrogate(word, len(word), anchor, order, seed, out)
        return out

    def test(self, word, order, draws, seed, k=K):
        word = self._word(word, k)
        if order not in (1, 2) or draws < 1:
            raise ValueError("Expected order 1 or 2 and at least one draw.")
        anchor = int(np.argmax(np.bincount(word, minlength=k)))
        out = np.empty(9)
        self.lib.rop_test(word, len(word), k, anchor, order, draws, seed, out)
        return out[:8].reshape(2, 4), anchor, int(out[8])


def histogram(word, width, k=K):
    ids = np.lib.stride_tricks.sliding_window_view(word, width) @ (k ** np.arange(width-1, -1, -1))
    return np.bincount(ids, minlength=k**width)


def encode_eeg(x, hop=4, fs=128):
    """Returns band words and log band power from time x channel input."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != len(CHANNELS) or len(x) % hop or not np.isfinite(x).all():
        raise ValueError("Expected finite time-by-14 EEG with length divisible by hop.")
    x = x - x.mean(axis=0)
    freq = np.fft.rfftfreq(len(x), 1/fs)
    spectrum = np.fft.rfft(x, axis=0)
    terms = []
    for lo, hi in BANDS:
        mask = (freq >= lo) & (freq < hi)
        band = np.fft.irfft(spectrum * mask[:, None], n=len(x), axis=0)
        blocks = np.square(band).reshape(-1, hop, x.shape[1]).mean(axis=1)
        energy = np.column_stack([blocks[:, cols].mean(axis=1) for cols in ATLAS])
        terms.append((np.argmax(energy, axis=1), np.log(blocks.mean(axis=0) + 1e-12)))
    return np.stack([t[0] for t in terms]), np.concatenate([t[1] for t in terms])


def log_covariance(x):
    cov = np.cov(x, rowvar=False)
    floor = max(np.trace(cov) * 1e-6 / len(cov), 1e-12)
    values, vectors = np.linalg.eigh(cov)
    log_cov = (vectors * np.log(np.maximum(values, floor))) @ vectors.T
    return log_cov[np.triu_indices(len(cov))]


def brain_collective(x):
    """Port of the archived brain_collective_pat.m feature only."""
    eps = 1e-12
    windows = np.lib.stride_tricks.sliding_window_view(x, 6, axis=0)
    centered = windows - windows.mean(axis=-1, keepdims=True)
    cov = centered @ centered.transpose(0, 2, 1) / 6
    variance = np.diagonal(cov, axis1=1, axis2=2)
    ind_raw = variance / (variance.mean(axis=1, keepdims=True) + eps)
    ind = ind_raw / (1 + ind_raw)
    abs_cov = np.abs(cov)
    np.einsum("nii->ni", abs_cov)[:] = 0
    row_sum = abs_cov.sum(axis=2)
    integ = row_sum / (row_sum.sum(axis=1, keepdims=True) + eps)
    p = abs_cov / (row_sum[:, :, None] + eps)
    chaos = -(p * np.log(p + eps)).sum(axis=2) / (np.log(x.shape[1]-1 + eps) + eps)
    prod = ind * integ * (1-chaos)
    collective = prod / (1+prod+eps)
    return np.concatenate([histogram(np.argsort(-m, axis=1, kind="stable").ravel(),
                                     2, x.shape[1]) / (m.size-1)
                           for m in (ind, integ, chaos, collective)])
