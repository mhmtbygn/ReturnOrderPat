"""Extension helpers: local-motif test under the block ensemble and a uniform sampler of the
full first-order transition-count class (Euler-walk shuffle)."""
import ctypes as ct
import os
from pathlib import Path
import subprocess

import numpy as np


class MotifTest:
    """rox_motif_test from returnorder_ext2.c (same permutation stream as rop_test)."""

    def __init__(self, build_dir=".build"):
        here = Path(__file__).resolve().parent
        srcs = [here/n for n in ("returnorder_ext2.c", "returnorder_ext.c", "returnorder.c")]
        build_dir = Path(build_dir).resolve()
        build_dir.mkdir(parents=True, exist_ok=True)
        binary = build_dir/"returnorder_ext2.so"
        if not binary.exists() or binary.stat().st_mtime < max(s.stat().st_mtime for s in srcs):
            subprocess.run([os.environ.get("CC", "cc"), "-std=c99", "-O3", "-shared", "-fPIC", "-I", str(here),
                            str(srcs[0]), "-o", str(binary), "-lm"], check=True)
        self.lib = ct.CDLL(str(binary))
        word = np.ctypeslib.ndpointer(np.uint8, ndim=1, flags="C_CONTIGUOUS")
        uint = np.ctypeslib.ndpointer(np.uint32, ndim=1, flags="C_CONTIGUOUS")
        array = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        self.lib.rox_motif_test.argtypes = [word, ct.c_size_t, ct.c_uint, ct.c_uint, ct.c_int, ct.c_uint,
                                            ct.c_uint64, ct.c_uint, uint, array]
        self.lib.rox_motif_test.restype = ct.c_int

    def __call__(self, word, anchor, order, draws, seed, k, lengths=(4, 5)):
        w = np.ascontiguousarray(word, dtype=np.uint8)
        L = np.ascontiguousarray(lengths, dtype=np.uint32)
        out = np.zeros(5 + 3*len(L))
        if self.lib.rox_motif_test(w, len(w), k, int(anchor), order, draws, seed, len(L), L, out):
            raise RuntimeError("rox_motif_test failed")
        res = dict(T_all=out[0], p_all=out[1], T_adj=out[2], p_adj=out[3], blocks=int(out[4]))
        for i, l in enumerate(lengths):
            res[f"chi2_{l}"], res[f"p_{l}gram"], res[f"cells_{l}"] = out[5+3*i], out[6+3*i], int(out[7+3*i])
        return res


def euler_shuffle(word, rng):
    """Uniform random word with the same first symbol and the same directed bigram counts
    (Kandel et al. 1996 / Altschul-Erickson 1985): uniform last-exit arborescence toward the
    final symbol by Wilson's loop-erased walk, random order of the other exits, Euler walk."""
    word = [int(s) for s in word]
    first, last = word[0], word[-1]
    edges = {}
    for u, v in zip(word[:-1], word[1:]):
        edges.setdefault(u, []).append(v)
    in_tree = {last}
    nxt = {}
    for v in sorted(edges):
        u = v
        while u not in in_tree:
            nxt[u] = int(rng.integers(len(edges[u])))
            u = edges[u][nxt[u]]
        u = v
        while u not in in_tree:
            in_tree.add(u)
            u = edges[u][nxt[u]]
    order = {}
    for v, out in edges.items():
        if v in nxt:
            rest = out[:nxt[v]] + out[nxt[v]+1:]
            order[v] = [rest[i] for i in rng.permutation(len(rest))] + [out[nxt[v]]]
        else:
            order[v] = [out[i] for i in rng.permutation(len(out))]
    pos = {v: 0 for v in order}
    seq = [first]
    u = first
    for _ in range(len(word)-1):
        v = order[u][pos[u]]
        pos[u] += 1
        seq.append(v)
        u = v
    return np.asarray(seq)
