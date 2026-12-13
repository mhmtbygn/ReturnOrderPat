"""Write Python reference values for matlab/test_returnorder_moments.m (one-based symbols)."""
from pathlib import Path

import os
import numpy as np

from eeg_common import load_signals
from returnorder import encode_eeg
from returnorder_moments import pair_moments, test_anchor

HERE = Path(__file__).resolve().parent


def main():
    rng = np.random.default_rng(2026)
    words = [(rng.integers(4, size=int(rng.integers(20, 90))), 4) for _ in range(12)]
    try:
        names, _, _, signals = load_signals(os.environ.get("RETURNORDER_DATA", "dataset"))
        words.append((encode_eeg(signals[names.index("0_0_101.mat")])[0][2], 6))
    except Exception:
        pass
    lines, rows = [], []
    for wid, (w, k) in enumerate(words):
        lines.append(" ".join(str(int(s)+1) for s in w))
        for a in sorted({test_anchor(w, k), 0}):
            for order in (1, 2):
                for r in pair_moments(w, a, order, k):
                    rows.append([wid, k, a+1, order, r["i"]+1, r["j"]+1, r["D_plus"], r["D_minus"], r["H_plus"],
                                 r["H_minus"], r["E_D"], r["Var_D"], r["Cov_plus_minus"], r["Z"]])
    (HERE/"matlab"/"moment_reference_words.txt").write_text("\n".join(lines)+"\n")
    header = "word_id,K,anchor,order,i,j,D_plus,D_minus,H_plus,H_minus,E_D,Var_D,Cov_plus_minus,Z"
    with open(HERE/"matlab"/"moment_reference.csv", "w") as f:
        f.write(header+"\n")
        for r in rows:
            f.write(",".join("NaN" if isinstance(v, float) and np.isnan(v) else repr(float(v)) if isinstance(v, float) else str(v)
                             for v in r)+"\n")
    print(f"{len(words)} words, {len(rows)} reference rows")


if __name__ == "__main__":
    main()
