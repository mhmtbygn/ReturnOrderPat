"""Re-evaluate alpha under two alternative nonoverlapping block sizes."""
import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from returnorder import ReturnOrder, encode_eeg
from run_experiments import SEED, get_files, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--build", type=Path, default=Path(".build"))
    parser.add_argument("--draws", type=int, default=199)
    args = parser.parse_args()
    paths = get_files(args.dataset)
    op = ReturnOrder(args.build)
    rng = np.random.default_rng(SEED+3)
    rows = []
    for path in paths:
        x = loadmat(path, variable_names=["data"])["data"].T
        for hop in (2, 8):
            word = encode_eeg(x, hop)[0][2]
            for order in (1, 2):
                seed = int(rng.integers(2**63))
                stat, _, _ = op.test(word, order, args.draws, seed)
                rows.append(dict(file=path.name, hop=hop, order=order,
                                 p=min(1, 2*stat[:, 1].min()), seed=seed,
                                 variable=bool(stat[:, 3].max() > 1e-12)))
    summary = []
    for hop in (2, 8):
        for order in (1, 2):
            records = [s for s in rows if s["hop"] == hop and s["order"] == order]
            count = sum(r["p"] <= .05 for r in records)
            summary.append(dict(hop=hop, order=order, n=len(records),
                                rejected=count, fraction=count/len(records),
                                variable_null=sum(r["variable"] for r in records)))
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output/"alpha_hop_sensitivity.csv", summary)
    write_csv(args.output/"alpha_hop_tests.csv", rows)


if __name__ == "__main__":
    main()
