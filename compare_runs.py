"""Byte comparison of two result folders and of the regenerated original outputs vs reference.

Usage: python compare_runs.py results results_run2 --reference /path/to/v0_original/results
Writes results/DIFF_REPORT.md.  For CSV files that differ, the number of differing
cells and the largest absolute numeric difference are reported.
"""
import argparse
import csv
import hashlib
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_diff(a, b):
    ra, rb = list(csv.reader(a.open())), list(csv.reader(b.open()))
    if len(ra) != len(rb):
        return f"row count {len(ra)} vs {len(rb)}"
    cells, worst = 0, 0.0
    for x, y in zip(ra, rb):
        for u, v in zip(x, y):
            if u != v:
                cells += 1
                try:
                    worst = max(worst, abs(float(u) - float(v)))
                except ValueError:
                    worst = float("nan")
    return f"{cells} differing cells, max abs numeric difference {worst:.3g}"


def compare(a_dir, b_dir, names):
    rows = []
    for name in names:
        a, b = a_dir/name, b_dir/name
        if not a.exists() or not b.exists():
            rows.append((name, "missing in " + (str(a_dir) if not a.exists() else str(b_dir)), ""))
            continue
        same = a.read_bytes() == b.read_bytes()
        detail = "" if same or a.suffix != ".csv" else csv_diff(a, b)
        rows.append((name, "identical" if same else "DIFFERENT", detail or sha(a)[:16]))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run1", type=Path)
    ap.add_argument("run2", type=Path)
    ap.add_argument("--reference", type=Path, required=True)
    args = ap.parse_args()
    files = sorted(p.relative_to(args.run1).as_posix() for p in args.run1.rglob("*")
                   if p.is_file() and p.name != "DIFF_REPORT.md")
    run_rows = compare(args.run1, args.run2, files)
    v0_files = sorted(p.name for p in args.reference.iterdir() if p.is_file())
    v0_rows = compare(args.reference, args.run1, v0_files)
    lines = ["# DIFF_REPORT", "",
             f"## Run 1 (`{args.run1}`) vs run 2 (`{args.run2}`), same commands and seeds", "",
             "| File | Status | SHA-256 prefix or difference |", "| --- | --- | --- |"]
    lines += [f"| {a} | {b} | {c} |" for a, b, c in run_rows]
    n_same = sum(r[1] == "identical" for r in run_rows)
    lines += ["", f"{n_same} of {len(run_rows)} files are byte-identical.", "",
              f"## Original outputs: reference (`{args.reference}`) vs regenerated in run 1", "",
              "| File | Status | SHA-256 prefix or difference |", "| --- | --- | --- |"]
    lines += [f"| {a} | {b} | {c} |" for a, b, c in v0_rows]
    lines += ["", f"{sum(r[1] == 'identical' for r in v0_rows)} of {len(v0_rows)} reference files are byte-identical.", ""]
    notes = Path(__file__).resolve().parent/"DIFF_NOTES.md"
    if notes.exists():
        lines += ["## Explanations", "", notes.read_text()]
    (args.run1/"DIFF_REPORT.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
