#!/usr/bin/env python3
"""Collects every result CSV, the number trace and the motif comparator into one Excel workbook.
Usage: python3 -I engine/make_workbook.py OUT.xlsx"""
import sys
from pathlib import Path

import pandas as pd
from openpyxl.styles import Font

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1])
files = sorted((ROOT / "results_engine").glob("*.csv")) + sorted((ROOT / "results_ext").glob("*.csv")) + sorted((ROOT / "results_ext").glob("*.csv"))
extra = [ROOT / "results" / "motif_comparator_summary.csv", ROOT.parent / "paper" / "NUMBER_TRACE.csv"]
desc = {
    "theory": "exact checks of the theorems", "multimark": "multi-mark stochastic return processes",
    "physics": "exclusion, Ising and Brownian simulations", "ms_": "EEG multiscale analysis",
    "baselines": "established statistics on EEG and synthetic words", "class": "grouped classification",
    "xai": "explanation examples", "bench": "computation times", "bc_": "Brain Collective rank streams",
    "check_props": "checks of Mathematical Supplement statements", "reproducibility": "second execution compared with the first",
    "motif_comparator": "return order against motif tests", "NUMBER_TRACE": "source of every manuscript number", "ext_": "extension analyses",
}
index = []
with pd.ExcelWriter(OUT, engine="openpyxl") as xw:
    pd.DataFrame().to_excel(xw, sheet_name="index")
    for f in files + [e for e in extra if e.exists()]:
        df = pd.read_csv(f, keep_default_na=False, na_values=[""])
        name = (("ext_" if "results_ext" in str(f) else "") + f.stem)[:31]
        if name in [i["sheet"] for i in index]:
            name = name[:28] + str(len(index))
        df.to_excel(xw, sheet_name=name, index=False)
        d = next((v for k, v in desc.items() if name.startswith(k) or f.stem.startswith(k)), "")
        index.append(dict(sheet=name, source_file=str(f.relative_to(ROOT.parent)), rows=len(df), columns=df.shape[1], content=d))
    pd.DataFrame(index).to_excel(xw, sheet_name="index", index=False)
    normal = next(st for st in xw.book._named_styles if st.name == "Normal")
    normal.font = Font(name="Times New Roman", size=12)
    for ws in xw.book.worksheets:
        for c in ws[1]:
            c.font = Font(name="Times New Roman", size=12, bold=True)
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = min(40, max(10, max(len(str(c.value or "")) for c in col[:50]) + 2))
        ws.freeze_panes = "A2"
print("sheets", len(index) + 1)
