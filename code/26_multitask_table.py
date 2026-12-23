"""LaTeX table for the multi-task experiment."""
import io
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = os.path.join(ROOT, "analysis", "out", "tables")
DST = os.path.join(ROOT, "report", "tables")
BS = "\\"

d = pd.read_csv(os.path.join(TAB, "multitask.csv"))
label = {"single": "three independent LightGBM models",
         "multi": "multi-task MLP (shared trunk, 3 heads)",
         "chain": "chained: fines $\\to$ $d_{60}$ $\\to$ $C_U$",
         "chain_rev": "chained in reverse order"}
rows = []
for _, r in d.iterrows():
    rows.append(f"{label[r.model]} & {r.r2_fines:.3f} & {r.r2_D60:.3f} & "
                f"{r.r2_Cu:.3f} " + BS * 2)
body = ("\n".join(rows))
with io.open(os.path.join(DST, "tab_multitask.tex"), "w", encoding="utf-8",
             newline="\n") as fh:
    fh.write(BS + "begin{tabular}{@{}lrrr@{}}" + "\n" + BS + "toprule\n"
             + "& {" + BS + "textbf{fines $R^2$}} & {" + BS + "textbf{$d_{60}$ $R^2$}} & {"
             + BS + "textbf{$C_U$ $R^2$}} " + BS * 2 + "\n" + BS + "midrule\n"
             + body + "\n" + BS + "bottomrule\n" + BS + "end{tabular}\n")
print("wrote tab_multitask.tex")
