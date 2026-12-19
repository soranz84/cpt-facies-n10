"""LaTeX tables for the borehole-geophysics section."""
import io
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")
DST = os.path.join(ROOT, "report", "tables")
BS = "\\"


def w(name, text):
    with io.open(os.path.join(DST, name), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print("wrote", name)


byf = pd.read_csv(os.path.join(TAB, "ps_by_facies.csv"), index_col=0)
rows = []
for f, r in byf.iterrows():
    rows.append(f"F{int(f)} & {int(r.n)} & {r.G0:.0f} & {r.G0_qt:.0f} & "
                f"{r.vs:.0f} & {r.GR:.0f} & {r.Qtn:.0f} " + BS * 2)
w("tab_ps.tex",
  BS + "begin{tabular}{@{}lrrrrrr@{}}" + "\n" + BS + "toprule\n"
  + "& {" + BS + "textbf{samples}} & {" + BS + "textbf{$G_0$ [MPa]}} & {" + BS
  + "textbf{$G_0/q_t$}} & {" + BS + "textbf{$V_s$ [m/s]}} & {" + BS
  + "textbf{GR [API]}} & {" + BS + "textbf{$Q_{tn}$}} " + BS * 2 + "\n"
  + BS + "midrule\n" + "\n".join(rows) + "\n" + BS + "bottomrule\n"
  + BS + "end{tabular}\n")

geol = pd.read_parquet(os.path.join(OUT, "geol_facies.parquet"))
ct = pd.crosstab(geol.lith, geol.facies, normalize="index")
cnt = geol.lith.value_counts()
order = ["clay", "silt", "fine sand", "medium sand", "coarse sand", "sand", "peat", "other"]
order = [o for o in order if o in ct.index]
rows = []
for l in order:
    cells = " & ".join(("%.0f" % (100 * ct.loc[l, f])) if f in ct.columns else "0"
                       for f in range(1, 7))
    rows.append(f"{l} & {int(cnt[l])} & {cells} " + BS * 2)
w("tab_lith.tex",
  BS + "begin{tabular}{@{}lrrrrrrr@{}}" + "\n" + BS + "toprule\n"
  + BS + "textbf{described unit} & {" + BS + "textbf{layers}} & "
  + " & ".join("{" + BS + "textbf{F%d}}" % f for f in range(1, 7)) + " " + BS * 2
  + "\n" + BS + "midrule\n" + "\n".join(rows) + "\n" + BS + "bottomrule\n"
  + BS + "end{tabular}\n")
