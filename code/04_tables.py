"""Emit complete LaTeX table environments for the report (report/tables/*.tex).

The fragments contain the full tabular/longtable environment so that they can be
\\input from inside a float without breaking the booktabs rules.
"""
import io
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")
DST = os.path.join(ROOT, "report", "tables")
os.makedirs(DST, exist_ok=True)

feat = pd.read_parquet(os.path.join(OUT, "features.parquet"))
sites = pd.read_csv(os.path.join(OUT, "cpt_sites.csv")).set_index("site")
cent = pd.read_csv(os.path.join(TAB, "facies_centroids.csv"), index_col=0)
meta = json.load(open(os.path.join(OUT, "cluster_meta.json")))


def w(name, text):
    with io.open(os.path.join(DST, name), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print("wrote", name, len(text), "chars")


# ---------------------------------------------------------------- facies table
labels = {1: "very soft / loose", 2: "soft", 3: "medium dense", 4: "dense",
          5: "very dense", 6: "extremely dense"}
rows = []
for f, r in cent.iterrows():
    rows.append(f"{int(f)} & {labels[int(f)]} & {r.n:.0f} & {100*r.share:.1f} & "
                f"{r.Qtn:.0f} & {r.Qtn_min:.0f}--{r.Qtn_max:.0f} & {r.Fr:.2f} & "
                f"{r.Ic:.2f} & {r.z:.0f} & {r.z_q1:.0f}--{r.z_q3:.0f} \\\\")
head = (r"& \textbf{Label} & {\textbf{intervals}} & {\textbf{share [\%]}} & "
        r"{\textbf{$Q_{tn}$}} & {\textbf{10--90\%}} & {\textbf{$F_r$ [\%]}} & "
        r"{\textbf{$I_c$}} & {\textbf{$z$ [m]}} & {\textbf{quartiles}} \\")
w("tab_facies.tex",
  "\\begin{tabular}{@{}clrrrcrrrc@{}}\n\\toprule\n" + head +
  "\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ------------------------------------------------------------- crosstab facies/SBT
ct = pd.crosstab(feat.facies, feat.sbt, normalize="index").reindex(
    columns=["7", "6", "5", "4", "3"], fill_value=0)
names = {"7": "7 (gravelly sand)", "6": "6 (clean sand)", "5": "5 (sand mix)",
         "4": "4 (silt mix)", "3": "3 (clay)"}
lines = [f"F{int(f)} & " + " & ".join(f"{100*v:.0f}" for v in ct.loc[f].values) + r" \\"
         for f in ct.index]
w("tab_crosstab.tex",
  "\\begin{tabular}{@{}lrrrrr@{}}\n\\toprule\n"
  "\\textbf{Facies} & \\multicolumn{5}{c}{\\textbf{share in Robertson zone [\\%]}} \\\\\n"
  "\\cmidrule(lr){2-6}\n"
  "& " + " & ".join(names[c] for c in ct.columns) + " \\\\\n\\midrule\n" +
  "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

# ------------------------------------------------------------------- site table
d = feat.groupby("site").agg(zmax=("z", "max"), n=("z", "size"),
                             fac=("facies", lambda s: int(s.mode().iloc[0])))
d = d.join(sites[["east", "north", "wdep", "n_push", "vessel", "date"]])
d = d.sort_values("north")
vmap = {"MV Fugro Quest": "Quest", "MV Fugro Voyager": "Voyager"}
lines = []
for s, r in d.iterrows():
    name = s.replace("_CPT", "").replace("_SAM", "$^{s}$").replace("N10_", "")
    lines.append(f"{name} & {r.east/1000:.2f} & {r.north/1000:.2f} & {r.wdep:.1f} & "
                 f"{r.zmax:.1f} & {int(r.n_push)} & {int(r.n)} & F{int(r.fac)} & "
                 f"{vmap.get(r.vessel, r.vessel)} \\\\")
hdr = ("\\toprule\n\\textbf{ID} & {\\textbf{E [km]}} & {\\textbf{N [km]}} & "
       "{\\textbf{WD [m]}} & {\\textbf{$z_{max}$ [m]}} & {\\textbf{pushes}} & "
       "{\\textbf{intervals}} & {\\textbf{mode}} & {\\textbf{vessel}} \\\\\n\\midrule\n")
w("tab_sites.tex",
  "{\\small\n\\begin{longtable}{@{}lrrrrrrll@{}}\n" + hdr +
  "\\endfirsthead\n" + hdr + "\\endhead\n\\bottomrule\n\\endfoot\n" +
  "\n".join(lines) + "\n\\end{longtable}}\n")
print(f"{len(lines)} soundings in appendix table")
