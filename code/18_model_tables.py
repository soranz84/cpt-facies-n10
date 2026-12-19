"""LaTeX tables for the model benchmark and the geotechnical model."""
import ast
import io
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


# --------------------------------------------------------------- benchmark table
b = pd.read_csv(os.path.join(TAB, "model_benchmark.csv"))
gnn = pd.read_csv(os.path.join(TAB, "gnn_benchmark.csv"))

names = {
    "Ridge (linear)": "Ridge (linear)",
    "Random forest": "Random forest (400 trees)",
    "Hist gradient boosting": "Hist.\\ gradient boosting",
    "LightGBM": "LightGBM",
    "XGBoost": "XGBoost",
    "ANN (MLP 64-32)": "ANN (MLP 64--32)",
    "TabPFN (foundation model)": "TabPFN (foundation model)",
    "HGB + spatial IDW": "boosting + spatial IDW",
    "TabPFN + spatial IDW": "TabPFN + spatial IDW",
    "Logistic regression": "Logistic regression",
}
rows = []
order = ["Ridge (linear)", "Random forest (400 trees)", "Hist.\\ gradient boosting",
         "LightGBM", "XGBoost", "ANN (MLP 64--32)", "TabPFN (foundation model)",
         "boosting + spatial IDW", "TabPFN + spatial IDW"]
inv = {v: k for k, v in names.items()}
for disp in order:
    key = inv[disp]
    cells = []
    for tgt, fmt in [("fines", "{:.3f}"), ("G0", "{:.3f}")]:
        r = b[(b.target == tgt) & (b.model.str.endswith(key))]
        cells.append(fmt.format(r.r2.iloc[0]) if len(r) else "--")
    rows.append(f"{disp} & {cells[0]} & {cells[1]} " + BS * 2)

for _, r in gnn.iterrows():
    pass
gcn = gnn[gnn.model == "GCN"].iloc[0]
gat = gnn[gnn.model == "GAT"].iloc[0]
rows.append("GCN (graph, $k$=6) & %.3f & -- " % gcn.r2 + BS * 2)
rows.append("GAT (graph attention) & %.3f & -- " % gat.r2 + BS * 2)
lith = b[b.target == "lithology"]
lithline = " & ".join("%.3f (%.2f)" % (r.r2, r.mae) for _, r in lith.iterrows())
w("tab_bench.tex",
  BS + "begin{tabular}{@{}lrr@{}}" + "\n" + BS + "toprule\n"
  + BS + "textbf{model} & {" + BS + "textbf{fines $R^2$}} & {" + BS
  + "textbf{$G_0$ $R^2$}} " + BS * 2 + "\n" + BS + "midrule\n"
  + "\n".join(rows) + "\n" + BS + "bottomrule\n" + BS + "end{tabular}\n")
print("lithology:", lithline)

# ------------------------------------------------------------ geotechnical model
u = pd.read_csv(os.path.join(TAB, "geomodel_units.csv"))
rows = []
for _, r in u.iterrows():
    rows.append(
        f"{r.unit} & {r.top:.0f}--{r.bottom:.0f} & {r.gamma:.1f} & {r.phi:.1f} & "
        f"{r.c:.1f} & {r.E50:.1f} & {r.G0:.0f} & {r.nu:.2f} & {r.Qtn:.0f} & "
        f"{int(r.n_phi)} & {int(r.n_G0)} " + BS * 2)
w("tab_geomodel.tex",
  BS + "begin{tabular}{@{}lrrrrrrrrrr@{}}" + "\n" + BS + "toprule\n"
  + BS + "textbf{unit} & {" + BS + "textbf{depth [m]}} & {" + BS
  + "textbf{$" + BS + "gamma$ [kN/m³]}} & {" + BS + "textbf{$" + BS + "varphi'$ [$"
  + BS + "circ$]}} & {" + BS + "textbf{$c'$ [kPa]}} & {" + BS
  + "textbf{$E_{50}$ [MPa]}} & {" + BS + "textbf{$G_0$ [MPa]}} & {" + BS
  + "textbf{$" + BS + "nu$ [-]}} & {" + BS + "textbf{$Q_{tn}$}} & {" + BS
  + "textbf{n$" + BS + "varphi$}} & {" + BS + "textbf{n$G_0$}} " + BS * 2 + "\n"
  + BS + "midrule\n" + "\n".join(rows) + "\n" + BS + "bottomrule\n"
  + BS + "end{tabular}\n")

lib = pd.read_csv(os.path.join(TAB, "geomodel_facies.csv"))
rows = []
for _, r in lib.iterrows():
    rows.append(
        f"F{int(r.facies)} & {100*r.share:.0f} & {r.Qtn:.0f} & {r.phi:.1f} & "
        f"{r.c:.1f} & {r.E50:.1f} & {r.G0:.0f} & {r.G0_qt:.0f} & {r.nu:.2f} & "
        f"{int(r.n_phi)} & {int(r.n_E50)} " + BS * 2)
w("tab_matlib.tex",
  BS + "begin{tabular}{@{}lrrrrrrrrrr@{}}" + "\n" + BS + "toprule\n"
  + "& {" + BS + "textbf{share [$" + BS + "%$]}} & {" + BS + "textbf{$Q_{tn}$}} & {"
  + BS + "textbf{$" + BS + "varphi'$ [$" + BS + "circ$]}} & {" + BS
  + "textbf{$c'$ [kPa]}} & {" + BS + "textbf{$E_{50}$ [MPa]}} & {" + BS
  + "textbf{$G_0$ [MPa]}} & {" + BS + "textbf{$G_0/q_t$}} & {" + BS
  + "textbf{$" + BS + "nu$}} & {" + BS + "textbf{n$" + BS + "varphi$}} & {" + BS
  + "textbf{n$E_{50}$}} " + BS * 2 + "\n" + BS + "midrule\n" + "\n".join(rows)
  + "\n" + BS + "bottomrule\n" + BS + "end{tabular}\n")
