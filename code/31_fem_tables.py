"""Tables for (a) the completed FEM parameter set and (b) the TU Graz transfer."""
import io
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = os.path.join(ROOT, "analysis", "out", "tables")
DST = os.path.join(ROOT, "report", "tables")
BS = "\\"

fem = json.load(open(os.path.join(TAB, "fem_parameters.json")))
gz = json.load(open(os.path.join(TAB, "tugraz_transfer.json")))
units = pd.read_csv(os.path.join(TAB, "geomodel_units.csv"))

# ---- (a) FEM table with the measured nu
rows = []
for _, r in units.iterrows():
    nu = fem["nu"]["by_unit"].get(r.unit, {}).get("median", r.nu)
    n = fem["nu"]["by_unit"].get(r.unit, {}).get("n", 0)
    rows.append(f"{r.unit} & {r.top:.0f}--{r.bottom:.0f} & {r.gamma:.1f} & "
                f"{r.phi:.1f} & {r.c:.1f} & {r.E50:.1f} & {r.G0:.0f} & "
                f"{nu:.2f} ({int(n)}) " + BS * 2)
body = "\n".join(rows)
with io.open(os.path.join(DST, "tab_geomodel.tex"), "w", encoding="utf-8",
             newline="\n") as fh:
    fh.write(BS + "begin{tabular}{@{}lrrrrrrr@{}}" + "\n" + BS + "toprule\n"
             + BS + "textbf{unit} & {" + BS + "textbf{depth [m]}} & {" + BS
             + "textbf{$" + BS + "gamma$ [kN/m³]}} & {" + BS + "textbf{$" + BS
             + "varphi'$ [$" + BS + "circ$]}} & {" + BS + "textbf{$c'$ [kPa]}} & {"
             + BS + "textbf{$E_{50}$ [MPa]}} & {" + BS + "textbf{$G_0$ [MPa]}} & {"
             + BS + "textbf{$" + BS + "nu$}} " + BS * 2 + "\n" + BS + "midrule\n"
             + body + "\n" + BS + "bottomrule\n" + BS + "end{tabular}\n")
print("wrote tab_geomodel.tex")

# ---- (b) TU Graz composition table
comp = gz["composition"]
rows = []
for oc in sorted(comp, key=lambda k: int(k)):
    row = comp[oc]
    vals = [100 * row.get(str(f), row.get(f, 0.0)) for f in range(1, 7)]
    rows.append(f"OC{int(oc)} & " + " & ".join(f"{v:.0f}" for v in vals) + " " + BS * 2)
body = "\n".join(rows)
with io.open(os.path.join(DST, "tab_graz.tex"), "w", encoding="utf-8",
             newline="\n") as fh:
    fh.write(BS + "begin{tabular}{@{}lrrrrrr@{}}" + "\n" + BS + "toprule\n"
             + BS + "textbf{described class} & " +
             " & ".join("{" + BS + "textbf{F%d}}" % f for f in range(1, 7)) + " "
             + BS * 2 + "\n" + BS + "midrule\n" + body + "\n" + BS + "bottomrule\n"
             + BS + "end{tabular}\n")
print("wrote tab_graz.tex")
print("nu by unit:", {k: round(v["median"], 3) for k, v in fem["nu"]["by_unit"].items()})
print("degradation:", {k: (round(v, 3) if isinstance(v, float) else v)
                       for k, v in fem["G"]["fit"].items()})
