"""LaTeX table fragments for the CPT <-> laboratory section."""
import io
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")
DST = os.path.join(ROOT, "report", "tables")

FIT = json.load(open(os.path.join(OUT, "lab_fit.json")))


def w(name, text):
    with io.open(os.path.join(DST, name), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print("wrote", name)


def f2(v):
    return f"{v:.2f}".replace("-", "$-$")


BS = "\\"

rows = [
    ("Fines content", "$I_c$", "$" + BS + "log_{10}(" + BS + "mathrm{FC}+0.5)$",
     "$" + BS + "log_{10}(" + BS + "mathrm{FC}+0.5) = "
     + f2(FIT["fines_vs_Ic"]["intercept"]) + " + "
     + f2(FIT["fines_vs_Ic"]["slope"]) + BS + ",I_c$",
     FIT["fines_vs_Ic"], "18.3 pp"),
    ("Fines content", "$" + BS + "log_{10}F_r$",
     "$" + BS + "log_{10}(" + BS + "mathrm{FC}+0.5)$",
     "$= " + f2(FIT["fines_vs_Fr"]["intercept"]) + " + "
     + f2(FIT["fines_vs_Fr"]["slope"]) + BS + "," + BS + "log_{10}F_r$",
     FIT["fines_vs_Fr"], "23.8 pp"),
    ("Clay content", "$I_c$", "$" + BS + "log_{10}(" + BS + "mathrm{CC}+0.5)$",
     "$" + BS + "log_{10}(" + BS + "mathrm{CC}+0.5) = "
     + f2(FIT["clay_vs_Ic"]["intercept"]) + " + "
     + f2(FIT["clay_vs_Ic"]["slope"]) + BS + ",I_c$", FIT["clay_vs_Ic"], "10.0 pp"),
    ("$D_{60}$", "$" + BS + "log_{10}Q_{tn}$", "$" + BS + "log_{10}D_{60}$",
     "$" + BS + "log_{10}D_{60} = " + f2(FIT["D60_vs_Qtn"]["intercept"]) + " + "
     + f2(FIT["D60_vs_Qtn"]["slope"]) + BS + "," + BS + "log_{10}Q_{tn}$",
     FIT["D60_vs_Qtn"], "0.22 mm"),
    ("Water content", "$I_c$", "$w$ [$" + BS + "%$]",
     "$w = " + f2(FIT["w_vs_Ic"]["intercept"]) + " + "
     + f2(FIT["w_vs_Ic"]["slope"]) + BS + ",I_c$", FIT["w_vs_Ic"], "3.6 pp"),
]
lines = [f"{a} & {b} & {c} & {d} & {e['n']} & {e['r2']:.2f} & {rm} " + BS * 2
         for a, b, c, d, e, rm in rows]
w("tab_labfit.tex",
  BS + "begin{tabular}{@{}lll>{" + BS + "raggedright" + BS + "arraybackslash}p{5.1cm}rrr@{}}" + "\n" + BS + "toprule\n"
  + BS + "textbf{Target} & " + BS + "textbf{Predictor} & " + BS + "textbf{Fit} & "
  + BS + "textbf{Equation} & {" + BS + "textbf{n}} & {" + BS + "textbf{$R^2$}} & {"
  + BS + "textbf{RMSE}} " + BS * 2 + "\n" + BS + "midrule\n"
  + "\n".join(lines) + "\n" + BS + "bottomrule\n" + BS + "end{tabular}\n")

byf = pd.read_csv(os.path.join(TAB, "lab_by_facies.csv"), index_col=0)
rows = [f"F{int(f)} & {int(r.n)} & {r.fines:.1f} & {r.D60:.2f} & "
        f"{r.w:.1f} & {r.Qtn:.0f} & {r.Fr:.2f} " + BS * 2
        for f, r in byf.iterrows()]
w("tab_facieslab.tex",
  BS + "begin{tabular}{@{}lrrrrrr@{}}" + "\n" + BS + "toprule\n"
  + "& {" + BS + "textbf{samples}} & {" + BS + "textbf{fines [$" + BS + "%$]}} & {"
  + BS + "textbf{$D_{60}$ [mm]}} & {"
  + BS + "textbf{$w$ [$" + BS + "%$]}} & {" + BS + "textbf{$Q_{tn}$}} & {"
  + BS + "textbf{$F_r$ [$" + BS + "%$]}} " + BS * 2 + "\n" + BS + "midrule\n"
  + "\n".join(rows) + "\n" + BS + "bottomrule\n" + BS + "end{tabular}\n")
