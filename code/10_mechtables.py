"""LaTeX table fragments for the soil-mechanics section."""
import io
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")
DST = os.path.join(ROOT, "report", "tables")

FIT = json.load(open(os.path.join(TAB, "mech_fits.json")))
BS = "\\"


def w(name, text):
    with io.open(os.path.join(DST, name), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print("wrote", name)


def f2(v):
    return f"{v:.2f}".replace("-", "$-$")


rows = [
    ("Friction angle", "$\\log_{10}Q_{tn}$",
     "$\\varphi' = %.1f %+.1f\\log_{10}Q_{tn}$" % (FIT["phi_vs_logQtn"]["intercept"],
                                                  FIT["phi_vs_logQtn"]["slope"]),
     FIT["phi_vs_logQtn"], "3.7°"),
    ("Friction angle", "$I_c$",
     "$\\varphi' = %.1f %+.1f\\,I_c$" % (FIT["phi_vs_Ic"]["intercept"],
                                        FIT["phi_vs_Ic"]["slope"]),
     FIT["phi_vs_Ic"], "3.7°"),
    ("Stiffness $E_{50}$", "$\\log_{10}Q_{tn}$",
     "$\\log_{10}E_{50} = %.2f %+.2f\\log_{10}Q_{tn}$"
     % (FIT["E50_vs_Qtn"]["intercept"], FIT["E50_vs_Qtn"]["slope"]),
     FIT["E50_vs_Qtn"], "0.28 dex"),
    ("Permeability", "$I_c$",
     "$\\log_{10}k = %.2f %+.2f\\,I_c$" % (FIT["k_vs_Ic"]["intercept"],
                                         FIT["k_vs_Ic"]["slope"]),
     FIT["k_vs_Ic"], "0.70 dex"),
    ("Compression index", "fines", "$C_c = %.2f %+.3f\\,\\mathrm{FC}$"
     % (FIT["Cc_vs_fines"]["intercept"], FIT["Cc_vs_fines"]["slope"]),
     FIT["Cc_vs_fines"], "0.13"),
    ("Preconsolidation", "$\\log_{10}Q_{tn}$",
     "$\\log_{10}\\sigma'_p = %.2f %+.2f\\log_{10}Q_{tn}$"
     % (FIT["sigp_vs_logQtn"]["intercept"], FIT["sigp_vs_logQtn"]["slope"]),
     FIT["sigp_vs_logQtn"], "0.66 dex"),
]
lines = [f"{a} & {b} & {c} & {d['n']} & {d['r2']:.2f} & {rm} " + BS * 2
         for a, b, c, d, rm in rows]
w("tab_mechfit.tex",
  BS + "begin{tabular}{@{}ll>{" + BS + "raggedright" + BS
  + "arraybackslash}p{5.0cm}rrr@{}}" + "\n" + BS + "toprule\n"
  + BS + "textbf{Target} & " + BS + "textbf{Predictor} & " + BS + "textbf{Equation} & {"
  + BS + "textbf{n}} & {" + BS + "textbf{$R^2$}} & {" + BS + "textbf{RMSE}} "
  + BS * 2 + "\n" + BS + "midrule\n" + "\n".join(lines) + "\n" + BS
  + "bottomrule\n" + BS + "end{tabular}\n")

byf = pd.read_csv(os.path.join(TAB, "mech_by_facies.csv"), index_col=0)
mc = pd.read_parquet(os.path.join(OUT, "mech_cpt.parquet"))
cnt = mc.groupby("facies").agg(nphi=("phi_all", "count"), nE=("E50_over_qt", "count"),
                               nk=("k_oed", "count"), nsp=("OCR", "count"),
                               nsb=("phi_sb", "count"), ntx=("phi_tx", "count"),
                               nsu=("su_tx", "count"))


def fmtk(v):
    if pd.isna(v) or v <= 0:
        return "--"
    return f"{v:.1e}".replace("e-0", "e-")


def fmt(v, d=1):
    return "--" if pd.isna(v) else f"{v:.{d}f}"


rows = []
for f, r in byf.iterrows():
    i = int(f)
    rows.append(
        f"F{i} & {int(r.n)} & {fmt(r.phi_sb)} ({int(cnt.nsb[i])}) & "
        f"{fmt(r.phi_tx)} ({int(cnt.ntx[i])}) & {fmt(r['su'], 0)} ({int(cnt.nsu[i])}) & "
        f"{fmt(r.E50_qt, 2)} ({int(cnt.nE[i])}) & "
        f"{fmtk(r.k)} ({int(cnt.nk[i])}) & {fmt(r.OCR, 1)} ({int(cnt.nsp[i])}) "
        + BS * 2)
w("tab_mechfacies.tex",
  BS + "begin{tabular}{@{}lrrrrrrr@{}}" + "\n" + BS + "toprule\n"
  + "& {" + BS + "textbf{samples}} & {" + BS + "textbf{$" + BS + "varphi'_{SB}$ [$"
  + BS + "circ$]}} & {" + BS + "textbf{$" + BS + "varphi'_{CID}$ [$" + BS
  + "circ$]}} & {" + BS + "textbf{$s_u$ [kPa]}} & {" + BS
  + "textbf{$E_{50}/q_t$}} & {" + BS + "textbf{$k$ [m/s]}} & {" + BS
  + "textbf{OCR}} " + BS * 2 + "\n"
  + BS + "midrule\n" + "\n".join(rows) + "\n"
  + BS + "bottomrule\n"
  + BS + "end{tabular}\n")
