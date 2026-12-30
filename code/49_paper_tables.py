"""Write the five paper tables that no pipeline script regenerated (found 2026-12-22).

tab_bench, tab_intervals, tab_facies, tab_graz and tab_fewshot were kept in paper/ by hand,
while 04/07/18/28/31 write their own versions to report/tables/. This script rebuilds them
from analysis/out/ in the layout the manuscript uses, so that a rerun updates them.

    python analysis/49_paper_tables.py
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = os.path.join(ROOT, "analysis", "out", "tables")
PAP = os.path.join(ROOT, "paper")


def rd(x, nd):
    """Round half away from zero (Python's format rounds 2.805 to 2.80 because of binary floats)."""
    q = 10 ** nd
    return np.sign(x) * np.floor(abs(x) * q + 0.5 + 1e-9) / q


def f(x, nd):
    v = rd(x, nd)
    s = f"{abs(v):.{nd}f}"
    return ("$-$" if v < 0 else "") + s


def write(name, body):
    with open(os.path.join(PAP, name), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(body)
    print("wrote", name)


# ----------------------------------------------------------------- tab_bench
# One table for the three targets: fines content, G0 and friction angle, R2 and MAE each.
# R2 of fines and G0 is on the log scale of the fitted target; MAE is back-transformed.
mb = pd.read_csv(os.path.join(TAB, "model_benchmark.csv"))
g0x = pd.read_csv(os.path.join(TAB, "g0_extra_models.csv")).set_index("model")
gnn = pd.read_csv(os.path.join(TAB, "gnn_benchmark.csv")).set_index("model")
idw = json.load(open(os.path.join(TAB, "model_benchmark_idw.json")))
phb = pd.read_csv(os.path.join(TAB, "phi_benchmark.csv"))
phs = json.load(open(os.path.join(TAB, "phi_benchmark_simple.json")))
krg = json.load(open(os.path.join(TAB, "kriging_benchmark.json")))   # 59_kriging_benchmark.py
smp = json.load(open(os.path.join(TAB, "bench_simple.json")))


def mbv(target, name):
    r = mb[mb.model == f"{target}|{name}"].iloc[0]
    return r.r2, r.r2_sd, r.mae_phys


def phv(name):
    r = phb[phb.model == f"phi|{name}"].iloc[0]
    return r.r2, r.r2_sd, r.mae


def rec(dct):
    return dct["r2"], dct["r2_sd"], dct.get("mae_phys", dct.get("mae"))


NONE = None
learners = [
    ("Ridge", "Ridge (linear)"),
    ("Random forest", "Random forest"),
    ("Histogram gradient boosting", "Hist gradient boosting"),
    ("LightGBM", "LightGBM"),
    ("XGBoost", "XGBoost"),
    ("ANN", "ANN (MLP 64-32)"),
]
blocks = [[(lbl, mbv("fines", k), mbv("G0", k), phv(k)) for lbl, k in learners]
          + [("TabPFN", mbv("fines", "TabPFN (foundation model)"),
              (g0x.loc["TabPFN", "r2"], g0x.loc["TabPFN", "r2_sd"], g0x.loc["TabPFN", "mae_phys"]),
              phv("TabPFN (foundation model)"))],
          [("kriging (position only)", rec(krg["fines"]), rec(krg["G0"]), NONE),
           ("boosting + spatial IDW", rec(idw["fines"]), rec(idw["G0"]), NONE),
           ("GCN (graph, $k$=6)",
            (gnn.loc["GCN", "r2"], gnn.loc["GCN", "r2_sd"], gnn.loc["GCN", "mae_phys"]),
            (g0x.loc["GCN", "r2"], g0x.loc["GCN", "r2_sd"], g0x.loc["GCN", "mae_phys"]), NONE),
           ("GAT (graph attention)",
            (gnn.loc["GAT", "r2"], gnn.loc["GAT", "r2_sd"], gnn.loc["GAT", "mae_phys"]),
            (g0x.loc["GAT", "r2"], g0x.loc["GAT", "r2_sd"], g0x.loc["GAT", "mae_phys"]), NONE)],
          [(lbl, rec(smp["fines"][k]), rec(smp["G0"][k]), rec(phs[k])) for lbl, k in (
              ("six mechanical classes as categories", "mechanical classes"),
              ("six $I_c$ zones as categories", "chart zones"),
              ("line on $I_c$", "linear on Ic"),
              ("line on $\\log Q_{tn}$", "linear on log Qtn"))]]

MAE_ND = (1, 0, 2)          # decimals: fines %, G0 MPa, phi degrees
allrows = [r for blk in blocks for r in blk]
best_r2 = [max(r[1 + j][0] for r in allrows if r[1 + j]) for j in range(3)]
best_mae = [min(r[1 + j][2] for r in allrows if r[1 + j]) for j in range(3)]


def num(x, nd):
    s = f(x, nd)
    return s


def cells(v, j):
    if v is None:
        return "-- & --"
    r2, sd, mae = v
    a = f"{num(r2, 3)} $\\pm$ {f(sd, 3)}"
    m = num(mae, MAE_ND[j])
    if f(r2, 3) == f(best_r2[j], 3):
        a = "\\textbf{" + a + "}"
    if f(mae, MAE_ND[j]) == f(best_mae[j], MAE_ND[j]):
        m = "\\textbf{" + m + "}"
    return f"{a} & {m}"


body = ("\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\n"
        " & \\multicolumn{2}{c}{\\textbf{fines content}} & \\multicolumn{2}{c}{\\textbf{$G_0$}}"
        " & \\multicolumn{2}{c}{\\textbf{$\\varphi'$}} \\\\\n"
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-7}\n"
        "\\textbf{model} & {$R^2$} & {MAE [\\%]} & {$R^2$} & {MAE [MPa]} & {$R^2$} & {MAE [$^\\circ$]} \\\\\n")
for blk in blocks:
    body += "\\midrule\n"
    body += "".join(f"{n} & {cells(a, 0)} & {cells(b, 1)} & {cells(c, 2)} \\\\\n" for n, a, b, c in blk)
body += "\\bottomrule\n\\end{tabular}\n"
write("tab_bench.tex", body)

# ------------------------------------------------------------- tab_intervals
pi = pd.read_csv(os.path.join(TAB, "prediction_intervals.csv")).set_index("method")
tp = pd.read_csv(os.path.join(TAB, "tabpfn_intervals.csv")).mean()


def irow(name, cov, w, lo, hi, bold=False):
    c = [f(100 * cov, 0), f(w, 1), f"{f(100 * lo, 0)} / {f(100 * hi, 0)}"]
    if bold:
        return f"\\textbf{{{name}}} & " + " & ".join(f"\\textbf{{{x}}}" for x in c) + " \\\\\n"
    return f"{name} & " + " & ".join(c) + " \\\\\n"


body = ("\\begin{tabular}{@{}lrrr@{}}\n\\toprule\n& {\\textbf{coverage [$\\%$]}} & "
        "{\\textbf{width [pp]}} & {\\textbf{low / high half}} \\\\\n\\midrule\n")
for key, name in (("quantile", "quantile boosting (no calibration)"),
                  ("normal", "normal, calibrated sigma"),
                  ("split_conformal", "split conformal"),
                  ("cqr", "CQR on quantile boosting")):
    r = pi.loc[key]
    body += irow(name, r.coverage, r.width, r.cov_low, r.cov_high)
body += "\\midrule\n" + irow("TabPFN native quantiles", tp.coverage, tp.width_pp, tp.cov_low,
                              tp.cov_high, bold=True)
body += "\\bottomrule\n\\end{tabular}\n"
write("tab_intervals.tex", body)

# ---------------------------------------------------------------- tab_facies
c = pd.read_csv(os.path.join(TAB, "facies_centroids.csv"), index_col=0)
names = ["very soft / loose", "soft", "medium dense", "dense", "very dense", "extremely dense"]
body = ("\\resizebox{\\linewidth}{!}{%\n\\begin{tabular}{@{}clrrrcrrr@{}}\n\\toprule\n"
        "& \\textbf{Label} & {\\textbf{intervals}} & {\\textbf{share [\\%]}} & {\\textbf{$Q_{tn}$}} & "
        "{\\textbf{10--90\\%}} & {\\textbf{$F_r$ [\\%]}} & {\\textbf{$I_c$}} & {\\textbf{$z$ [m]}}  {} \\\\\n"
        "\\midrule\n")
for k, r in c.iterrows():
    body += (f"MC{int(k)} & {names[int(k) - 1]} & {int(r.n)} & {f(100 * r.share, 1)} & {f(r.Qtn, 0)} & "
             f"{f(r.Qtn_min, 0)}--{f(r.Qtn_max, 0)} & {f(r.Fr, 2)} & {f(r.Ic, 2)} & {f(r.z, 0)}\\\\\n")
body += "\\bottomrule\n\\end{tabular}\n}\n"
write("tab_facies.tex", body)

# ------------------------------------------------------------------ tab_graz
comp = json.load(open(os.path.join(TAB, "tugraz_transfer.json")))["composition"]
body = ("\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\n\\textbf{described class} & "
        + " & ".join(f"{{\\textbf{{MC{k}}}}}" for k in range(1, 7)) + " \\\\\n\\midrule\n")
for o in sorted(comp, key=int):
    body += f"OC{o} & " + " & ".join(f(100 * comp[o].get(str(k), 0.0), 0) for k in range(1, 7)) + " \\\\\n"
body += "\\bottomrule\n\\end{tabular}\n"
write("tab_graz.tex", body)

# --------------------------------------------------------------- tab_fewshot
ft = pd.read_csv(os.path.join(TAB, "felic_transfer.csv"), index_col=0)
body = ("\\begin{tabular}{@{}lrr@{}}\n\\toprule\n\\textbf{local soundings added} & {\\textbf{$R^2$}} & "
        "{\\textbf{MAE [$^\\circ$]}} \\\\\n\\midrule\n")
for n in (0, 2, 5, 10, 20):
    r = ft.loc[f"LightGBM + {n} local soundings"]
    body += f"{n} & {f(r.r2, 2).replace('$-$', '-')} & {f(r.mae, 2)} \\\\\n"
body += "\\bottomrule\n\\end{tabular}\n"
write("tab_fewshot.tex", body)
