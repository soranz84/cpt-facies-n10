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
mb = pd.read_csv(os.path.join(TAB, "model_benchmark.csv"))
g0x = pd.read_csv(os.path.join(TAB, "g0_extra_models.csv")).set_index("model")
gnn = pd.read_csv(os.path.join(TAB, "gnn_benchmark.csv")).set_index("model")
idw = json.load(open(os.path.join(TAB, "model_benchmark_idw.json")))


def mbv(target, name):
    r = mb[mb.model == f"{target}|{name}"].iloc[0]
    return r.r2, r.r2_sd


def cell(v):
    r2, sd = v
    s = f(r2, 3)
    s = f"${s.replace('$-$', '-')}$" if r2 < 0 else s
    return f"{s} $\\pm$ {f(sd, 3)}"


rows = [
    ("Ridge (linear)", mbv("fines", "Ridge (linear)"), mbv("G0", "Ridge (linear)")),
    ("Random forest (400 trees)", mbv("fines", "Random forest"), mbv("G0", "Random forest")),
    ("Histogram gradient boosting", mbv("fines", "Hist gradient boosting"), mbv("G0", "Hist gradient boosting")),
    ("LightGBM", mbv("fines", "LightGBM"), mbv("G0", "LightGBM")),
    ("XGBoost", mbv("fines", "XGBoost"), mbv("G0", "XGBoost")),
    ("ANN (MLP 64--32)", mbv("fines", "ANN (MLP 64-32)"), mbv("G0", "ANN (MLP 64-32)")),
    ("TabPFN (pre-trained transformer)", mbv("fines", "TabPFN (foundation model)"),
     (g0x.loc["TabPFN", "r2"], g0x.loc["TabPFN", "r2_sd"])),
    ("boosting + spatial IDW", (idw["fines"]["r2"], idw["fines"]["r2_sd"]),
     (idw["G0"]["r2"], idw["G0"]["r2_sd"])),
    ("GCN (graph, $k$=6)", (gnn.loc["GCN", "r2"], gnn.loc["GCN", "r2_sd"]),
     (g0x.loc["GCN", "r2"], g0x.loc["GCN", "r2_sd"])),
    ("GAT (graph attention)", (gnn.loc["GAT", "r2"], gnn.loc["GAT", "r2_sd"]),
     (g0x.loc["GAT", "r2"], g0x.loc["GAT", "r2_sd"])),
]
body = ("\\begin{tabular}{@{}lrr@{}}\n\\toprule\n\\textbf{model} & {\\textbf{fines $R^2$}} & "
        "{\\textbf{$G_0$ $R^2$}} \\\\\n\\midrule\n")
body += "".join(f"{n} & {cell(a)} & {cell(b)} \\\\\n" for n, a, b in rows)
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
