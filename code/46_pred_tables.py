"""Tables for the predictor tests and for the friction-angle benchmark.

    python analysis/46_pred_tables.py

writes paper/tab_predictors.tex  (three targets x five predictors, R2 and MAE, leave-one-location-out)
and    paper/tab_phi.tex         (model benchmark for the friction angle, from 44_phi_benchmark)
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")
PAPER = os.path.join(ROOT, "paper")


def loo(df, y, inv=lambda v: v):
    """Leave-one-location-out R2 (on the modelled scale) for categorical and linear
    predictors; "mae" holds the mean absolute error back-transformed with inv to the
    unit of the target (fines %, degrees, MPa)."""
    loc = df["loca"].values

    def cat(labels):
        p = np.empty(len(y))
        for L in np.unique(loc):
            te = loc == L
            mu = pd.Series(y[~te]).groupby(pd.Series(labels[~te])).mean()
            p[te] = pd.Series(labels[te]).map(mu).fillna(y[~te].mean()).values
        return p

    def lin(x):
        p = np.empty(len(y))
        for L in np.unique(loc):
            te = loc == L
            b = np.polyfit(x[~te], y[~te], 1)
            p[te] = np.polyval(b, x[te])
        return p

    z = np.asarray(pd.cut(df.Ic.values, [0, 1.31, 2.05, 2.60, 2.95, 3.60, 9], labels=False), float)
    preds = dict(classes=cat(np.asarray(df.facies, float)), zones=cat(z),
                 zones1990=cat(zone1990(df)),
                 Ic=lin(df.Ic.values), logQtn=lin(np.log10(df.Qtn.values)))
    out = dict(n=len(df))
    for k, p in preds.items():
        out[k] = float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))
    out["mae"] = {k: float(np.mean(np.abs(inv(y) - inv(p)))) for k, p in preds.items()}
    return out


# zones 1-9 of the full Robertson (1990) chart, digitised (data/digitised/README.md)
Z90 = np.load(os.path.join(ROOT, "data", "digitised", "robertson1990_zones.npz"))["zone"]


def zone1990(df):
    lf = np.clip(np.log10(df.Fr.values), -1, 1)
    lq = np.clip(np.log10(df.Qtn.values), 0, 3)
    iy = np.rint((3 - lq) / 3 * (Z90.shape[0] - 1)).astype(int)
    ix = np.rint((lf + 1) / 2 * (Z90.shape[1] - 1)).astype(int)
    return Z90[iy, ix].astype(float)


rows = {}
lab = pd.read_parquet(os.path.join(OUT, "lab_cpt.parquet"))
lab["loca"] = lab["site"].astype(str)
d = lab[lab.fines.notna() & lab.Ic.notna() & lab.Qtn.notna()].copy()
rows["fines"] = loo(d, np.log10(d.fines.values + 0.5), inv=lambda v: 10 ** v - 0.5)

mech = pd.read_parquet(os.path.join(OUT, "mech_cpt.parquet"))
mech["loca"] = mech["site"].astype(str)
d = mech[mech.phi_all.notna() & mech.Ic.notna() & mech.Qtn.notna()].copy()
rows["phi"] = loo(d, d.phi_all.values)

ps = pd.read_parquet(os.path.join(OUT, "ps_cpt.parquet")).copy()
ps["loca"] = ps["loca"].astype(str)
d = ps[ps.G0.notna() & ps.Ic.notna() & ps.Qtn.notna() & ps.facies.notna()].copy()
rows["G0"] = loo(d, np.log10(d.G0.values), inv=lambda v: 10 ** v)

json.dump(rows, open(os.path.join(TAB, "class_predictors.json"), "w"), indent=2)
print(rows)

# ---- single-column table: R2 and MAE of five predictors, grouped by target (2026-12-23)
blocks = [("fines", "fines content", r"\%", 1), ("phi", "friction angle", r"$^\circ$", 2),
          ("G0", "small-strain modulus", "MPa", 1)]
preds = [("classes", r"mechanical classes"),
         ("zones", r"six $I_c$ zones"), ("zones1990", r"nine zones, full chart"),
         ("Ic", r"line on $I_c$"), ("logQtn", r"line on $\log Q_{tn}$")]
lines = []
for k, title, unit, dec in blocks:
    r = rows[k]
    r2 = {p: r[p] for p, _ in preds}
    mae = {p: r["mae"][p] for p, _ in preds}
    b2, bm = max(r2, key=r2.get), min(mae, key=mae.get)
    lines.append(r"\midrule" if lines else "")
    lines.append(r"\multicolumn{3}{@{}l}{\textit{" + title + "}, $n=" +
                 f"{r['n']:,}".replace(",", r"\,") + "$, MAE in " + unit + r"} \\")
    for p, lbl in preds:
        v2 = f"{r2[p]:.3f}"; vm = f"{mae[p]:.{dec}f}"
        if p == b2: v2 = r"\textbf{" + v2 + "}"
        if p == bm: vm = r"\textbf{" + vm + "}"
        lines.append(rf"\quad {lbl} & {v2} & {vm} \\")
open(os.path.join(PAPER, "tab_predictors.tex"), "w", encoding="utf-8").write(
    "\\begin{tabular}{@{}lrr@{}}\n\\toprule\n"
    "\\textbf{predictor} & {\\textbf{$R^2$}} & {\\textbf{MAE}} \\\\\n\\midrule\n"
    + "\n".join(l for l in lines if l) + "\n\\bottomrule\n\\end{tabular}\n")

# ---- friction-angle benchmark table
b = pd.read_csv(os.path.join(TAB, "phi_benchmark.csv"))
b["m"] = b.model.str.split("|").str[-1]
b = b.set_index("m")
order = ["Random forest", "TabPFN (foundation model)", "LightGBM",
         "Hist gradient boosting", "XGBoost", "Ridge (linear)", "ANN (MLP 64-32)"]
disp = {"Random forest": "Random forest (400 trees)",
        "TabPFN (foundation model)": "TabPFN (pre-trained transformer)",
        "Hist gradient boosting": "Histogram gradient boosting",
        "Ridge (linear)": "Ridge (linear)", "ANN (MLP 64-32)": "ANN (MLP 64--32)"}


def fmt(v, sd):
    s = f"{v:.3f} $\\pm$ {sd:.3f}" if sd >= 0.001 else f"{v:.3f}"
    return s.replace("-", "$-$")


lines = []
for m in order:
    r = b.loc[m]
    lines.append(f"{disp.get(m, m)} & {fmt(r.r2, r.r2_sd)} & {r.mae:.2f} \\\\")
simple = json.load(open(os.path.join(TAB, "phi_benchmark_simple.json")))
sname = {"mechanical classes": "six mechanical classes as categories",
         "chart zones": "six $I_c$ zones as categories",
         "linear on Ic": "linear fit on $I_c$",
         "linear on log Qtn": "linear fit on $\\log Q_{tn}$"}
lines += ["\\midrule"]
for k in ("mechanical classes", "chart zones", "linear on Ic", "linear on log Qtn"):
    v = simple[k]
    lines.append(f"{sname[k]} & {fmt(v['r2'], v['r2_sd'])} & {v['mae']:.2f} \\\\")
open(os.path.join(PAPER, "tab_phi.tex"), "w", encoding="utf-8").write(
    "\\begin{tabular}{@{}lrr@{}}\n\\toprule\n"
    "{\\textbf{model}} & {\\textbf{$\\varphi'$ $R^2$}} & {\\textbf{MAE [$^\\circ$]}} \\\\\n"
    "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
print("wrote paper/tab_predictors.tex and paper/tab_phi.tex")
