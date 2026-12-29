"""Material library per mechanical class: the class-based ground model table.

    python analysis/47_material_library.py

One row per mechanical class (F1-F6), every value a median over the tests that
fall in the class, with the count beside it. Replaces the depth-banded five-unit
table as the ground-model product.

Writes analysis/out/tables/material_library.csv and paper/tab_library.tex.
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")
PAPER = os.path.join(ROOT, "paper")

f = pd.read_csv(os.path.join(TAB, "geomodel_facies.csv")).set_index("facies")
# drained E50 at 100 kPa from the CID records (58_e50_drained.py); the AGS values are undrained
e50 = pd.read_csv(os.path.join(TAB, "e50_class.csv")).set_index("facies").reindex(f.index)
f["E50"], f["n_E50"] = e50.E50, e50.n_E50.fillna(0).astype(int)

# unit weight per class from the density tests joined to the class
lab = pd.read_parquet(os.path.join(OUT, "lab_cpt.parquet"))
g = lab.dropna(subset=["rho_b", "facies"]).copy()
g["gamma"] = g.rho_b * 9.81
gam = g.groupby("facies").gamma.agg(["median", "count"])

# secant Poisson ratio at half of the peak deviator stress, same tests and point as E50
nv = e50.dropna(subset=["nu"]).rename(columns={"nu": "median", "n_E50": "count"})[["median", "count"]]


# No permeability test falls in MC1: estimate it from Ic with the 75 paired constant-head
# tests, log10 k = a + b Ic, at the median Ic of the class (extrapolated beyond Ic = 2.61).
mc = pd.read_parquet(os.path.join(OUT, "mech_cpt.parquet"))
mc = mc[(mc.k_oed > 0) & np.isfinite(mc.Ic)].copy()
mc["y"] = np.log10(mc.k_oed)
b, a = np.polyfit(mc.Ic, mc.y, 1)
fc = pd.read_parquet(os.path.join(OUT, "features.parquet"), columns=["Ic", "facies"])
ic = fc[np.isfinite(fc.Ic)].groupby("facies").Ic.median()
parts = {s: d for s, d in mc.groupby("site")}
sites = list(parts)
pred = pd.Series(np.nan, index=mc.index)
for s in sites:                                   # leave one sounding out
    t = mc[mc.site != s]
    pred[mc.site == s] = np.polyval(np.polyfit(t.Ic, t.y, 1), mc.Ic[mc.site == s])
rng = np.random.default_rng(0)
boot = []
for _ in range(1000):
    d = pd.concat([parts[s] for s in rng.choice(sites, len(sites))])
    boot.append(np.polyval(np.polyfit(d.Ic, d.y, 1), ic[1]))
kfit = {"intercept": a, "slope": b, "n": len(mc), "Ic_max": mc.Ic.max(),
        "r2": np.corrcoef(mc.Ic, mc.y)[0, 1] ** 2,
        "r2_loso": 1 - ((mc.y - pred) ** 2).sum() / ((mc.y - mc.y.mean()) ** 2).sum(),
        "rmse_log10_loso": ((mc.y - pred) ** 2).mean() ** 0.5,
        "Ic_MC1": ic[1], "k_MC1": 10 ** (a + b * ic[1]),
        "k_MC1_lo": 10 ** np.percentile(boot, 2.5), "k_MC1_hi": 10 ** np.percentile(boot, 97.5)}
kfit = {q: float(v) for q, v in kfit.items()}
json.dump(kfit, open(os.path.join(TAB, "k_ic_mc1.json"), "w"), indent=2)
print(kfit)


def kfmt(v):
    if not np.isfinite(v):
        return "--"
    e = int(np.floor(np.log10(v)))
    m = v / 10 ** e
    return f"${m:.1f}\\times10^{{{e}}}$"


out = []
for k in range(1, 7):
    r = f.loc[k]
    gm, gn = gam.get("median", pd.Series()).get(k, np.nan), int(gam.get("count", pd.Series()).get(k, 0))
    vm = nv["median"].get(k, np.nan) if k in nv.index else np.nan
    vn = int(nv["count"].get(k, 0)) if k in nv.index else 0
    out.append(dict(facies=k, share=round(100 * r.share, 1),
                    gamma=round(gm, 1), n_gamma=gn,
                    phi=round(r.phi, 1), n_phi=int(r.n_phi),
                    c=round(r.c, 1), n_c=int(r.n_c),
                    E50=(round(r.E50, 1) if np.isfinite(r.E50) else np.nan),
                    n_E50=int(r.n_E50),
                    G0=round(r.G0), n_G0=int(r.n_G0),
                    k=(r.k if r.n_k else 10 ** (a + b * ic[k])), n_k=int(r.n_k),
                    nu=(round(vm, 2) if np.isfinite(vm) else np.nan), n_nu=vn))
m = pd.DataFrame(out)
m.to_csv(os.path.join(TAB, "material_library.csv"), index=False)
print(m.to_string(index=False))


def cell(v, n, fmt="{:.1f}"):
    return "--" if n == 0 or not np.isfinite(v) else fmt.format(v) + f" ({int(n)})"


body = []
for _, r in m.iterrows():
    body.append(" & ".join([
        f"MC{int(r.facies)}",
        f"{r.share:.1f}",
        cell(r.gamma, r.n_gamma),
        cell(r.phi, r.n_phi),
        cell(r.c, r.n_c),
        cell(r.E50, r.n_E50),
        cell(r.G0, r.n_G0, "{:.0f}"),
        kfmt(r.k) + (r"$^{*}$" if r.n_k == 0 else f" ({int(r.n_k)})"),
        cell(r.nu, r.n_nu, "{:.2f}"),
    ]) + r" \\")

header = (r"{\textbf{class}} & {\textbf{share [\%]}} & {\textbf{$\gamma$ [kN/m$^3$]}} & "
          r"{\textbf{$\varphi'$ [°]}} & {\textbf{$c'$ [kPa]}} & {\textbf{$E_{50}^{ref}$ [MPa]}} & "
          r"{\textbf{$G_0$ [MPa]}} & {\textbf{$k$ [m/s]}} & {\textbf{$\nu$}} \\")
tex = ("\\resizebox{\\linewidth}{!}{%\n\\begin{tabular}{@{}lrrrrrrrr@{}}\n\\toprule\n"
       + header + "\n\\midrule\n" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n}\n")
open(os.path.join(PAPER, "tab_library.tex"), "w", encoding="utf-8").write(tex)
print("wrote paper/tab_library.tex")
