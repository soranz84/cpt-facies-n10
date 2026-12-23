"""Material library per mechanical class: the class-based ground model table.

    python analysis/47_material_library.py

One row per mechanical class (F1-F6), every value a median over the tests that
fall in the class, with the count beside it. Replaces the depth-banded five-unit
table as the ground-model product.

Writes analysis/out/tables/material_library.csv and paper/tab_library.tex.
"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")
PAPER = os.path.join(ROOT, "paper")

f = pd.read_csv(os.path.join(TAB, "geomodel_facies.csv")).set_index("facies")

# unit weight per class from the density tests joined to the class
lab = pd.read_parquet(os.path.join(OUT, "lab_cpt.parquet"))
g = lab.dropna(subset=["rho_b", "facies"]).copy()
g["gamma"] = g.rho_b * 9.81
gam = g.groupby("facies").gamma.agg(["median", "count"])

# Poisson's ratio per class from the CID records, matched to the class by depth
nu = pd.read_csv(os.path.join(TAB, "nu_cid.csv"), dtype={"site": str})
nu["loca"] = nu.site.map(lambda s: "N10_" + (s.zfill(2) if s.isdigit() else s))
feat = pd.read_parquet(os.path.join(OUT, "features.parquet"))
feat["loca"] = feat.site.str.replace(r"_(CPT|SAM)$", "", regex=True)
rows = []
for loc, d in nu.groupby("loca"):
    c = feat[feat.loca == loc]
    if not len(c):
        continue
    rows.append(pd.merge_asof(d.sort_values("z"), c[["z", "facies"]].sort_values("z"),
                              on="z", tolerance=0.05, direction="nearest"))
nm = pd.concat(rows).dropna(subset=["facies"])
nv = nm.groupby("facies").nu.agg(["median", "count"])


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
                    k=r.k, n_k=int(r.n_k),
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
        "--" if r.n_k == 0 else kfmt(r.k) + f" ({int(r.n_k)})",
        cell(r.nu, r.n_nu, "{:.2f}"),
    ]) + r" \\")

header = (r"{\textbf{class}} & {\textbf{share [\%]}} & {\textbf{$\gamma$ [kN/m$^3$]}} & "
          r"{\textbf{$\varphi'$ [°]}} & {\textbf{$c'$ [kPa]}} & {\textbf{$E_{50}$ [MPa]}} & "
          r"{\textbf{$G_0$ [MPa]}} & {\textbf{$k$ [m/s]}} & {\textbf{$\nu$}} \\")
tex = ("\\resizebox{\\linewidth}{!}{%\n\\begin{tabular}{@{}lrrrrrrrr@{}}\n\\toprule\n"
       + header + "\n\\midrule\n" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n}\n")
open(os.path.join(PAPER, "tab_library.tex"), "w", encoding="utf-8").write(tex)
print("wrote paper/tab_library.tex")
