"""Numbers for the site geology, the log check of the ground units and the comparison with other studies.

    python analysis/61_literature_comparison.py
-> analysis/out/tables/literature_comparison.json

(1) lithology of the borehole logs, over the site and per ground unit, with the unit
boundaries of each sounding (56_ground_units.py) and the fines content per unit;
(2) fines content: Christchurch line of Maurer et al. (2019), FC = 80.645 Ic - 128.5967;
(3) friction angle: phi' = 17.6 + 11.0 log qt1 (Mayne, 2014).
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")
sys.path.insert(0, os.path.join(ROOT, "analysis"))
from ags import read_ags  # noqa: E402

KEYS = ("peat", "till", "boulder", "clay", "silt", "gravel",
        "coarse sand", "medium sand", "fine sand", "sand")


def litho(t):
    head = str(t).lower().split(",")[0]
    return next((k for k in KEYS if k in head), "other")


# layer depths and main soil type of the borehole logs: from the raw archive if present, else the extract
AGS = os.path.join(ROOT, "data", "N-10.1", "gdf", "GeoDin_DB_N10-1_final_rev1_20241030.AGS")
LAYERS = os.path.join(OUT, "geol_layers.csv")
if os.path.exists(AGS):
    g = pd.DataFrame(read_ags(AGS)["GEOL"]["rows"])
    g["top"] = pd.to_numeric(g.GEOL_TOP, errors="coerce")
    g["bot"] = pd.to_numeric(g.GEOL_BASE, errors="coerce")
    g["lith"] = g.GEOL_DESC.map(litho)
    g["loca"] = g.LOCA_ID.str.extract(r"(N10_\d+[a-z]?)")[0]
    g[["LOCA_ID", "loca", "top", "bot", "lith"]].to_csv(LAYERS, index=False)
g = pd.read_csv(LAYERS)
g["t"] = g.bot - g.top
s = g.groupby("lith").t.sum() / g.t.sum()
out = {"logs": {"holes": int(g.LOCA_ID.nunique()), "max_depth": float(g.bot.max()),
                "sand": float(s[[k for k in s.index if "sand" in k]].sum()),
                "clay_silt": float(s[["clay", "silt"]].sum())}}

b = pd.read_csv(os.path.join(TAB, "ground_boundaries.csv"))
lab = pd.read_parquet(os.path.join(OUT, "lab_cpt.parquet"))
lab["loca"] = lab.site.astype(str).str.replace(r"_(CPT|SAM)$", "", regex=True)
logs, fines, seen = [], [], set()
for _, r in b.iterrows():
    k = r.site.replace("_CPT", "").replace("_SAM", "")
    seen.add(k)
    e = [0, r.b1, r.b2, r.b3, r.zmax]
    for u in range(4):
        if not (np.isfinite(e[u]) and np.isfinite(e[u + 1])) or e[u + 1] <= e[u]:
            continue
        for _, x in g[g.loca == k].iterrows():
            o = min(x.bot, e[u + 1]) - max(x.top, e[u])
            if o > 0:
                logs.append((u + 1, x.lith in ("clay", "silt"), o))
        q = lab[(lab.loca == k) & (lab.z >= e[u]) & (lab.z < e[u + 1])]
        fines += [(u + 1, v) for v in q.fines.dropna()]
L = pd.DataFrame(logs, columns=["u", "fine", "o"])
F = pd.DataFrame(fines, columns=["u", "f"])
out["units"] = {int(u): {"logged_m": float(d.o.sum()), "clay_silt": float(d.o[d.fine].sum() / d.o.sum()),
                         "fines_median": float(F.f[F.u == u].median()), "n_fines": int((F.u == u).sum())}
                for u, d in L.groupby("u")}

q = lab[lab.fines.notna() & lab.Ic.notna()]
e = (80.645 * q.Ic - 128.5967).clip(0, 100) - q.fines
fit = np.polyfit(q.Ic, q.fines, 1)
res = q.fines - np.polyval(fit, q.Ic)
sst = ((q.fines - q.fines.mean()) ** 2).sum()
out["fines"] = {"n": len(q), "R2_Maurer": 1 - (e ** 2).sum() / sst, "R2_own_line": 1 - (res ** 2).sum() / sst,
                "SE_own_line": res.std(ddof=2)}

m = pd.read_parquet(os.path.join(OUT, "mech_cpt.parquet"))
m = m[m.phi_all.notna() & m.Qtn.notna()].copy()
f = pd.read_parquet(os.path.join(OUT, "features.parquet"), columns=["loca", "z", "qt_used"])
f = f.rename(columns={"qt_used": "qt"})
f["k"] = f.loca.astype(str).str.replace(r"_(CPT|SAM)$", "", regex=True)
qt = []
for _, r in m.iterrows():   # qt [kPa] nearest to the test, at most 1 m away
    h = f[f.k == str(r.site).replace("_CPT", "").replace("_SAM", "")]
    d = (h.z - r.z).abs()
    qt.append(h.qt.loc[d[d <= d.min() + 0.1].index].median() if len(h) and d.min() <= 1.0 else np.nan)
m["qt"] = qt
sv = 8.75 * m.z.clip(lower=0.1)
m["qt1"] = (m.qt / 100) / np.sqrt(sv / 100)
m["c"] = np.where(m.phi_tx.notna(), m.c_tx, m.c_sb)
for name in ("qt1", "Qtn"):
    e = 17.6 + 11 * np.log10(m[name]) - m.phi_all
    out["phi_" + name] = {"n": int(e.notna().sum()), "bias": e.mean(), "bias_c0": e[m.c < 0.5].mean(),
                          "bias_triaxial": e[m.phi_tx.notna()].mean(), "median": float(m[name].median())}
out = json.loads(json.dumps(out, default=float), parse_float=lambda v: round(float(v), 4))
print(json.dumps(out, indent=1), sorted(set(g.loca.dropna()) - seen))
json.dump(out, open(os.path.join(TAB, "literature_comparison.json"), "w"), indent=2)
