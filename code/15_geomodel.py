"""Stage G: layered geotechnical model (FEM material parameters).

Builds
  * five depth units from the facies breakpoints of the CPT analysis,
  * a six-entry material library keyed to the CPT facies,
and fills them with measured gamma, phi', c', E50, G0, permeability.
Poisson's ratio is assigned from literature (flagged), because the measured
Vp/Vs reflects the saturated/undrained response and cannot give a drained nu.
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")

lab = pd.read_parquet(os.path.join(OUT, "lab.parquet"))
mech = pd.read_parquet(os.path.join(OUT, "mech.parquet"))
ps = pd.read_parquet(os.path.join(OUT, "ps_logs.parquet"))
feat = pd.read_parquet(os.path.join(OUT, "features.parquet"))

G = 9.81
UNITS = [(0, 15, "U1", "marine cover, extremely dense sand"),
         (15, 35, "U2", "upper Pleistocene sands"),
         (35, 55, "U3", "glaciofluvial sands, very dense"),
         (55, 70, "U4", "sands with stiff interbeds"),
         (70, 85, "U5", "basal coarse sand / gravelly sand")]

# drained Poisson's ratio assumed per facies (literature values, see report)
NU = {1: 0.42, 2: 0.38, 3: 0.33, 4: 0.30, 5: 0.28, 6: 0.27}


def band(df, a, b, zcol="z"):
    return df[(df[zcol] >= a) & (df[zcol] < b)]


rows = []
for a, b, code, name in UNITS:
    d_lab = band(lab, a, b)
    d_mech = band(mech, a, b)
    d_ps = band(ps, a, b)
    d_cpt = band(feat, a, b)
    gamma = (d_lab.rho_b.dropna() * G)
    nphi = int(d_mech.phi_all.notna().sum()) if "phi_all" in d_mech else 0
    rows.append({
        "unit": code, "top": a, "bottom": b, "name": name,
        "facies_mix": {int(k): round(v, 3) for k, v in
                       d_cpt.facies.value_counts(normalize=True).items()},
        "Qtn": d_cpt.Qtn.median(), "Fr": d_cpt.Fr.median(), "Ic": d_cpt.Ic.median(),
        "gamma": gamma.median(), "gamma_p10": gamma.quantile(0.10),
        "gamma_p90": gamma.quantile(0.90), "n_gamma": int(gamma.notna().sum()),
        "phi": d_mech.phi_all.median() if nphi else np.nan,
        "phi_p10": d_mech.phi_all.quantile(0.10) if nphi else np.nan,
        "n_phi": nphi,
        "c": d_mech.c_sb.median(), "n_c": int(d_mech.c_sb.notna().sum()),
        "E50": d_mech.E50_tx.median(), "n_E50": int(d_mech.E50_tx.notna().sum()),
        "G0": d_ps.G0.median(), "G0_p10": d_ps.G0.quantile(0.10),
        "G0_p90": d_ps.G0.quantile(0.90), "n_G0": int(d_ps.G0.notna().sum()),
        "k": d_mech.k_oed.median(), "n_k": int(d_mech.k_oed.notna().sum()),
        "rho_log": d_ps.rho.median(),
        "nu": float(np.average(d_cpt.facies.map(NU).values,
                               weights=np.ones(len(d_cpt)))),
    })

units = pd.DataFrame(rows)
units.to_csv(os.path.join(TAB, "geomodel_units.csv"), index=False)
print(units[["unit", "top", "bottom", "Qtn", "gamma", "phi", "c", "E50", "G0", "nu"]]
      .round(2).to_string(index=False))

# ------------------------------------------------------------ material library
lib = []
mechc = pd.read_parquet(os.path.join(OUT, "mech_cpt.parquet"))
for f, g in feat.groupby("facies"):
    m = mechc[mechc.facies == f]
    p = pd.read_parquet(os.path.join(OUT, "ps_cpt.parquet"))
    p = p[p.facies == f]
    lab_f = lab  # classification is sample based; use the facies table of section 6
    lib.append({
        "facies": int(f),
        "share": len(g) / len(feat),
        "z_med": g.z.median(),
        "Qtn": g.Qtn.median(), "Fr": g.Fr.median(), "Ic": g.Ic.median(),
        "phi": m.phi_all.median(), "n_phi": int(m.phi_all.notna().sum()),
        "c": m.c_sb.median(), "n_c": int(m.c_sb.notna().sum()),
        "E50": m.E50_tx.median(), "n_E50": int(m.E50_tx.notna().sum()),
        "G0": p.G0.median(), "n_G0": int(p.G0.notna().sum()),
        "G0_qt": p.G0_over_qt.median(),
        "k": m.k_oed.median(), "n_k": int(m.k_oed.notna().sum()),
        "nu": NU[int(f)],
    })
lib = pd.DataFrame(lib)
lib.to_csv(os.path.join(TAB, "geomodel_facies.csv"), index=False)
print("\n", lib.round(2).to_string(index=False))

with open(os.path.join(TAB, "geomodel_summary.json"), "w") as fh:
    json.dump({"units": len(UNITS), "gamma_median": float(units.gamma.median()),
               "phi_range": [float(units.phi.min()), float(units.phi.max())],
               "G0_range": [float(units.G0.min()), float(units.G0.max())]}, fh, indent=2)
print("\nwrote geomodel tables")
