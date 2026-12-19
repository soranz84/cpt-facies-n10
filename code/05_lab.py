"""Stage C: join the laboratory classification tests to the collocated CPT intervals.

Inputs : data/N-10.1/gdf/*.AGS, analysis/out/features.parquet
Outputs: analysis/out/lab.parquet, lab_cpt.parquet, tables/lab_*.csv, lab_fit.json
"""
import json
import os
import re

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from scipy import stats

from ags import read_ags

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB = os.path.join(ROOT, "data", "N-10.1", "gdf",
                  "GeoDin_DB_N10-1_final_rev1_20241030.AGS")
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")
os.makedirs(TAB, exist_ok=True)

g = read_ags(DB)


def frame(group, cols=None):
    d = pd.DataFrame(g[group]["rows"])
    if cols:
        d = d[[c for c in cols if c in d.columns]]
    return d


def nn(s):
    return pd.to_numeric(s.replace("", np.nan), errors="coerce")


# ------------------------------------------------------------------ samples
samp = frame("SAMP")[["LOCA_ID", "SAMP_TOP", "SAMP_REF", "SAMP_TYPE", "SAMP_ID"]]
samp["z"] = nn(samp.SAMP_TOP)
base = samp.drop_duplicates(["LOCA_ID", "SAMP_REF"]).copy()

# ------------------------------------------------------------------ grading
gr = frame("GRAG")
gr = gr.drop_duplicates(["LOCA_ID", "SAMP_REF"])
for c in ["GRAG_GRAV", "GRAG_SAND", "GRAG_SILT", "GRAG_CLAY", "GRAG_FINE",
          "GRAG_UC", "GRAG_CC", "GRAG_D10", "GRAG_D60"]:
    gr[c] = nn(gr[c])
gr["z"] = nn(gr.SPEC_DPTH)
grading = gr[["LOCA_ID", "SAMP_REF", "z", "GRAG_GRAV", "GRAG_SAND", "GRAG_SILT",
              "GRAG_CLAY", "GRAG_FINE", "GRAG_UC", "GRAG_CC", "GRAG_D10",
              "GRAG_D60"]].rename(columns={
                  "GRAG_GRAV": "gravel", "GRAG_SAND": "sand", "GRAG_SILT": "silt",
                  "GRAG_CLAY": "clay", "GRAG_FINE": "fines", "GRAG_UC": "Cu",
                  "GRAG_CC": "Cc", "GRAG_D10": "D10", "GRAG_D60": "D60"})

# ------------------------------------------------------------- other tests
lden = frame("LDEN").drop_duplicates(["LOCA_ID", "SAMP_REF"])
lden = pd.DataFrame({"LOCA_ID": lden.LOCA_ID, "SAMP_REF": lden.SAMP_REF,
                     "w_lden": nn(lden.LDEN_MC), "rho_b": nn(lden.LDEN_BDEN),
                     "rho_d": nn(lden.LDEN_DDEN)})

lnmc = frame("LNMC").drop_duplicates(["LOCA_ID", "SAMP_REF"])
lnmc = pd.DataFrame({"LOCA_ID": lnmc.LOCA_ID, "SAMP_REF": lnmc.SAMP_REF,
                     "w_lnmc": nn(lnmc.LNMC_MC)})

lpdn = frame("LPDN").drop_duplicates(["LOCA_ID", "SAMP_REF"])
lpdn = pd.DataFrame({"LOCA_ID": lpdn.LOCA_ID, "SAMP_REF": lpdn.SAMP_REF,
                     "rho_s": nn(lpdn.LPDN_PDEN)})

lpen = frame("LPEN").drop_duplicates(["LOCA_ID", "SAMP_REF"])
lpen = pd.DataFrame({"LOCA_ID": lpen.LOCA_ID, "SAMP_REF": lpen.SAMP_REF,
                     "k_m_s": nn(lpen.LPEN_PPEN)})

llpl = frame("LLPL").drop_duplicates(["LOCA_ID", "SAMP_REF"])
llpl = pd.DataFrame({"LOCA_ID": llpl.LOCA_ID, "SAMP_REF": llpl.SAMP_REF,
                     "LL": nn(llpl.LLPL_LL), "PL": nn(llpl.LLPL_PL),
                     "PI": nn(llpl.LLPL_PI)})

reld = frame("RELD").drop_duplicates(["LOCA_ID", "SAMP_REF"])
reld = pd.DataFrame({"LOCA_ID": reld.LOCA_ID, "SAMP_REF": reld.SAMP_REF,
                     "rho_dmax": nn(reld.RELD_DMAX), "rho_dmin": nn(reld.RELD_DMIN)})

ltch = frame("LTCH").drop_duplicates(["LOCA_ID", "SAMP_REF"])
ltch = pd.DataFrame({"LOCA_ID": ltch.LOCA_ID, "SAMP_REF": ltch.SAMP_REF,
                     "lambda_W_mK": nn(ltch.LTCH_TCON)})

gchm = frame("GCHM")
gchm["val"] = nn(gchm.GCHM_RESL)
chem = (gchm.pivot_table(index=["LOCA_ID", "SAMP_REF"], columns="GCHM_CODE",
                         values="val", aggfunc="mean")
        .rename(columns={"CO2": "CaCO3_CO2", "AS": "SO4", "WCL": "Cl",
                         "PH": "pH", "LOI": "LOI"}))

lab = base.merge(grading, on=["LOCA_ID", "SAMP_REF"], how="left",
                 suffixes=("", "_gr"))
for df in (lden, lnmc, lpdn, lpen, llpl, reld, ltch):
    lab = lab.merge(df, on=["LOCA_ID", "SAMP_REF"], how="left")
lab = lab.merge(chem, left_on=["LOCA_ID", "SAMP_REF"], right_index=True, how="left")
lab["w"] = lab.w_lden.fillna(lab.w_lnmc)
lab["site"] = lab.LOCA_ID.str.extract(r"(N10_[0-9]+[a-z]?)")[0]

# relative density from the Proctor limits + particle density
e_max = lab.rho_s / lab.rho_dmin - 1
e_min = lab.rho_s / lab.rho_dmax - 1
e = lab.rho_s / lab.rho_d - 1
lab["Dr_lab"] = 100 * (e_max - e) / (e_max - e_min)

print("lab samples:", len(lab))
for c in ["fines", "clay", "Cu", "D10", "D60", "w", "rho_d", "rho_s", "K" if False else "k_m_s",
          "LL", "PI", "Dr_lab", "CaCO3_CO2", "SO4", "Cl", "pH", "LOI", "lambda_W_mK"]:
    if c in lab:
        print(f"  {c:12} n={lab[c].notna().sum():4d}")

# --------------------------------------------------------- match to the CPT
feat = pd.read_parquet(os.path.join(OUT, "features.parquet"))
feat["loca"] = feat.site.str.replace(r"_(CPT|SAM)$", "", regex=True)
# prefer the full-depth sounding of a site
deep = (feat.groupby("loca").z.max().sort_values(ascending=False).index.tolist())
cpt_by_loca = {k: v for k, v in feat.groupby("loca")}

TOL = 0.35
rows = []
for i, r in lab.iterrows():
    d = cpt_by_loca.get(r.site)
    if d is None or not np.isfinite(r.z):
        continue
    dd = d[(d.z - r.z).abs() <= TOL]
    if len(dd) < 3:
        dd = d.iloc[np.argsort((d.z - r.z).abs())[:3]]
        if (dd.z - r.z).abs().min() > 1.0:
            continue
    rows.append({"idx": i,
                 "n_cpt": len(dd),
                 "Qtn": dd.Qtn.median(), "Fr": dd.Fr.median(), "Ic": dd.Ic.median(),
                 "Bq": dd.Bq.median(), "facies": dd.facies.mode().iloc[0],
                 "facies_p": dd.cluster_p.mean(),
                 "z_cpt": dd.z.median()})
match = pd.DataFrame(rows).set_index("idx")
labc = lab.join(match, how="inner")
print(f"\nmatched samples: {len(labc)} of {len(lab)} "
      f"({labc.site.nunique()} locations)")

# ------------------------------------------------------------ correlations
CPT_VARS = ["Qtn", "Fr", "Ic", "Bq"]
LAB_VARS = ["fines", "clay", "silt", "sand", "gravel", "D10", "D60", "Cu", "w",
            "rho_d", "rho_s", "k_m_s", "LL", "PI", "CaCO3_CO2", "LOI"]


def spearman(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 12:
        return np.nan, m.sum()
    return stats.spearmanr(a[m], b[m]).statistic, m.sum()


corr = []
for c in CPT_VARS:
    for l in LAB_VARS:
        rho, n = spearman(labc[c].values, labc[l].values)
        corr.append({"cpt": c, "lab": l, "spearman": rho, "n": n})
corr = pd.DataFrame(corr)
corr.to_csv(os.path.join(TAB, "lab_correlations.csv"), index=False)
print("\nstrongest |rho| (n>=25):")
print(corr[corr.n >= 25].reindex(corr[corr.n >= 25].spearman.abs()
                                 .sort_values(ascending=False).index)
      .head(14).to_string(index=False))

# ---------------------------------------------------- parametric relations
fits = {}


def fit_loglin(x, y, name, ymin=0.5):
    m = np.isfinite(x) & np.isfinite(y) & (y > 0)
    xx, yy = x[m], np.log10(y[m] + ymin)
    slope, icept, r, p, se = stats.linregress(xx, yy)
    pred = 10 ** (icept + slope * xx) - ymin
    resid = y[m] - pred
    fits[name] = {"slope": float(slope), "intercept": float(icept),
                  "r2": float(r ** 2), "n": int(m.sum()),
                  "rmse": float(np.sqrt(np.mean(resid ** 2))),
                  "p": float(p)}
    return fits[name]


fits["fines_vs_Ic"] = fit_loglin(labc.Ic.values, labc.fines.values, "fines_vs_Ic")
fits["fines_vs_Fr"] = fit_loglin(np.log10(labc.Fr.values), labc.fines.values,
                                 "fines_vs_Fr")
fits["clay_vs_Ic"] = fit_loglin(labc.Ic.values, labc.clay.values, "clay_vs_Ic")
fits["D60_vs_Qtn"] = fit_loglin(np.log10(labc.Qtn.values), labc.D60.values,
                                "D60_vs_Qtn", ymin=0)
fits["w_vs_Ic"] = fit_loglin(labc.Ic.values, labc.w.values, "w_vs_Ic")
# Robertson & Wride (1998) style Ic(FC) check
fits["fc_bins"] = [{"ic_mid": float(k.mid), "fc_med": float(v.fines.median()),
                    "n": int(v.fines.notna().sum())}
                   for k, v in labc.groupby(pd.cut(labc.Ic, np.arange(1.0, 4.1, 0.15)),
                                            observed=True)]
print("\nfits:")
for k, v in fits.items():
    if isinstance(v, dict):
        print(f"  {k:14} r2={v['r2']:.3f} n={v['n']} rmse={v['rmse']:.1f}")

# ------------------------------------------- multivariate model (grouped CV)
X = labc[["Qtn", "Fr", "Bq"]].copy()
X["logQtn"] = np.log10(X.Qtn)
X = X[["logQtn", "Fr", "Bq"]].values
y = labc.fines.values
groups = labc.site.values
ok = np.isfinite(y)
X, y, groups = X[ok], y[ok], groups[ok]

pipe = make_pipeline(SimpleImputer(strategy="median"),
                     RandomForestRegressor(n_estimators=400, min_samples_leaf=2,
                                           random_state=42, n_jobs=-1))
pred = np.full(len(y), np.nan)
for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
    pipe.fit(X[tr], y[tr])
    pred[te] = pipe.predict(X[te])
r2 = r2_score(y, pred)
mae = mean_absolute_error(y, pred)
print(f"\nRF fines model (GroupKFold by location): R2={r2:.3f}  MAE={mae:.1f}%  n={len(y)}")
pipe.fit(X, y)
imp = pipe.named_steps["randomforestregressor"].feature_importances_
print("  importance logQtn/Fr/Bq:", np.round(imp, 3))

labc["fines_pred"] = np.nan
labc.loc[labc.index[ok], "fines_pred"] = pred

fits["rf_fines"] = {"r2": float(r2), "mae": float(mae), "n": int(len(y)),
                    "importance": [float(v) for v in imp],
                    "n_groups": int(len(np.unique(groups)))}
with open(os.path.join(OUT, "lab_fit.json"), "w") as fh:
    json.dump(fits, fh, indent=2)

# ------------------------------------------------------- facies vs granulometry
byf = labc.groupby("facies").agg(
    n=("fines", "size"), fines=("fines", "median"), clay=("clay", "median"),
    D60=("D60", "median"), w=("w", "median"), Dr=("Dr_lab", "median"),
    Qtn=("Qtn", "median"), Fr=("Fr", "median"))
byf.to_csv(os.path.join(TAB, "lab_by_facies.csv"))
print("\nfacies vs laboratory:")
print(byf.round(2).to_string())

lab.to_parquet(os.path.join(OUT, "lab.parquet"), index=False)
labc.to_parquet(os.path.join(OUT, "lab_cpt.parquet"), index=False)
print("\nwrote lab.parquet / lab_cpt.parquet / tables/lab_*.csv / lab_fit.json")
