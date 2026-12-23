"""Stage B: normalisation, Robertson SBTn, facies clustering.

Inputs : analysis/out/cpt_rows.parquet, cpt_sites.csv
Outputs: analysis/out/features.parquet, clusters.npz, tables/*.csv
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")
os.makedirs(TAB, exist_ok=True)
RNG = 42

PA = 100.0          # kPa
GAMMA_SAT = 19.0    # kN/m3  (assumption, documented in report)
GAMMA_W = 10.25     # kN/m3

df = pd.read_parquet(os.path.join(OUT, "cpt_rows.parquet"))
sites = pd.read_csv(os.path.join(OUT, "cpt_sites.csv"))

# ---------------------------------------------------------------- clean up
# unique site key from file stem (N10_28_SAM vs N10_28_CPT collided)
df["site"] = df["file"].str.replace(r"\.ags$", "", regex=True)
df["loca"] = df["site"].str.replace(r"_(CPT|SAM)$", "", regex=True)

n0 = len(df)
df = df[df.z >= 0]
# duplicate depths (2026-12-22): 434 identical copies and 60 conflicting readings at push
# boundaries. Keep the first record in file order, i.e. the end of the earlier push; the start
# of a new push sits in soil disturbed by drilling. (Previously the duplicates were averaged;
# 48_dedup_sensitivity.py documents the difference.)
df = df.drop_duplicates(["site", "z"], keep="first")[["site", "z", "qt", "qc", "fs", "fr",
    "u2", "bq", "qnet", "qtn", "frn", "ic", "ic_nonnorm", "dr"]].reset_index(drop=True)
df["loca"] = df["site"].str.replace(r"_(CPT|SAM)$", "", regex=True)
print(f"rows {n0} -> {len(df)} after depth-deduplication")

# ------------------------------------------------------- stress & SBT index
z = df.z.values
MPA = 1000.0          # qc/qt are MPa in the AGS; fs and u2 are already kPa
qc = df.qc.values * MPA
fs = df.fs.values
sv0 = GAMMA_SAT * z
u0 = GAMMA_W * z
sv_eff = np.maximum(sv0 - u0, 2.0)

qt_est = np.where(np.isfinite(df.qt.values), df.qt.values * MPA, qc)
df["qt_used"] = qt_est
print("median (qt-qc)/qc where both exist:", np.nanmedian((df.qt - df.qc) / df.qc).round(4))

n_exp = np.ones_like(z)
for _ in range(6):
    Qtn = (qt_est - sv0) / PA * (PA / sv_eff) ** n_exp
    Fr = fs / np.maximum(qt_est - sv0, 1e-3) * 100.0
    Fr = np.clip(Fr, 0.05, 20.0)
    lq = np.log10(np.maximum(Qtn, 1e-3))
    Ic = np.sqrt((3.47 - lq) ** 2 + (np.log10(Fr) + 1.22) ** 2)
    n_exp = np.clip(0.381 * Ic + 0.05 * sv_eff / PA - 0.15, 0.5, 1.0)

df["Qtn"] = Qtn
df["Fr"] = Fr
df["Ic"] = Ic
df["Bq"] = np.where(np.isfinite(df.u2), (df.u2 - u0) / np.maximum(qt_est - sv0, 1e-3), np.nan)

ok = ((df.qc > 0) & df.fs.notna() & np.isfinite(df.Qtn) & np.isfinite(df.Fr)
      & (df.Qtn > 0.02) & (df.z >= 0.2))
print("valid rows for clustering:", int(ok.sum()), f"({ok.mean():.1%})")
feat = df[ok].copy()

# validation against the values supplied by the data provider
m = feat.ic.notna() & feat.qtn.notna()
r = np.corrcoef(np.log10(feat.loc[m, "Qtn"]), np.log10(feat.loc[m, "qtn"]))[0, 1]
bias = (feat.loc[m, "Ic"] - feat.loc[m, "ic"]).mean()
print(f"validation vs provider columns: n={m.sum()} corr(log Qtn)={r:.3f} "
      f"mean Ic diff={bias:+.3f}  median abs Ic diff={(feat.loc[m,'Ic']-feat.loc[m,'ic']).abs().median():.3f}")

# ------------------------------------------------------ Robertson SBT zones
# Ic-based boundaries (Robertson 2010, simplified)
ZONES = [(0, 1.31, "7", "gravelly sand / dense sand"),
         (1.31, 2.05, "6", "clean sand"),
         (2.05, 2.60, "5", "sand mixtures"),
         (2.60, 2.95, "4", "silt mixtures"),
         (2.95, 3.60, "3", "clay"),
         (3.60, 9, "2", "organic / sensitive fine grained")]


def zone_of(ic):
    lab = np.full(len(ic), "", dtype=object)
    for lo, hi, code, _ in ZONES:
        lab[(ic >= lo) & (ic < hi)] = code
    return lab


feat["sbt"] = zone_of(feat.Ic.values)

# ------------------------------------------------------------- clustering
X = np.column_stack([np.log10(feat.Qtn.values), feat.Fr.values])
scaler = StandardScaler().fit(X)
Xs = scaler.transform(X)

rs = np.random.RandomState(RNG)
sub = rs.choice(len(Xs), min(30000, len(Xs)), replace=False)

diag = []
for k in range(2, 11):
    gmm = GaussianMixture(n_components=k, covariance_type="full", n_init=5,
                          random_state=RNG).fit(Xs)
    lab = gmm.predict(Xs)
    lab_s = lab[sub]
    diag.append({"k": k, "bic": gmm.bic(Xs), "aic": gmm.aic(Xs),
                 "silhouette": silhouette_score(Xs[sub], lab_s),
                 "ch": calinski_harabasz_score(Xs[sub], lab_s),
                 "db": davies_bouldin_score(Xs[sub], lab_s),
                 "ari_vs_sbt": adjusted_rand_score(feat.sbt.values[sub], lab_s)})
    print(diag[-1])

# bootstrap stability of the partition (mean pairwise ARI over resamples)
val = rs.choice(len(Xs), min(8000, len(Xs)), replace=False)
stabs = []
for k in range(2, 11):
    labs = []
    for s in range(8):
        idx = np.random.RandomState(1000 + s).choice(len(Xs), min(20000, len(Xs)), replace=False)
        g = GaussianMixture(n_components=k, covariance_type="full", n_init=2,
                            random_state=s).fit(Xs[idx])
        labs.append(g.predict(Xs[val]))
    aris = [adjusted_rand_score(a, b) for i, a in enumerate(labs) for b in labs[i + 1:]]
    stabs.append({"k": k, "stability": float(np.mean(aris))})
    print("stability", stabs[-1])
diag = pd.DataFrame(diag).merge(pd.DataFrame(stabs), on="k")
diag.to_csv(os.path.join(TAB, "cluster_selection.csv"), index=False)

K = 6
gmm = GaussianMixture(n_components=K, covariance_type="full", n_init=10,
                      random_state=RNG).fit(Xs)
lab = gmm.predict(Xs)
feat["cluster"] = lab
feat["cluster_p"] = gmm.predict_proba(Xs).max(axis=1)

km = KMeans(n_clusters=K, n_init=20, random_state=RNG).fit(Xs)
print("ARI gmm vs kmeans:", adjusted_rand_score(km.labels_, lab))
print("ARI gmm vs SBT  :", adjusted_rand_score(feat.sbt.values, lab))

# name clusters by increasing stiffness (median Qtn)
order = feat.groupby("cluster").Qtn.median().sort_values().index.tolist()
remap = {c: i + 1 for i, c in enumerate(order)}
feat["facies"] = feat.cluster.map(remap)
cent = feat.groupby("facies").agg(
    n=("Qtn", "size"), Qtn=("Qtn", "median"), Fr=("Fr", "median"),
    Ic=("Ic", "median"), Bq=("Bq", "median"), z=("z", "median"),
    z_q1=("z", lambda s: s.quantile(.25)), z_q3=("z", lambda s: s.quantile(.75)))
cent["share"] = cent.n / cent.n.sum()
cent["Qtn_min"] = feat.groupby("facies").Qtn.quantile(.10)
cent["Qtn_max"] = feat.groupby("facies").Qtn.quantile(.90)
cent.to_csv(os.path.join(TAB, "facies_centroids.csv"))
print("\n", cent.round(3).to_string())

# run-length coherence along depth (does each facies form layers?)
def mean_run(site_df):
    v = site_df.sort_values("z").facies.values
    if len(v) < 3:
        return np.nan
    return len(v) / (1 + np.sum(v[1:] != v[:-1]))


runs = feat.groupby("site")[["z", "facies"]].apply(mean_run).dropna()
print(f"\nmean vertical run length: {runs.mean():.1f} samples "
      f"(= {runs.mean()*0.02:.2f} m at 2 cm); depth span per run "
      f"{feat.groupby('site').z.max().mean()/runs.mean():.1f} m")

# ------------------------------------------------- depth / site composition
bins = np.arange(0, 85, 5)
feat["zbin"] = pd.cut(feat.z, bins, right=False)
comp_depth = (feat.pivot_table(index="zbin", columns="facies", values="z",
                                aggfunc="size", observed=False)
              .fillna(0))
comp_depth = comp_depth.div(comp_depth.sum(axis=1), axis=0)
comp_depth.to_csv(os.path.join(TAB, "facies_by_depth.csv"))

comp_site = (feat.pivot_table(index="site", columns="facies", values="z",
                              aggfunc="size", observed=True).fillna(0))
comp_site = comp_site.div(comp_site.sum(axis=1), axis=0)
comp_site.to_csv(os.path.join(TAB, "facies_by_site.csv"))

sbt_depth = (feat.pivot_table(index="zbin", columns="sbt", values="z",
                              aggfunc="size", observed=False).fillna(0))
sbt_depth = sbt_depth.div(sbt_depth.sum(axis=1), axis=0)
sbt_depth.to_csv(os.path.join(TAB, "sbt_by_depth.csv"))

# -------------------------------------- 3-feature clustering (pore pressure)
sub3 = feat[feat.Bq.notna() & np.isfinite(feat.Bq)]
X3 = np.column_stack([np.log10(sub3.Qtn.values), sub3.Fr.values,
                      np.clip(sub3.Bq.values, -0.3, 1.0)])
X3s = StandardScaler().fit_transform(X3)
idx3 = np.random.RandomState(RNG).choice(len(X3s), min(30000, len(X3s)), replace=False)
d3 = []
for k in range(2, 10):
    g = GaussianMixture(n_components=k, covariance_type="full", n_init=5,
                         random_state=RNG).fit(X3s)
    lab3 = g.predict(X3s)
    d3.append({"k": k, "bic": g.bic(X3s),
               "silhouette": silhouette_score(X3s[idx3], lab3[idx3])})
d3 = pd.DataFrame(d3)
d3.to_csv(os.path.join(TAB, "cluster_selection_3feat.csv"), index=False)
print("\n3-feature (with Bq) selection:\n", d3.round(3).to_string(index=False))

feat["zbin"] = feat["zbin"].astype(str)
feat.to_parquet(os.path.join(OUT, "features.parquet"), index=False)
meta = {"K": K, "n_rows": int(len(feat)), "gamma_sat": GAMMA_SAT,
        "silhouette": float(diag.set_index('k').loc[K, 'silhouette']),
        "ari_vs_sbt": float(adjusted_rand_score(feat.sbt.values, lab)),
        "mean_run_samples": float(runs.mean()),
        "validation": {"n": int(m.sum()), "corr_logQtn": float(r),
                       "mean_Ic_diff": float(bias)}}
with open(os.path.join(OUT, "cluster_meta.json"), "w") as fh:
    json.dump(meta, fh, indent=2)
print("\n", meta)
