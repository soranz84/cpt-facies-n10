"""Recompute the spatial-IDW rows of the benchmark with a corrected feature.

The published stage 14 filled the training spatial column with zeros, so the
feature had zero variance in training and no model could use it (see
paper/review_2026-12-18.md, B5). Here the feature is built leave-one-out inside
each training fold, so it carries the same information in training and at test
time. Only the two boosted rows are recomputed; the rest of the benchmark is
unchanged.

    python analysis/42_idw_fix.py
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
RNG, N_REPEAT, N_FOLD = 0, 4, 5

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")

sites = pd.read_csv(os.path.join(OUT, "cpt_sites.csv")).set_index("site")
feat = pd.read_parquet(os.path.join(OUT, "features.parquet"))
feat["loca"] = feat.site.str.replace(r"_(CPT|SAM)$", "", regex=True)
xy = sites.assign(loca=sites.index.str.replace(r"_(CPT|SAM)$", "", regex=True))
xy = xy.groupby("loca")[["east", "north"]].median()


def add_context(g):
    g = g.sort_values("z").copy()
    for w in (1.0, 5.0):
        n = max(int(w / 0.02), 5)
        g[f"Qtn_m{w:g}"] = g.Qtn.rolling(n, center=True, min_periods=5).median()
        g[f"Ic_m{w:g}"] = g.Ic.rolling(n, center=True, min_periods=5).median()
    g["Qtn_grad"] = np.gradient(np.log10(g.Qtn.values))
    g["Qtn_sd5"] = g.Qtn.rolling(250, center=True, min_periods=5).std()
    return g


feat = pd.concat([add_context(g) for _, g in feat.groupby("loca")], ignore_index=True)
feat["sv"] = 8.75 * feat.z
feat["fac"] = feat.facies.astype(float)
BASE = ["Qtn", "Fr", "Ic", "Bq", "z", "sv", "fac"]
CTX = ["Qtn_m1", "Ic_m1", "Qtn_m5", "Ic_m5", "Qtn_grad", "Qtn_sd5"]
feat["zr"] = feat.z.round(2)
_ctx = feat[["loca", "zr"] + CTX + ["fac"]]


def attach_context(d):
    d = d.copy()
    d["zr"] = d["z"].round(2)
    d = d.drop(columns=[c for c in CTX + ["fac"] if c in d.columns], errors="ignore")
    d = d.merge(_ctx, on=["loca", "zr"], how="left")
    d[CTX] = d[CTX].fillna(d[CTX].median())
    return d


def prep(df, cols):
    df = df.copy()
    if "sv" not in df.columns:
        df["sv"] = 8.75 * df["z"].clip(lower=0.1)
    return df[cols].copy()


def idw_point(pt, co, y, radius=4000.0, zwin=8.0):
    d = np.hypot(co[:, 0] - pt[0], co[:, 1] - pt[1])
    m = (d < radius) & (np.abs(co[:, 2] - pt[2]) < zwin)
    if not m.sum():
        return np.nan
    return float(np.average(y[m], weights=1.0 / (d[m] + 50.0) ** 2))


def idw_feature(co_tr, y_tr, co_te, radius=4000.0, zwin=8.0):
    out = np.full(len(co_te), np.nan)
    for i, (e, n, z) in enumerate(co_te):
        out[i] = idw_point((e, n, z), co_tr, y_tr, radius, zwin)
    return out


lab = pd.read_parquet(os.path.join(OUT, "lab_cpt.parquet"))
lab["loca"] = lab.site.str.replace(r"_(CPT|SAM)$", "", regex=True)
d1 = lab[lab.fines.notna() & lab.Qtn.notna() & lab.Fr.notna() & lab.Ic.notna()].copy()
d1 = attach_context(d1).merge(xy, left_on="loca", right_index=True, how="left")
d1 = d1[d1.east.notna()].reset_index(drop=True)
y1 = np.log10(d1.fines.values + 0.5)
print("fines rows:", len(d1), "locations:", d1.loca.nunique())

COLS = BASE + CTX


def folds_for(groups, rep):
    rng = np.random.RandomState(rep)
    return np.array_split(rng.permutation(np.unique(groups)), N_FOLD)


res, share = [], []
for rep in range(N_REPEAT):
    pred = np.full(len(d1), np.nan)
    for f in folds_for(d1.loca.values, rep):
        te = d1.loca.isin(f).values
        tr = ~te
        Xtr, Xte = prep(d1[tr], COLS).values, prep(d1[te], COLS).values
        a = d1.loc[tr, ["east", "north", "z"]].values
        b = d1.loc[te, ["east", "north", "z"]].values
        ytr = y1[tr]
        # leave one *sounding* out in training, not one interval: at test time the
        # nearest training point is in another sounding, and the feature must be
        # built under the same conditions or it measures nothing
        loc_tr = d1.loc[tr, "loca"].values
        f_tr = np.array([
            idw_point(a[i], a[loc_tr != loc_tr[i]], ytr[loc_tr != loc_tr[i]])
            for i in range(len(a))])
        f_tr = np.where(np.isfinite(f_tr), f_tr, np.nanmedian(f_tr))
        f_te = np.nan_to_num(idw_feature(a, ytr, b), nan=float(np.median(ytr)))
        Xtr = np.column_stack([Xtr, f_tr])
        Xte = np.column_stack([Xte, f_te])
        med = np.nanmedian(Xtr, axis=0)
        Xtr = np.where(np.isfinite(Xtr), Xtr, med)
        Xte = np.where(np.isfinite(Xte), Xte, med)
        sc = StandardScaler().fit(Xtr)
        m = HistGradientBoostingRegressor(random_state=RNG, max_iter=400).fit(
            sc.transform(Xtr), ytr)
        pred[te] = m.predict(sc.transform(Xte))
        share.append(float(np.corrcoef(Xtr[:, -1], ytr)[0, 1]))
    msk = np.isfinite(pred)
    res.append(dict(r2=r2_score(y1[msk], pred[msk]),
                    mae=mean_absolute_error(y1[msk], pred[msk]),
                    mae_phys=mean_absolute_error(10 ** y1[msk] - 0.5, 10 ** pred[msk] - 0.5)))
r = pd.DataFrame(res)
row = dict(target="fines", model="fines|HGB + spatial IDW", r2=r.r2.mean(),
           r2_sd=r.r2.std(), mae=r.mae.mean(), mae_phys=r.mae_phys.mean(), n=len(d1),
           n_loc=int(d1.loca.nunique()))
print(f"HGB + corrected IDW: R2 = {row['r2']:.3f} +- {row['r2_sd']:.3f}  "
      f"MAE = {row['mae']:.3f}")
print(f"corr(IDW feature, target) inside training folds: {np.mean(share):+.3f} "
      f"(sd {np.std(share):.3f})")

# write the updated benchmark: replace the HGB row, drop the TabPFN duplicate
bm = pd.read_csv(os.path.join(TAB, "model_benchmark.csv"))
bm = bm[bm.model != "fines|TabPFN + spatial IDW"]
bm.loc[bm.model == "fines|HGB + spatial IDW", ["r2", "r2_sd", "mae", "mae_phys"]] = \
    [row["r2"], row["r2_sd"], row["mae"], row["mae_phys"]]

# ------------------------------------------------------------------ G0 target
ps = pd.read_parquet(os.path.join(OUT, "ps_cpt.parquet")).dropna(
    subset=["G0", "Qtn"]).copy()
ps = ps[ps.Fr.notna() & ps.Ic.notna() & ps.z.notna()]
ps = attach_context(ps).merge(xy, left_on="loca", right_index=True, how="left")
ps = ps[ps.east.notna()].reset_index(drop=True)
y2 = np.log10(ps.G0.values)
print("G0 rows:", len(ps), "locations:", ps.loca.nunique())

res2, share2 = [], []
for rep in range(N_REPEAT):
    pred = np.full(len(ps), np.nan)
    for f in folds_for(ps.loca.values, rep):
        te = ps.loca.isin(f).values
        tr = ~te
        Xtr, Xte = prep(ps[tr], COLS).values, prep(ps[te], COLS).values
        a = ps.loc[tr, ["east", "north", "z"]].values
        b = ps.loc[te, ["east", "north", "z"]].values
        ytr = y2[tr]
        loc_tr = ps.loc[tr, "loca"].values
        f_tr = np.array([idw_point(a[i], a[loc_tr != loc_tr[i]], ytr[loc_tr != loc_tr[i]])
                         for i in range(len(a))])
        f_tr = np.where(np.isfinite(f_tr), f_tr, np.nanmedian(f_tr))
        f_te = np.nan_to_num(idw_feature(a, ytr, b), nan=float(np.median(ytr)))
        Xtr = np.column_stack([Xtr, f_tr])
        Xte = np.column_stack([Xte, f_te])
        med = np.nanmedian(Xtr, axis=0)
        Xtr = np.where(np.isfinite(Xtr), Xtr, med)
        Xte = np.where(np.isfinite(Xte), Xte, med)
        sc = StandardScaler().fit(Xtr)
        m = HistGradientBoostingRegressor(random_state=RNG, max_iter=400).fit(
            sc.transform(Xtr), ytr)
        pred[te] = m.predict(sc.transform(Xte))
        share2.append(float(np.corrcoef(Xtr[:, -1], ytr)[0, 1]))
    msk = np.isfinite(pred)
    res2.append(dict(r2=r2_score(y2[msk], pred[msk]),
                     mae=mean_absolute_error(y2[msk], pred[msk]),
                     mae_phys=mean_absolute_error(10 ** y2[msk], 10 ** pred[msk])))
r2 = pd.DataFrame(res2)
row2 = dict(target="G0", model="G0|HGB + spatial IDW", r2=r2.r2.mean(),
            r2_sd=r2.r2.std(), mae=r2.mae.mean(), mae_phys=r2.mae_phys.mean(), n=len(ps),
            n_loc=int(ps.loca.nunique()))
print(f"G0 + corrected IDW: R2 = {row2['r2']:.3f} +- {row2['r2_sd']:.3f}  "
      f"MAE = {row2['mae']:.3f}")
print(f"corr(IDW feature, target) inside training folds: {np.mean(share2):+.3f} "
      f"(sd {np.std(share2):.3f})")
bm.loc[bm.model == "G0|HGB + spatial IDW", ["r2", "r2_sd", "mae", "mae_phys"]] = \
    [row2["r2"], row2["r2_sd"], row2["mae"], row2["mae_phys"]]
bm.to_csv(os.path.join(TAB, "model_benchmark.csv"), index=False)
json.dump(dict(fines=row, G0=row2), open(os.path.join(TAB, "model_benchmark_idw.json"), "w"),
          indent=2)
print("updated model_benchmark.csv (both targets)")
