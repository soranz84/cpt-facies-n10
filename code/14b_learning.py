"""Learning curve and residual variogram for the fines model (LightGBM)."""
import os
import warnings

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")
N_REPEAT, N_FOLD = 3, 5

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
feat["zr"] = feat.z.round(2)
feat["fac"] = feat.facies.astype(float)
CTX = ["Qtn_m1", "Ic_m1", "Qtn_m5", "Ic_m5", "Qtn_grad", "Qtn_sd5"]
COLS = ["Qtn", "Fr", "Ic", "Bq", "z", "fac"] + CTX
_ctx = feat[["loca", "zr"] + CTX + ["fac"]]

lab = pd.read_parquet(os.path.join(OUT, "lab_cpt.parquet"))
d1 = lab[lab.fines.notna() & lab.Qtn.notna()].copy()
d1["loca"] = d1["site"]
d1["zr"] = d1["z_cpt"].round(2)
d1 = d1.drop(columns=[c for c in CTX + ["fac"] if c in d1.columns], errors="ignore")
d1 = d1.merge(_ctx, on=["loca", "zr"], how="left")
d1[CTX] = d1[CTX].fillna(d1[CTX].median())
d1["sv"] = 8.75 * d1.z.clip(lower=0.1)
d1 = d1.join(xy, on="loca")


def prep(df):
    X = pd.DataFrame({
        "logQtn": np.log10(df.Qtn.clip(lower=0.5)),
        "Fr": df.Fr, "Ic": df.Ic, "logBq": np.log10(np.abs(df.Bq).clip(lower=1e-4)),
        "z": df.z, "logsv": np.log10(df.sv.clip(lower=1)),
        "fac": df.fac.astype(float),
    })
    for c in CTX:
        X[c] = df[c]
    return X.values


def mk():
    return lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=15,
                             min_child_samples=10, subsample=0.9,
                             colsample_bytree=0.9, reg_lambda=1.0, verbose=-1,
                             random_state=0)


def cv(d, y, repeats=N_REPEAT):
    X = prep(d)
    out = []
    groups = np.unique(d.loca.values)
    nf = min(N_FOLD, len(groups))
    for rep in range(repeats):
        folds = np.array_split(np.random.RandomState(rep).permutation(groups), nf)
        pred = np.full(len(d), np.nan)
        for f in folds:
            te = d.loca.isin(f).values
            med = np.nanmedian(X[~te], axis=0)
            Xtr = np.where(np.isfinite(X[~te]), X[~te], med)
            Xte = np.where(np.isfinite(X[te]), X[te], med)
            sc = StandardScaler().fit(Xtr)
            pred[te] = mk().fit(sc.transform(Xtr), y[~te]).predict(sc.transform(Xte))
        m = np.isfinite(pred)
        out.append(r2_score(y[m], pred[m]))
    return float(np.mean(out)), float(np.std(out))


y1 = np.log10(d1.fines.values + 1.0)
lc = []
for n in [4, 6, 9, 12, 16, 20, 24]:
    keep = np.random.RandomState(1).choice(np.unique(d1.loca.values), n, replace=False)
    sub = d1[d1.loca.isin(keep)]
    r2, sd = cv(sub, np.log10(sub.fines.values + 1.0))
    lc.append({"n_locations": n, "n_samples": len(sub), "r2": r2, "r2_sd": sd})
    print(f"  {n:2d} locations ({len(sub):3d} samples): R2={r2:.3f}")
pd.DataFrame(lc).to_csv(os.path.join(TAB, "learning_curve.csv"), index=False)

# residual variogram
X = prep(d1)
groups = np.unique(d1.loca.values)
folds = np.array_split(np.random.RandomState(0).permutation(groups), min(N_FOLD, len(groups)))
pred = np.full(len(d1), np.nan)
for f in folds:
    te = d1.loca.isin(f).values
    med = np.nanmedian(X[~te], axis=0)
    Xtr = np.where(np.isfinite(X[~te]), X[~te], med)
    Xte = np.where(np.isfinite(X[te]), X[te], med)
    sc = StandardScaler().fit(Xtr)
    pred[te] = mk().fit(sc.transform(Xtr), y1[~te]).predict(sc.transform(Xte))
res = y1 - pred
co = d1[["east", "north"]].values / 1000.0
ii, jj = np.triu_indices(len(d1), 1)
dist = np.hypot(co[ii, 0] - co[jj, 0], co[ii, 1] - co[jj, 1])
gam = (res[ii] - res[jj]) ** 2 / 2.0
edges = np.array([0, 0.5, 1, 2, 3, 4, 6, 8, 12, 20])
vg = []
for a, b in zip(edges[:-1], edges[1:]):
    m = (dist >= a) & (dist < b)
    if m.sum() > 30:
        vg.append({"lag_km": 0.5 * (a + b), "gamma": float(gam[m].mean()),
                   "n": int(m.sum())})
vg = pd.DataFrame(vg)
vg.to_csv(os.path.join(TAB, "resid_variogram.csv"), index=False)
np.save(os.path.join(OUT, "resid.npy"), np.column_stack([co, res]))
print(vg.round(4).to_string(index=False))
print("residual sd:", float(np.std(res)))
