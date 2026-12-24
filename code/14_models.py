"""Stage F: model benchmark for the N-10.1 CPT -> property prediction problem.

Targets
  T1  fines content            (455 grading tests, 30 locations, regression)
  T2  small-strain modulus G0  (1838 P-S measurements, 30 locations, regression)
  T3  described lithology      (interval level, grouped by location, 5 classes)

Protocol: grouped cross-validation by location, repeated with different group
splits (mean +/- sd), so that the reported differences are not split noise.
Spatial features are rebuilt inside every fold from training locations only.
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
RNG = 0
N_REPEAT = 4
N_FOLD = 5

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
ALL = BASE + CTX

feat["zr"] = feat.z.round(2)
_ctx = feat[["loca", "zr"] + CTX + ["fac"]]


def attach_context(d):
    """Bring the profile-context features to a table that already has loca and a CPT depth."""
    d = d.copy()
    col = "z_cpt" if "z_cpt" in d.columns else "z"
    d["zr"] = d[col].round(2)
    d = d.drop(columns=[c for c in CTX + ["fac"] if c in d.columns], errors="ignore")
    d = d.merge(_ctx, on=["loca", "zr"], how="left")
    d[CTX] = d[CTX].fillna(d[CTX].median())
    return d


def prep(df, cols):
    df = df.copy()
    if "sv" not in df.columns:
        df["sv"] = 8.75 * df["z"].clip(lower=0.1)
    X = df[cols].copy()
    if "Qtn" in X:
        X["logQtn"] = np.log10(X.Qtn.clip(lower=0.5))
        X = X.drop(columns=["Qtn"])
    if "sv" in X:
        X["logsv"] = np.log10(X.sv.clip(lower=1))
        X = X.drop(columns=["sv"])
    if "Bq" in X:
        X["logBq"] = np.log10(np.abs(X.Bq).clip(lower=1e-4))
    return X.astype(float)


# ------------------------------------------------------------------- datasets
lab = pd.read_parquet(os.path.join(OUT, "lab_cpt.parquet"))
d1 = lab[lab.fines.notna() & lab.Qtn.notna()].copy()
d1["loca"] = d1["site"]
d1 = attach_context(d1)
d1 = d1.join(xy, on="loca")
y1 = np.log10(d1.fines.values + 1.0)

ps = pd.read_parquet(os.path.join(OUT, "ps_cpt.parquet")).dropna(subset=["G0", "Qtn"]).copy()
ps = attach_context(ps)
ps = ps.join(xy, on="loca")
y2 = np.log10(ps.G0.values)

geol = pd.read_parquet(os.path.join(OUT, "geol_facies.parquet"))
# rebuild the interval-level lithology set from the AGS layers
from ags import read_ags

gg = read_ags(os.path.join(ROOT, "data", "N-10.1", "gdf",
                           "GeoDin_DB_N10-1_final_rev1_20241030.AGS"))["GEOL"]["rows"]
geo = pd.DataFrame(gg)
geo["top"] = pd.to_numeric(geo.GEOL_TOP, errors="coerce")
geo["bot"] = pd.to_numeric(geo.GEOL_BASE, errors="coerce")
geo["loca"] = geo.LOCA_ID.str.extract(r"(N10_[0-9]+[a-z]?)")[0]


def litho(txt):
    head = str(txt).lower().split(",")[0]
    for key in ("peat", "till", "boulder", "clay", "silt", "gravel",
                "coarse sand", "medium sand", "fine sand", "sand"):
        if key in head:
            return key
    return "other"


geo["lith"] = geo.GEOL_DESC.map(litho)
CLASSES = ["fine sand", "medium sand", "coarse sand", "silt", "clay"]
parts = []
for _, r in geo[geo.lith.isin(CLASSES)].iterrows():
    d = feat[(feat.loca == r.loca) & (feat.z >= r.top) & (feat.z < r.bot)]
    if len(d) < 5:
        continue
    d = d.iloc[::5].copy()          # decimate to 10 cm
    d["lith"] = r.lith
    parts.append(d)
d3 = pd.concat(parts, ignore_index=True)
y3 = d3.lith.values
print("datasets: fines %d / %d loc, G0 %d / %d loc, lithology %d / %d loc"
      % (len(d1), d1.loca.nunique(), len(ps), ps.loca.nunique(),
         len(d3), d3.loca.nunique()))
print("  lithology classes:", pd.Series(y3).value_counts().to_dict())


# ------------------------------------------------------------ spatial features
def idw_point(pt, co, y, radius=4000.0, zwin=8.0):
    """Inverse-distance mean of the training target around one point."""
    d = np.hypot(co[:, 0] - pt[0], co[:, 1] - pt[1])
    m = (d < radius) & (np.abs(co[:, 2] - pt[2]) < zwin)
    if not m.sum():
        return np.nan
    return float(np.average(y[m], weights=1.0 / (d[m] + 50.0) ** 2))


def idw_feature(co_tr, y_tr, co_te, radius=4000.0, zwin=8.0):
    out = np.full(len(co_te), np.nan)
    for i, (e, n, z) in enumerate(co_te):
        d = np.hypot(co_tr[:, 0] - e, co_tr[:, 1] - n)
        m = (d < radius) & (np.abs(co_tr[:, 2] - z) < zwin)
        if m.sum():
            w = 1.0 / (d[m] + 50.0) ** 2
            out[i] = np.average(y_tr[m], weights=w)
    return out


def folds_for(groups, rep):
    rng = np.random.RandomState(rep)
    return np.array_split(rng.permutation(np.unique(groups)), N_FOLD)


def cv_regression(model_factory, d, y, cols, name, spatial=False, repeats=N_REPEAT):
    X = prep(d, cols).values
    res = []
    for rep in range(repeats):
        pred = np.full(len(d), np.nan)
        for f in folds_for(d.loca.values, rep):
            te = d.loca.isin(f).values
            tr = ~te
            Xtr, Xte, ytr = X[tr].copy(), X[te].copy(), y[tr]
            if spatial:
                a = d.loc[tr, ["east", "north", "z"]].values
                b = d.loc[te, ["east", "north", "z"]].values
                # leave-one-out inside the training set, so the feature carries
                # the same information there as it does at test time
                f_tr = np.array([idw_point(a[i], np.delete(a, i, axis=0),
                                           np.delete(ytr, i)) for i in range(len(a))])
                f_tr = np.where(np.isfinite(f_tr), f_tr, np.nanmedian(f_tr))
                f_te = idw_feature(a, ytr, b)
                Xtr = np.column_stack([Xtr, f_tr])
                Xte = np.column_stack([Xte, np.nan_to_num(f_te, nan=float(np.median(ytr)))])
            med = np.nanmedian(Xtr, axis=0)
            Xtr = np.where(np.isfinite(Xtr), Xtr, med)
            Xte = np.where(np.isfinite(Xte), Xte, med)
            sc = StandardScaler().fit(Xtr)
            m = model_factory()
            m.fit(sc.transform(Xtr), ytr)
            pred[te] = m.predict(sc.transform(Xte))
        msk = np.isfinite(pred)
        # MAE in physical units: G0 in MPa (target log10 G0), fines in % (log10 FC+1)
        inv = (lambda v: 10.0 ** v) if name.startswith("G0") else (lambda v: 10.0 ** v - 1.0)
        res.append({"r2": r2_score(y[msk], pred[msk]),
                    "mae": mean_absolute_error(y[msk], pred[msk]),
                    "mae_phys": mean_absolute_error(inv(y[msk]), inv(pred[msk]))})
    r = pd.DataFrame(res)
    print(f"  {name:30} R2={r.r2.mean():+.3f} +-{r.r2.std():.3f}   MAE={r.mae.mean():.3f}")
    return {"target": name.split("|")[0], "model": name, "r2": r.r2.mean(),
            "r2_sd": r.r2.std(), "mae": r.mae.mean(), "mae_phys": r.mae_phys.mean(),
            "n": len(d), "n_loc": int(d.loca.nunique())}


def cv_classification(model_factory, d, y, cols, name, repeats=N_REPEAT):
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder().fit(y)
    ynum = le.transform(y)
    X = prep(d, cols).values
    res = []
    for rep in range(repeats):
        pred = np.full(len(d), "", dtype=object)
        for f in folds_for(d.loca.values, rep):
            te = d.loca.isin(f).values
            tr = ~te
            med = np.nanmedian(X[tr], axis=0)
            Xtr = np.where(np.isfinite(X[tr]), X[tr], med)
            Xte = np.where(np.isfinite(X[te]), X[te], med)
            sc = StandardScaler().fit(Xtr)
            m = model_factory()
            m.fit(sc.transform(Xtr), ynum[tr])
            pred[te] = le.inverse_transform(m.predict(sc.transform(Xte)))
        msk = pred != ""
        res.append({"acc": accuracy_score(y[msk], pred[msk]),
                    "bal_acc": balanced_accuracy_score(y[msk], pred[msk]),
                    "f1": f1_score(y[msk], pred[msk], average="macro")})
    r = pd.DataFrame(res)
    print(f"  {name:30} acc={r.acc.mean():.3f}  bal.acc={r.bal_acc.mean():.3f}  "
          f"macroF1={r.f1.mean():.3f}")
    return {"target": name.split("|")[0], "model": name, "r2": r.f1.mean(),
            "r2_sd": r.f1.std(), "mae": r.acc.mean(), "n": len(d),
            "n_loc": int(d.loca.nunique())}


# ------------------------------------------------------------------- models
def mk_ridge():
    return Ridge(alpha=1.0)


def mk_rf():
    return RandomForestRegressor(n_estimators=400, min_samples_leaf=3,
                                 random_state=RNG, n_jobs=-1)


def mk_hgb():
    return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06,
                                         max_leaf_nodes=15, l2_regularization=1.0,
                                         random_state=RNG)


def mk_lgbm():
    import lightgbm as lgb
    return lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=15,
                             min_child_samples=10, subsample=0.9,
                             colsample_bytree=0.9, reg_lambda=1.0, verbose=-1,
                             random_state=RNG)


def mk_xgb():
    import xgboost as xgb
    return xgb.XGBRegressor(n_estimators=600, learning_rate=0.05, max_depth=4,
                            subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
                            random_state=RNG, n_jobs=4)


def mk_mlp():
    return MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-2, max_iter=3000,
                        early_stopping=True, n_iter_no_change=50,
                        learning_rate_init=3e-3, random_state=RNG)


def mk_tabpfn():
    from tabpfn import TabPFNRegressor
    return TabPFNRegressor(device="cpu", random_state=RNG)


rows = []
print("\n=== T1  fines content (log10 FC+1) ===")
for nm, f in [("Ridge (linear)", mk_ridge), ("Random forest", mk_rf),
              ("Hist gradient boosting", mk_hgb), ("LightGBM", mk_lgbm),
              ("XGBoost", mk_xgb), ("ANN (MLP 64-32)", mk_mlp),
              ("TabPFN (foundation model)", mk_tabpfn)]:
    rows.append(cv_regression(f, d1, y1, BASE + CTX, "fines|" + nm))
rows.append(cv_regression(mk_hgb, d1, y1, BASE + CTX, "fines|HGB + spatial IDW",
                          spatial=True))
rows.append(cv_regression(mk_tabpfn, d1, y1, BASE + CTX, "fines|TabPFN + spatial IDW",
                          spatial=True))

print("\n=== T2  small-strain modulus G0 (log10) ===")
for nm, f in [("Ridge (linear)", mk_ridge), ("Random forest", mk_rf),
              ("Hist gradient boosting", mk_hgb), ("LightGBM", mk_lgbm),
              ("XGBoost", mk_xgb), ("ANN (MLP 64-32)", mk_mlp)]:
    rows.append(cv_regression(f, ps, y2, ALL, "G0|" + nm))
rows.append(cv_regression(mk_hgb, ps, y2, ALL, "G0|HGB + spatial IDW", spatial=True))

print("\n=== T3  described lithology (5 classes, interval level) ===")


def mk_logit():
    return LogisticRegression(max_iter=3000, C=1.0)


def mk_rfc():
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=400, min_samples_leaf=3,
                                  random_state=RNG, n_jobs=-1)


def mk_hgc():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08,
                                          max_leaf_nodes=15, random_state=RNG)


def mk_mlpc():
    return MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-2, max_iter=3000,
                         early_stopping=True, n_iter_no_change=40, random_state=RNG)


for nm, f in [("Logistic regression", mk_logit), ("Random forest", mk_rfc),
              ("Hist gradient boosting", mk_hgc), ("ANN (MLP 64-32)", mk_mlpc)]:
    rows.append(cv_classification(f, d3, y3, BASE + CTX, "lithology|" + nm))

bench = pd.DataFrame(rows)
bench.to_csv(os.path.join(TAB, "model_benchmark.csv"), index=False)

# ---------------------------------------------------------- learning curve (T1)
print("\n=== learning curve, fines, LightGBM ===")
lc = []
gl = np.unique(d1.loca.values)
for n in [4, 6, 9, 12, 16, 20, 24]:
    rng = np.random.RandomState(1)
    keep = rng.choice(gl, n, replace=False)
    dsub = d1[d1.loca.isin(keep)]
    r = cv_regression(mk_lgbm, dsub, np.log10(dsub.fines.values + 1.0),
                      BASE + CTX, f"lc|{n}", repeats=3)
    lc.append({"n_locations": int(n), "n_samples": len(dsub), "r2": r["r2"],
               "r2_sd": r["r2_sd"]})
lc = pd.DataFrame(lc)
lc.to_csv(os.path.join(TAB, "learning_curve.csv"), index=False)

# ------------------------------------------------------- residual variogram (T1)
print("\n=== residual spatial structure (fines, LightGBM, 1 split) ===")
X = prep(d1, BASE + CTX).values
pred = np.full(len(d1), np.nan)
for f in folds_for(d1.loca.values, 0):
    te = d1.loca.isin(f).values
    med = np.nanmedian(X[~te], axis=0)
    Xtr = np.where(np.isfinite(X[~te]), X[~te], med)
    Xte = np.where(np.isfinite(X[te]), X[te], med)
    sc = StandardScaler().fit(Xtr)
    m = mk_lgbm().fit(sc.transform(Xtr), y1[~te])
    pred[te] = m.predict(sc.transform(Xte))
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
print(vg.round(4).to_string(index=False))
print("\nbenchmark rows:", len(bench))
