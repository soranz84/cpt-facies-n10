"""Benchmark the regression models of Table 4 on the friction angle.

The fines and G0 benchmarks (14_models.py) never scored the same model suite on
the 142 friction angles. This script fills that gap with the same protocol:
grouped cross-validation by location, five folds, four repeated splits, the
same feature set (BASE + CTX, including the mechanical class as one feature)
and the same model configurations.

    python analysis/44_phi_benchmark.py
-> analysis/out/tables/phi_benchmark.csv
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
RNG, N_REPEAT, N_FOLD = 0, 4, 5

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")

feat = pd.read_parquet(os.path.join(OUT, "features.parquet"))
feat["loca"] = feat.site.str.replace(r"_(CPT|SAM)$", "", regex=True)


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
feat["fac"] = feat.facies.astype(float)
BASE = ["Qtn", "Fr", "Ic", "Bq", "z", "sv", "fac"]
CTX = ["Qtn_m1", "Ic_m1", "Qtn_m5", "Ic_m5", "Qtn_grad", "Qtn_sd5"]
feat["zr"] = feat.z.round(2)
_ctx = feat[["loca", "zr"] + CTX + ["fac"]]

mech = pd.read_parquet(os.path.join(OUT, "mech_cpt.parquet"))
d = mech[mech.phi_all.notna() & mech.Qtn.notna()].copy()
d["loca"] = d["site"]
d["zr"] = d.z.round(2)
d = d.drop(columns=[c for c in CTX + ["fac"] if c in d.columns], errors="ignore")
d = d.merge(_ctx, on=["loca", "zr"], how="left")
d[CTX] = d[CTX].fillna(d[CTX].median())
d["sv"] = 8.75 * d["z"].clip(lower=0.1)
d["fac"] = d["fac"].fillna(d.facies.astype(float))
y = d.phi_all.values
print("friction angles:", len(d), "locations:", d.loca.nunique())


def prep(df, cols):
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


def folds_for(groups, rep):
    rng = np.random.RandomState(rep)
    return np.array_split(rng.permutation(np.unique(groups)), N_FOLD)


def cv(model_factory, name):
    X = prep(d, BASE + CTX).values
    res = []
    for rep in range(N_REPEAT):
        pred = np.full(len(d), np.nan)
        for f in folds_for(d.loca.values, rep):
            te = d.loca.isin(f).values
            tr = ~te
            Xtr, Xte = X[tr].copy(), X[te].copy()
            med = np.nanmedian(Xtr, axis=0)
            Xtr = np.where(np.isfinite(Xtr), Xtr, med)
            Xte = np.where(np.isfinite(Xte), Xte, med)
            sc = StandardScaler().fit(Xtr)
            m = model_factory()
            m.fit(sc.transform(Xtr), y[tr])
            pred[te] = m.predict(sc.transform(Xte))
        ok = np.isfinite(pred)
        res.append({"r2": r2_score(y[ok], pred[ok]), "mae": mean_absolute_error(y[ok], pred[ok])})
    r = pd.DataFrame(res)
    print(f"  {name:30} R2={r.r2.mean():+.3f} +-{r.r2.std():.3f}  MAE={r.mae.mean():.3f}")
    return {"target": "phi", "model": "phi|" + name, "r2": r.r2.mean(), "r2_sd": r.r2.std(),
            "mae": r.mae.mean(), "n": len(d), "n_loc": int(d.loca.nunique())}


def mk_ridge():
    return Ridge(alpha=1.0)


def mk_rf():
    return RandomForestRegressor(n_estimators=400, min_samples_leaf=3, random_state=RNG, n_jobs=-1)


def mk_hgb():
    return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06, max_leaf_nodes=15,
                                         l2_regularization=1.0, random_state=RNG)


def mk_lgbm():
    import lightgbm as lgb
    return lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=15,
                             min_child_samples=10, subsample=0.9, colsample_bytree=0.9,
                             reg_lambda=1.0, verbose=-1, random_state=RNG)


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
for nm, f in [("Ridge (linear)", mk_ridge), ("Random forest", mk_rf),
              ("Hist gradient boosting", mk_hgb), ("LightGBM", mk_lgbm),
              ("XGBoost", mk_xgb), ("ANN (MLP 64-32)", mk_mlp),
              ("TabPFN (foundation model)", mk_tabpfn)]:
    rows.append(cv(f, nm))

out = pd.DataFrame(rows)
out.to_csv(os.path.join(TAB, "phi_benchmark.csv"), index=False)
json.dump(rows, open(os.path.join(TAB, "phi_benchmark.json"), "w"), indent=2)
print("wrote phi_benchmark.csv")


# ---- the four simple predictors of Section 4.3 on the same folds -----------
print("\nsimple predictors of Section 4.3, same folds (5-fold grouped, 4 repeats):")


def _pred_cat(labels, yv):
    res = []
    for rep in range(N_REPEAT):
        pred = np.full(len(yv), np.nan)
        for f in folds_for(d.loca.values, rep):
            te = d.loca.isin(f).values
            tr = ~te
            mu = pd.Series(yv[tr]).groupby(pd.Series(labels[tr])).mean()
            pred[te] = pd.Series(labels[te]).map(mu).fillna(yv[tr].mean()).values
        ok = np.isfinite(pred)
        res.append((r2_score(yv[ok], pred[ok]), mean_absolute_error(yv[ok], pred[ok])))
    r = np.array(res)
    return float(r[:, 0].mean()), float(r[:, 0].std()), float(r[:, 1].mean())


def _pred_lin(xv, yv):
    res = []
    for rep in range(N_REPEAT):
        pred = np.full(len(yv), np.nan)
        for f in folds_for(d.loca.values, rep):
            te = d.loca.isin(f).values
            tr = ~te
            b = np.polyfit(xv[tr], yv[tr], 1)
            pred[te] = np.polyval(b, xv[te])
        ok = np.isfinite(pred)
        res.append((r2_score(yv[ok], pred[ok]), mean_absolute_error(yv[ok], pred[ok])))
    r = np.array(res)
    return float(r[:, 0].mean()), float(r[:, 0].std()), float(r[:, 1].mean())


zones = pd.cut(d.Ic.values, [0, 1.31, 2.05, 2.60, 2.95, 3.60, 9], labels=False)
simple = {}
for nm, (r, sd, mae) in (("mechanical classes", _pred_cat(d.facies.values, y)),
                         ("chart zones", _pred_cat(zones, y)),
                         ("linear on Ic", _pred_lin(d.Ic.values, y)),
                         ("linear on log Qtn", _pred_lin(np.log10(d.Qtn.values), y))):
    simple[nm] = {"r2": r, "r2_sd": sd, "mae": mae}
    print(f"  {nm:30} R2={r:+.3f} +-{sd:.3f}  MAE={mae:.3f}")
json.dump(simple, open(os.path.join(TAB, "phi_benchmark_simple.json"), "w"), indent=2)
