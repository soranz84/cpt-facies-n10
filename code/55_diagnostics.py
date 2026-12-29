"""Learning curve and residual variogram for the fines content (Fig. fig05_models).

Replaces the LightGBM diagnostics at the end of 14_models.py.

Learning curve: random forest (400 trees, as in the benchmark). For each number of locations n,
ten random subsets of n locations are drawn; each subset is scored by grouped cross-validation
by location (five folds, or n folds when n < 5). Mean and standard deviation over the subsets.

Residual variogram: out-of-fold residuals (measured minus predicted log10(FC+1)) of TabPFN and
of the random forest, first grouped split of the benchmark (folds_for(rep=0)), against
horizontal distance between the tests. LightGBM is recomputed as a check on the old curve.

Writes analysis/out/tables/learning_curve_rf.csv and resid_variogram_models.csv.

    python analysis/55_diagnostics.py
"""
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
RNG, N_FOLD, N_SUBSETS = 0, 5, 10
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")

# ---------------------------------------------------------------- data, as in 14_models.py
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
feat["fac"] = feat.facies.astype(float)
BASE = ["Qtn", "Fr", "Ic", "Bq", "z", "sv", "fac"]
CTX = ["Qtn_m1", "Ic_m1", "Qtn_m5", "Ic_m5", "Qtn_grad", "Qtn_sd5"]
feat["zr"] = feat.z.round(2)
_ctx = feat[["loca", "zr"] + CTX + ["fac"]]


def attach_context(d):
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
    X["logQtn"] = np.log10(X.Qtn.clip(lower=0.5)); X = X.drop(columns=["Qtn"])
    X["logsv"] = np.log10(X.sv.clip(lower=1)); X = X.drop(columns=["sv"])
    X["logBq"] = np.log10(np.abs(X.Bq).clip(lower=1e-4))
    return X.astype(float)


lab = pd.read_parquet(os.path.join(OUT, "lab_cpt.parquet"))
d1 = lab[lab.fines.notna() & lab.Qtn.notna()].copy()
d1["loca"] = d1["site"]
d1 = attach_context(d1).join(xy, on="loca").reset_index(drop=True)
y1 = np.log10(d1.fines.values + 1.0)
X1 = prep(d1, BASE + CTX).values
print("fines:", len(d1), "tests,", d1.loca.nunique(), "locations")


def mk_rf():
    return RandomForestRegressor(n_estimators=400, min_samples_leaf=3, random_state=RNG, n_jobs=-1)


def mk_lgbm():
    import lightgbm as lgb
    return lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=15,
                             min_child_samples=10, subsample=0.9, colsample_bytree=0.9,
                             reg_lambda=1.0, verbose=-1, random_state=RNG)


def mk_tabpfn():
    from tabpfn import TabPFNRegressor
    return TabPFNRegressor(device="cpu", random_state=RNG)


def oof(factory, idx, folds):
    """Out-of-fold predictions for the rows idx, folds given as lists of locations."""
    loc = d1.loca.values[idx]
    pred = np.full(len(idx), np.nan)
    for f in folds:
        te = np.isin(loc, f)
        if not te.any():
            continue
        tr = ~te
        med = np.nanmedian(X1[idx][tr], axis=0)
        Xtr = np.where(np.isfinite(X1[idx][tr]), X1[idx][tr], med)
        Xte = np.where(np.isfinite(X1[idx][te]), X1[idx][te], med)
        sc = StandardScaler().fit(Xtr)
        pred[te] = factory().fit(sc.transform(Xtr), y1[idx][tr]).predict(sc.transform(Xte))
    return pred


# ---------------------------------------------------------------- learning curve (RF)
locs = np.unique(d1.loca.values)
lc = []
for n in [4, 6, 9, 12, 16, 20, 24, 30]:
    scores = []
    for s in range(N_SUBSETS if n < len(locs) else 1):
        keep = np.random.RandomState(100 + s).choice(locs, n, replace=False)
        idx = np.where(d1.loca.isin(keep))[0]
        folds = np.array_split(np.random.RandomState(s).permutation(keep), min(N_FOLD, n))
        p = oof(mk_rf, idx, folds)
        scores.append(r2_score(y1[idx], p))
    lc.append({"n_locations": n, "n_subsets": len(scores), "r2": float(np.mean(scores)),
               "r2_sd": float(np.std(scores)), "r2_median": float(np.median(scores))})
    print(f"  n={n:2d}  R2={np.mean(scores):+.3f} +-{np.std(scores):.3f}  "
          f"(median {np.median(scores):+.3f}, {len(scores)} subsets)", flush=True)
pd.DataFrame(lc).to_csv(os.path.join(TAB, "learning_curve_rf.csv"), index=False)

# ---------------------------------------------------------------- residual variograms
folds0 = np.array_split(np.random.RandomState(0).permutation(locs), N_FOLD)
idx_all = np.arange(len(d1))
co = d1[["east", "north"]].values / 1000.0
ii, jj = np.triu_indices(len(d1), 1)
dist = np.hypot(co[ii, 0] - co[jj, 0], co[ii, 1] - co[jj, 1])
edges = np.array([0, 0.5, 1, 2, 3, 4, 6, 8, 12, 20])
rows = []
for name, fac in (("TabPFN", mk_tabpfn), ("Random forest", mk_rf), ("LightGBM", mk_lgbm)):
    p = oof(fac, idx_all, folds0)
    res = y1 - p
    gam = (res[ii] - res[jj]) ** 2 / 2.0
    print(f"  {name}: out-of-fold R2 = {r2_score(y1, p):.3f}", flush=True)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (dist >= a) & (dist < b)
        if m.sum() > 30:
            rows.append({"model": name, "lag_km": 0.5 * (a + b), "gamma": float(gam[m].mean()),
                         "n": int(m.sum()), "r2_oof": float(r2_score(y1, p))})
vg = pd.DataFrame(rows)
vg.to_csv(os.path.join(TAB, "resid_variogram_models.csv"), index=False)
piv = vg.pivot(index="lag_km", columns="model", values="gamma")
print((piv / piv.mean()).round(3).to_string())
