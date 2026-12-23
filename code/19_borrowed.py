"""Stage H: three ideas borrowed from the sister study (boregsa).

1. The leakage ladder: the same model scored under three evaluation protocols
   (interval split / location split / region hold-out).
2. The classical ceiling: ordinary kriging of the target, fitted from the samples,
   and a hybrid (CPT model + kriging of its residuals).
3. Physics as a prior: learn the residual of the Robertson-Wride fines relation
   instead of the target itself.
Plus paired tests and seed replication for the model ranking.
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

import lightgbm as lgb

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")
RNG = 0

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

lab = pd.read_parquet(os.path.join(OUT, "lab_cpt.parquet"))
d = lab[lab.fines.notna() & lab.Qtn.notna()].copy()
d["loca"] = d["site"]
d["zr"] = d["z_cpt"].round(2)
d = d.drop(columns=[c for c in CTX + ["fac"] if c in d.columns], errors="ignore")
d = d.merge(feat[["loca", "zr"] + CTX + ["fac"]], on=["loca", "zr"], how="left")
d[CTX] = d[CTX].fillna(d[CTX].median())
d = d.join(xy, on="loca").dropna(subset=["east", "north"]).reset_index(drop=True)
y = np.log10(d.fines.values + 1.0)
X = np.column_stack([
    np.log10(d.Qtn.clip(lower=0.5)), d.Fr, d.Ic,
    np.log10(np.abs(d.Bq).clip(lower=1e-4)), d.z, d.Qtn_grad, d.Qtn_sd5,
    d.Qtn_m5, d.Ic_m5, d.fac.astype(float)])
co = np.column_stack([d.east.values / 1000.0, d.north.values / 1000.0, d.z.values])
groups = d.loca.values
_med = np.nanmedian(X, axis=0)
X = np.where(np.isfinite(X), X, _med)
print("samples:", len(d), "locations:", d.loca.nunique())


def mk_lgbm(seed=0):
    return lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=15,
                             min_child_samples=10, subsample=0.9,
                             colsample_bytree=0.9, reg_lambda=1.0, verbose=-1,
                             random_state=seed)


def run_folds(splits, model_factory=mk_lgbm, target=y, prior=None, cols=X):
    """Return per-fold predictions for the given list of (train, test) index pairs."""
    pred = np.full(len(target), np.nan)
    for tr, te in splits:
        sc = StandardScaler().fit(cols[tr])
        Xtr, Xte = sc.transform(cols[tr]), sc.transform(cols[te])
        t = target[tr] - (prior[tr] if prior is not None else 0.0)
        m = model_factory()
        m.fit(Xtr, t)
        p = m.predict(Xte) + (prior[te] if prior is not None else 0.0)
        pred[te] = p
    return pred


def metrics(pred, target=y):
    m = np.isfinite(pred)
    return {"r2": float(r2_score(target[m], pred[m])),
            "mae": float(mean_absolute_error(target[m], pred[m]))}



def region_split(north, groups, frac=0.6):
    """Region hold-out by whole locations: locations are ordered by northing and the
    southern ones train until they hold `frac` of the samples; the rest are held out.
    Replaces a per-sample cut that split location N10_24 across both sides (2026-12-22)."""
    t = pd.DataFrame({"n": north, "g": groups}).groupby("g").n.agg(["median", "size"])
    t = t.sort_values(["median"], kind="mergesort")
    before = t["size"].cumsum() - t["size"]
    train_locs = t.index[before < frac * len(north)]
    return np.isin(groups, train_locs)

# ------------------------------------------------------------- 1. leakage ladder
print("\n=== 1. the leakage ladder (LightGBM, fines) ===")
gl = np.unique(groups)
ladder = {}

# A: random split by interval (what a naive notebook does)
kf = KFold(n_splits=5, shuffle=True, random_state=0)
ladder["A interval split"] = metrics(run_folds(list(kf.split(X))))

# B: grouped by location (our protocol)
folds = []
for tr_g, te_g in GroupKFold(n_splits=5).split(X, y, groups):
    folds.append((tr_g, te_g))
ladder["B location split"] = metrics(run_folds(folds))

# C: region hold-out (extrapolation: the northern 40% of the samples predicted from the southern 60%)
_trm = region_split(co[:, 1], groups)
tr, te = np.where(_trm)[0], np.where(~_trm)[0]
ladder["C region hold-out"] = metrics(run_folds([(tr, te)]))
for k, v in ladder.items():
    print(f"  {k:20} R2={v['r2']:.3f}  MAE={v['mae']:.3f}")

# -------------------------------------------------------------- 2. kriging ceiling
print("\n=== 2. ordinary kriging (anisotropic exponential, fitted per fold) ===")


def variogram_fit(xyz, val, npairs=20000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(val)
    i = rng.integers(0, n, npairs); j = rng.integers(0, n, npairs)
    m = i != j
    i, j = i[m], j[m]
    dxy = np.hypot(xyz[i, 0] - xyz[j, 0], xyz[i, 1] - xyz[j, 1])
    dz = np.abs(xyz[i, 2] - xyz[j, 2])
    g = 0.5 * (val[i] - val[j]) ** 2
    hr = np.geomspace(0.1, 20, 12); vr = np.geomspace(2, 120, 12)
    bh = np.clip(np.digitize(dxy, hr), 0, len(hr) - 1)
    bv = np.clip(np.digitize(dz, vr), 0, len(vr) - 1)
    b = bh * len(vr) + bv
    cnt = np.bincount(b, minlength=len(hr) * len(vr)).astype(float)
    gam = np.bincount(b, weights=g, minlength=len(hr) * len(vr)) / np.maximum(cnt, 1)
    keep = cnt > 15
    if keep.sum() < 6:
        return 2.0, 10.0, float(np.var(val))
    hh = np.array([np.mean(dxy[b == k]) for k in np.where(keep)[0]])
    zz = np.array([np.mean(dz[b == k]) for k in np.where(keep)[0]])
    gg = gam[keep]
    sill = float(np.var(val))
    best = (1e18, 2.0, 10.0)
    for rh in np.geomspace(0.3, 12, 18):
        for rv in np.geomspace(4, 80, 18):
            u = np.sqrt((hh / rh) ** 2 + (zz / rv) ** 2)
            model = sill * (1 - np.exp(-3 * u))
            err = float(np.mean((gg - model) ** 2))
            if err < best[0]:
                best = (err, rh, rv)
    return best[1], best[2], sill


def krige(xyz_tr, v_tr, xyz_te, params, k=24, nugget_frac=0.10):
    """Simple kriging in a local neighbourhood (covariance form, with a nugget)."""
    rh, rv, sill = params
    nug = max(nugget_frac * sill, 1e-6)
    mu = float(np.mean(v_tr))
    out = np.full(len(xyz_te), np.nan)
    for n, q in enumerate(xyz_te):
        dist = np.sqrt(((xyz_tr[:, 0] - q[0]) / rh) ** 2 +
                       ((xyz_tr[:, 1] - q[1]) / rh) ** 2 +
                       ((xyz_tr[:, 2] - q[2]) / rv) ** 2)
        idx = np.argsort(dist)[:k]
        d = dist[idx]
        dh = np.sqrt(((xyz_tr[idx, 0][:, None] - xyz_tr[idx, 0][None, :]) / rh) ** 2 +
                     ((xyz_tr[idx, 1][:, None] - xyz_tr[idx, 1][None, :]) / rh) ** 2 +
                     ((xyz_tr[idx, 2][:, None] - xyz_tr[idx, 2][None, :]) / rv) ** 2)
        C = sill * np.exp(-3.0 * dh)
        np.fill_diagonal(C, sill + nug)
        c0 = sill * np.exp(-3.0 * d)
        try:
            w = np.linalg.solve(C, c0)
        except np.linalg.LinAlgError:
            w = np.full(len(idx), 1.0 / len(idx))
        out[n] = mu + float(w @ (v_tr[idx] - mu))
    return out


kr_pred = np.full(len(y), np.nan)
res_pred = np.full(len(y), np.nan)
feat_pred = np.full(len(y), np.nan)
hyb_pred = np.full(len(y), np.nan)
for tr, te in folds:
    params = variogram_fit(co[tr], y[tr], seed=0)
    kr_pred[te] = krige(co[tr], y[tr], co[te], params)
    sc = StandardScaler().fit(X[tr])
    m = mk_lgbm().fit(sc.transform(X[tr]), y[tr])
    feat_pred[te] = m.predict(sc.transform(X[te]))
    # hybrid: CPT model, then kriging of its residuals
    res_tr = y[tr] - m.predict(sc.transform(X[tr]))
    res_pred[te] = krige(co[tr], res_tr, co[te], params)
    hyb_pred[te] = feat_pred[te] + res_pred[te]

krig = {"kriging (fitted)": metrics(kr_pred), "CPT features only": metrics(feat_pred),
        "CPT + kriged residuals": metrics(hyb_pred)}
print("  " + " | ".join(f"{k}: R2={v['r2']:.3f}" for k, v in krig.items()))

# --------------------------------------------------- 3. physics as a prior
print("\n=== 3. physics-informed residual learning (Robertson-Wride prior) ===")
prior_all = -0.80 + 0.89 * d.Ic.values          # log10(FC+0.5) from the section-6 fit
prior_fc = np.log10(np.maximum(10 ** prior_all - 0.5, 0.0) + 1.0)   # -> log10(FC+1)
direct = metrics(run_folds(folds))
resid = metrics(run_folds(folds, prior=prior_fc))
print(f"  direct target          R2={direct['r2']:.3f}")
print(f"  prior + learned residual R2={resid['r2']:.3f}")

# ------------------------------------------------- 4. paired tests, seed spread
print("\n=== 4. paired comparison over folds (fines) ===")
MODELS = {"Ridge": lambda: Ridge(alpha=1.0),
          "Random forest": lambda: RandomForestRegressor(400, min_samples_leaf=3,
                                                         random_state=0, n_jobs=-1),
          "LightGBM": mk_lgbm,
          "ANN": lambda: MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-2,
                                      max_iter=3000, early_stopping=True,
                                      random_state=0)}
per_fold = {}
for name, f in MODELS.items():
    vals = []
    for tr, te in folds:
        sc = StandardScaler().fit(X[tr])
        m = f().fit(sc.transform(X[tr]), y[tr])
        vals.append(r2_score(y[te], m.predict(sc.transform(X[te]))))
    per_fold[name] = np.array(vals)
pairs = [("LightGBM", "Ridge"), ("Random forest", "Ridge"), ("LightGBM", "ANN")]
paired = []
for a, b_ in pairs:
    dd = per_fold[a] - per_fold[b_]
    t, p = stats.ttest_rel(per_fold[a], per_fold[b_])
    paired.append({"pair": f"{a} - {b_}", "delta": float(dd.mean()),
                   "ci": float(1.96 * dd.std(ddof=1) / np.sqrt(len(dd))),
                   "p": float(p)})
    print(f"  {a:14} - {b_:14} {dd.mean():+.3f} +- {1.96*dd.std(ddof=1)/np.sqrt(len(dd)):.3f}  p={p:.3f}")

seeds = []
for s in range(3):
    p = run_folds(folds, model_factory=lambda s=s: mk_lgbm(seed=s))
    seeds.append(metrics(p)["r2"])
print(f"  LightGBM seed spread: {np.mean(seeds):.3f} +- {np.std(seeds):.3f}")

out = {"ladder": ladder, "kriging": krig,
       "physics_prior": {"direct": direct, "residual": resid},
       "paired": paired, "seed_r2": seeds}
with open(os.path.join(TAB, "borrowed.json"), "w") as fh:
    json.dump(out, fh, indent=2)
print("\nwrote tables/borrowed.json")
