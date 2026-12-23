"""Stage N: prediction intervals for the fines model (outlook item 4).

Four constructions, all under the same grouped-by-location CV:
  1. normal      yhat +- 1.645 sigma (sigma from the fit locations)
  2. quantile    LightGBM quantile regression, alpha = 0.05 / 0.95
  3. split-cond  split conformal on |residual| of the point model
  4. CQR         conformalised quantile regression (Romano et al. 2019)
Reported: empirical coverage of the nominal 90 % interval, median width in percentage
points, and how coverage degrades under the regional hold-out.
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")
ALPHA = 0.10

sites = pd.read_csv(os.path.join(OUT, "cpt_sites.csv")).set_index("site")
feat = pd.read_parquet(os.path.join(OUT, "features.parquet"))
feat["loca"] = feat.site.str.replace(r"_(CPT|SAM)$", "", regex=True)
feat["zr"] = feat.z.round(2)
feat["fac"] = feat.facies.astype(float)
CTX = ["Qtn_m1", "Ic_m1", "Qtn_m5", "Ic_m5", "Qtn_grad", "Qtn_sd5"]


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
xy = sites.assign(loca=sites.index.str.replace(r"_(CPT|SAM)$", "", regex=True))
xy = xy.groupby("loca")[["east", "north"]].median()

lab = pd.read_parquet(os.path.join(OUT, "lab_cpt.parquet"))
d = lab[lab.fines.notna() & lab.Qtn.notna()].copy()
d["loca"] = d["site"]
d["zr"] = d["z_cpt"].round(2)
d = d.drop(columns=[c for c in CTX + ["fac"] if c in d.columns], errors="ignore")
d = d.merge(feat[["loca", "zr"] + CTX + ["fac"]], on=["loca", "zr"], how="left")
d[CTX] = d[CTX].fillna(d[CTX].median())
d = d.join(xy, on="loca").dropna(subset=["east", "north"]).reset_index(drop=True)
X = np.column_stack([
    np.log10(d.Qtn.clip(lower=0.5)), d.Fr, d.Ic,
    np.log10(np.abs(d.Bq).clip(lower=1e-4)), d.z,
    np.log10((8.75 * d.z).clip(lower=1)), d.fac.astype(float), d[CTX].values])
X = np.where(np.isfinite(X), X, np.nanmedian(X, axis=0))
y = np.log10(d.fines.values + 1.0)          # modelled space
groups = d.loca.values
print("samples:", len(d), "locations:", d.loca.nunique())

QF = dict(n_estimators=600, learning_rate=0.05, num_leaves=15, min_child_samples=10,
          subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0, verbose=-1,
          random_state=0)


def qmodel(alpha):
    return lgb.LGBMRegressor(objective="quantile", alpha=alpha, **QF)


def mk_point():
    return lgb.LGBMRegressor(**QF)


def to_pct(logv):
    return 10 ** np.asarray(logv) - 1.0


rows = []
gl = np.unique(groups)
for rep in range(3):
    folds = np.array_split(np.random.RandomState(rep).permutation(gl), 5)
    P = {k: {"lo": np.full(len(d), np.nan), "hi": np.full(len(d), np.nan)}
         for k in ("normal", "quantile", "split_conformal", "cqr")}
    for f in folds:
        te = np.isin(groups, f); tr = ~te
        # split the training locations into fit / calibration
        trl = np.unique(groups[tr])
        rng = np.random.RandomState(rep + 7)
        cal = rng.choice(trl, max(4, int(0.25 * len(trl))), replace=False)
        ci = np.isin(groups, cal)
        fi = tr & ~ci
        sc = StandardScaler().fit(X[fi])
        Xf, Xc, Xt = sc.transform(X[fi]), sc.transform(X[ci]), sc.transform(X[te])
        yf, yc = y[fi], y[ci]
        # 1 normal
        m = mk_point().fit(Xf, yf)
        sig = np.std(yc - m.predict(Xc), ddof=1)      # calibration residual, not in-sample
        z = 1.645
        P["normal"]["lo"][te] = m.predict(Xt) - z * sig
        P["normal"]["hi"][te] = m.predict(Xt) + z * sig
        # 2 quantile
        ql, qh = qmodel(ALPHA / 2), qmodel(1 - ALPHA / 2)
        ql.fit(Xf, yf); qh.fit(Xf, yf)
        P["quantile"]["lo"][te] = ql.predict(Xt)
        P["quantile"]["hi"][te] = qh.predict(Xt)
        # 3 split conformal on the point model
        e = np.abs(yc - m.predict(Xc))
        qconf = np.quantile(e, 1 - ALPHA, method="higher")
        P["split_conformal"]["lo"][te] = m.predict(Xt) - qconf
        P["split_conformal"]["hi"][te] = m.predict(Xt) + qconf
        # 4 CQR
        lo_c, hi_c = ql.predict(Xc), qh.predict(Xc)
        E = np.maximum(lo_c - yc, yc - hi_c)
        qc = np.quantile(E, 1 - ALPHA, method="higher")
        P["cqr"]["lo"][te] = ql.predict(Xt) - qc
        P["cqr"]["hi"][te] = qh.predict(Xt) + qc
    for k, v in P.items():
        ok = np.isfinite(v["lo"]) & np.isfinite(v["hi"])
        cover = float(np.mean((y[ok] >= v["lo"][ok]) & (y[ok] <= v["hi"][ok])))
        width = float(np.median(to_pct(v["hi"][ok]) - to_pct(v["lo"][ok])))
        # coverage in the two halves of the predicted range
        mid = 0.5 * (v["lo"][ok] + v["hi"][ok])
        fin = np.isfinite(mid)
        mid = mid[fin]
        lowm = mid < np.median(mid)
        cov_ok = ((y[ok] >= v["lo"][ok]) & (y[ok] <= v["hi"][ok]))[fin]
        cov_lo = float(np.mean(cov_ok[lowm]))
        cov_hi = float(np.mean(cov_ok[~lowm]))
        rows.append({"repeat": rep, "method": k, "coverage": cover,
                     "width_pp": width, "cov_low": cov_lo, "cov_high": cov_hi})

res = pd.DataFrame(rows)
agg = res.groupby("method").agg(coverage=("coverage", "mean"),
                                width=("width_pp", "median"),
                                cov_low=("cov_low", "mean"),
                                cov_high=("cov_high", "mean")).reset_index()
print("\nnominal coverage = 90 %")
print(agg.round(3).to_string(index=False))
agg.to_csv(os.path.join(TAB, "prediction_intervals.csv"), index=False)


def region_split(north, groups, frac=0.6):
    """Region hold-out by whole locations: locations are ordered by northing and the
    southern ones train until they hold `frac` of the samples; the rest are held out.
    Replaces a per-sample cut that split location N10_24 across both sides (2026-12-22)."""
    t = pd.DataFrame({"n": north, "g": groups}).groupby("g").n.agg(["median", "size"])
    t = t.sort_values(["median"], kind="mergesort")
    before = t["size"].cumsum() - t["size"]
    train_locs = t.index[before < frac * len(north)]
    return np.isin(groups, train_locs)

# ------------------------------------------------- extrapolation: region hold-out
print("\nregion hold-out (northern 40% predicted from southern 60%):")
tr = region_split(d.north.values, groups)
te = ~tr
trl = np.unique(groups[tr]); rng = np.random.RandomState(0)
cal = rng.choice(trl, 5, replace=False); ci = np.isin(groups, cal); fi = tr & ~ci
sc = StandardScaler().fit(X[fi])
m = mk_point().fit(sc.transform(X[fi]), y[fi])
ql, qh = qmodel(ALPHA / 2).fit(sc.transform(X[fi]), y[fi]), qmodel(1 - ALPHA / 2).fit(sc.transform(X[fi]), y[fi])
E = np.maximum(ql.predict(sc.transform(X[ci])) - y[ci], y[ci] - qh.predict(sc.transform(X[ci])))
qc = np.quantile(E, 1 - ALPHA, method="higher")
lo = ql.predict(sc.transform(X[te])) - qc; hi = qh.predict(sc.transform(X[te])) + qc
cov = float(np.mean((y[te] >= lo) & (y[te] <= hi)))
width = float(np.median(to_pct(hi) - to_pct(lo)))
print(f"  CQR coverage {cov:.2f} (nominal 0.90), median width {width:.1f} pp")
with open(os.path.join(TAB, "intervals_extra.json"), "w") as fh:
    json.dump({"region_holdout": {"coverage": cov, "width_pp": width,
                                  "n": int(te.sum())},
               "nominal": 1 - ALPHA}, fh, indent=2)
print("\nwrote tables/prediction_intervals.csv")
