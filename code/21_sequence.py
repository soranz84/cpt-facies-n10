"""Stage I: does sequence decoding help the described lithology?

Stage F classified every 10 cm interval independently (macro F1 = 0.48). Here the
same per-interval probabilities are decoded as a depth sequence with Viterbi and a
class-transition matrix estimated from the training logs --- the cheapest possible
sequence model, and a clean isolation of the sequence effect.
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")
CLASSES = ["fine sand", "medium sand", "coarse sand", "silt", "clay"]
N_FOLD, N_REPEAT = 5, 3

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

parts = []
for _, r in geo[geo.lith.isin(CLASSES)].iterrows():
    d = feat[(feat.loca == r.loca) & (feat.z >= r.top) & (feat.z < r.bot)]
    if len(d) < 5:
        continue
    d = d.iloc[::5].copy()
    d["lith"] = r.lith
    parts.append(d)
d3 = pd.concat(parts, ignore_index=True).sort_values(["loca", "z"])
y = np.array([CLASSES.index(v) for v in d3.lith])
X = np.column_stack([
    np.log10(d3.Qtn.clip(lower=0.5)), d3.Fr, d3.Ic,
    np.log10(np.abs(d3.Bq).clip(lower=1e-4)), d3.z, d3.Qtn_grad.fillna(0),
    d3.Qtn_sd5.fillna(d3.Qtn_sd5.median()), d3.Qtn_m1.fillna(d3.Qtn),
    d3.Ic_m1.fillna(d3.Ic), d3.Qtn_m5.fillna(d3.Qtn), d3.Ic_m5.fillna(d3.Ic)])
X = np.where(np.isfinite(X), X, np.nanmedian(X, axis=0))
locs = d3.loca.values
print("intervals:", len(d3), " locations:", d3.loca.nunique(),
      " classes:", np.bincount(y, minlength=5).tolist())


def viterbi(logp, trans):
    T, C = logp.shape
    dp = logp[0].copy(); bp = np.zeros((T, C), int)
    for t in range(1, T):
        cand = dp[:, None] + trans
        bp[t] = np.argmax(cand, axis=0)
        dp = cand[bp[t], np.arange(C)] + logp[t]
    path = np.zeros(T, int); path[-1] = int(np.argmax(dp))
    for t in range(T - 2, -1, -1):
        path[t] = bp[t + 1, path[t + 1]]
    return path


def mk():
    return lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=15,
                              min_child_samples=10, subsample=0.9,
                              colsample_bytree=0.9, reg_lambda=1.0, verbose=-1,
                              random_state=0)


rows = []
gl = np.unique(locs)
for rep in range(N_REPEAT):
    folds = np.array_split(np.random.RandomState(rep).permutation(gl), N_FOLD)
    pred_ind, pred_seq = [], []
    for f in folds:
        te = np.isin(locs, f); tr = ~te
        sc = StandardScaler().fit(X[tr])
        m = mk().fit(sc.transform(X[tr]), y[tr])
        p = m.predict_proba(sc.transform(X[te]))
        pred_ind.append(p.argmax(1))
        # decode per location
        idx = np.where(te)[0]
        cnt = np.ones((5, 5)) * 2.0
        for l in gl[~np.isin(gl, f)]:
            yy = y[(locs == l) & tr]
            for a, b in zip(yy[:-1], yy[1:]):
                cnt[a, b] += 1
        trans = np.log(cnt / cnt.sum(axis=1, keepdims=True))
        seq = np.zeros(len(idx), int)
        for l in f:
            sel = locs[idx] == l
            if sel.sum() == 0:
                continue
            lp = np.log(np.clip(p[sel], 1e-6, None))
            order = np.argsort(d3.z.values[idx][sel])
            seq[np.where(sel)[0][order]] = viterbi(lp[order], trans)
        pred_seq.append(seq)
    pi = np.concatenate(pred_ind); ps = np.concatenate(pred_seq)
    yy = np.concatenate([y[np.isin(locs, f)] for f in folds])
    for name, p in (("independent intervals", pi), ("Viterbi decoding", ps)):
        rows.append({"repeat": rep, "model": name,
                     "acc": accuracy_score(yy, p),
                     "bal_acc": balanced_accuracy_score(yy, p),
                     "f1": f1_score(yy, p, average="macro")})

res = pd.DataFrame(rows)
agg = res.groupby("model").agg(f1=("f1", "mean"), f1_sd=("f1", "std"),
                               acc=("acc", "mean"), bal=("bal_acc", "mean")).reset_index()
print("\n" + agg.round(3).to_string(index=False))
agg.to_csv(os.path.join(TAB, "sequence_lithology.csv"), index=False)
print("\nstage-F reference (LightGBM, identical feature set): macro F1 = 0.480")
