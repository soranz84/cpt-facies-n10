"""Stage M: multi-task learning on the grading targets (outlook item 3).

Targets measured on the same samples: fines content (455), D60 (455), Cu (381).
Question: does a shared representation beat three independent models?
Compared under identical grouped CV by location:
  single-task LightGBM  |  multi-task MLP (shared trunk, 3 heads, masked loss)
  chained LightGBM (fines -> D60 -> Cu)  |  reverse chain
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import lightgbm as lgb
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
torch.manual_seed(0)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")
N_REPEAT = 3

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

lab = pd.read_parquet(os.path.join(OUT, "lab_cpt.parquet"))
d = lab[lab.fines.notna() & lab.D60.notna()].copy()
d["loca"] = d["site"]
d["zr"] = d["z_cpt"].round(2)
d = d.drop(columns=[c for c in CTX + ["fac"] if c in d.columns], errors="ignore")
d = d.merge(feat[["loca", "zr"] + CTX + ["fac"]], on=["loca", "zr"], how="left")
d[CTX] = d[CTX].fillna(d[CTX].median())
X = np.column_stack([
    np.log10(d.Qtn.clip(lower=0.5)), d.Fr, d.Ic,
    np.log10(np.abs(d.Bq).clip(lower=1e-4)), d.z,
    np.log10((8.75 * d.z).clip(lower=1)), d.fac.astype(float), d[CTX].values])
X = np.where(np.isfinite(X), X, np.nanmedian(X, axis=0))
Y = np.column_stack([np.log10(d.fines.values + 1.0),
                     np.log10(d.D60.clip(lower=1e-3).values),
                     np.log10(d.Cu.clip(lower=1.0).values)])
mask = np.isfinite(Y)
Y0 = np.where(mask, Y, 0.0)
groups = d.loca.values
print("samples:", len(d), " locations:", d.loca.nunique(),
      " per-target counts:", mask.sum(0).tolist())


def folds_for(rep):
    """A different group shuffle per repeat, so every model sees the same spread."""
    gu = np.unique(groups)
    folds = np.array_split(np.random.RandomState(rep).permutation(gu), 5)
    return [(np.where(~np.isin(groups, f))[0], np.where(np.isin(groups, f))[0])
            for f in folds]


def mk_lgbm():
    return lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=15,
                             min_child_samples=10, subsample=0.9,
                             colsample_bytree=0.9, reg_lambda=1.0, verbose=-1,
                             random_state=0)


class MTL(nn.Module):
    def __init__(self, nin, nh=64, nout=3, drop=0.15):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(nin, nh), nn.ReLU(), nn.Dropout(drop),
                                   nn.Linear(nh, nh), nn.ReLU())
        self.heads = nn.ModuleList([nn.Linear(nh, 1) for _ in range(nout)])

    def forward(self, x):
        h = self.trunk(x)
        return torch.cat([hd(h) for hd in self.heads], dim=1)


def run_single(tr, te, sc):
    preds = np.full((len(te), 3), np.nan)
    for k in range(3):
        m = mask[tr, k]
        if m.sum() < 20:
            continue
        mdl = mk_lgbm().fit(sc.transform(X[tr][m]), Y[tr][m, k])
        preds[:, k] = mdl.predict(sc.transform(X[te]))
    return preds


def run_chain(tr, te, sc, order=(0, 1, 2)):
    preds = np.full((len(te), 3), np.nan)
    Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
    for k in order:
        m = mask[tr, k]
        mdl = mk_lgbm().fit(Xtr[m], Y[tr][m, k])
        p = mdl.predict(Xte)
        preds[:, k] = p
        # feed the prediction forward as an extra feature
        Xtr = np.column_stack([Xtr, np.where(mask[tr, k], Y[tr][:, k], p.mean())])
        Xte = np.column_stack([Xte, p])
    return preds


def run_mtl(tr, te, sc, seed=0, epochs=600):
    torch.manual_seed(seed)
    mu = np.nanmean(np.where(mask[tr], Y[tr], np.nan), axis=0)
    sd = np.nanstd(np.where(mask[tr], Y[tr], np.nan), axis=0)
    Yz = np.where(mask, (Y - mu) / sd, 0.0)
    m = MTL(X.shape[1])
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-3)
    Xt = torch.tensor(sc.transform(X[tr]), dtype=torch.float32)
    Yt = torch.tensor(Yz[tr], dtype=torch.float32)
    Mt = torch.tensor(mask[tr], dtype=torch.float32)
    best, best_state, patience = 1e9, None, 0
    for ep in range(epochs):
        m.train(); opt.zero_grad()
        out = m(Xt)
        loss = (((out - Yt) ** 2) * Mt).sum() / Mt.sum().clamp(min=1)
        loss.backward(); opt.step()
        if ep % 20 == 19:
            v = loss.item()
            if v < best - 1e-5:
                best, best_state, patience = v, {k: t.clone() for k, t in
                                                 m.state_dict().items()}, 0
            else:
                patience += 1
                if patience > 6:
                    break
    if best_state:
        m.load_state_dict(best_state)
    m.eval()
    with torch.no_grad():
        out = m(torch.tensor(sc.transform(X[te]), dtype=torch.float32)).numpy()
    return out * sd + mu


res = {"single": [], "multi": [], "chain": [], "chain_rev": []}
for rep in range(N_REPEAT):
    P = {k: np.full((len(d), 3), np.nan) for k in res}
    for tr, te in folds_for(rep):
        sc = StandardScaler().fit(X[tr])
        for k, fn in (("single", run_single), ("chain", run_chain),
                      ("chain_rev", lambda a, b, s: run_chain(a, b, s, (2, 1, 0)))):
            P[k][te] = fn(tr, te, sc)
        P["multi"][te] = run_mtl(tr, te, sc, seed=rep)
    for k in res:
        res[k].append([r2_score(Y[mask[:, j], j], P[k][mask[:, j], j]) for j in range(3)])

names = ["fines", "D60", "Cu"]
for k, v in res.items():
    a = np.array(v)
    print(f"  {k:10} " + "  ".join(f"{n}: {a[:, j].mean():.3f} (reps " +
          ", ".join(f"{x:.3f}" for x in a[:, j]) + ")" for j, n in enumerate(names)))
rows = []
for k, v in res.items():
    v = np.array(v)
    rows.append({"model": k, **{f"r2_{n}": float(v[:, j].mean()) for j, n in enumerate(names)},
                 **{f"sd_{n}": float(v[:, j].std()) for j, n in enumerate(names)}})
tab = pd.DataFrame(rows)
print("\n" + tab.round(3).to_string(index=False))
tab.to_csv(os.path.join(TAB, "multitask.csv"), index=False)
print("\nwrote tables/multitask.csv")
