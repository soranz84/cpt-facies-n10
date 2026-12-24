"""Graph neural network (GCN and GAT) for the fines-content target.

Nodes  : the 455 grading samples
Edges  : k nearest neighbours in (x, y, z) space
Folds  : grouped by location; test nodes receive edges only to training nodes,
         so a held-out sounding must be predicted from its neighbours.
"""
import os
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
torch.manual_seed(0)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")
K_NN, N_FOLD, N_REPEAT = 6, 5, 4

sites = pd.read_csv(os.path.join(OUT, "cpt_sites.csv")).set_index("site")
feat = pd.read_parquet(os.path.join(OUT, "features.parquet"))
feat["loca"] = feat.site.str.replace(r"_(CPT|SAM)$", "", regex=True)
xy = sites.assign(loca=sites.index.str.replace(r"_(CPT|SAM)$", "", regex=True))
xy = xy.groupby("loca")[["east", "north"]].median()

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
_ctx = feat[["loca", "zr"] + CTX + ["fac"]]

lab = pd.read_parquet(os.path.join(OUT, "lab_cpt.parquet"))
d = lab[lab.fines.notna() & lab.Qtn.notna()].copy()
d["loca"] = d["site"]
d["zr"] = d["z_cpt"].round(2)
d = d.drop(columns=[c for c in CTX + ["fac"] if c in d.columns], errors="ignore")
d = d.merge(_ctx, on=["loca", "zr"], how="left")
d[CTX] = d[CTX].fillna(d[CTX].median())
d["sv"] = 8.75 * d.z.clip(lower=0.1)
d = d.join(xy, on="loca").dropna(subset=["east", "north"]).reset_index(drop=True)

X = np.column_stack([
    np.log10(d.Qtn.clip(lower=0.5)), d.Fr, d.Ic,
    np.log10(np.abs(d.Bq).clip(lower=1e-4)), d.z, np.log10(d.sv.clip(lower=1)),
    d.fac.astype(float), d[CTX].values])
y = np.log10(d.fines.values + 1.0)
groups = d.loca.values
co = np.column_stack([d.east.values / 1000.0, d.north.values / 1000.0, d.z.values / 30.0])
print("nodes:", len(d), "features:", X.shape[1], "locations:", d.loca.nunique())


class GCN(nn.Module):
    def __init__(self, nin, nh=48, dropout=0.15):
        super().__init__()
        self.l1 = nn.Linear(nin, nh)
        self.l2 = nn.Linear(nh, nh)
        self.out = nn.Linear(nh, 1)
        self.do = nn.Dropout(dropout)

    def forward(self, x, A):
        h = F.relu(A @ self.l1(x))
        h = self.do(h)
        h = F.relu(A @ self.l2(h))
        return (A @ self.out(h)).squeeze(-1)


class GAT(nn.Module):
    """Single-head graph attention over the same neighbourhoods."""

    def __init__(self, nin, nh=48, dropout=0.15):
        super().__init__()
        self.l1 = nn.Linear(nin, nh)
        self.l2 = nn.Linear(nh, nh)
        self.att1 = nn.Linear(2 * nh, 1)
        self.att2 = nn.Linear(2 * nh, 1)
        self.out = nn.Linear(nh, 1)
        self.do = nn.Dropout(dropout)

    def layer(self, h, adj, att):
        n = h.shape[0]
        hb = h.unsqueeze(0).expand(n, n, -1)
        e = F.leaky_relu(att(torch.cat([hb, hb.transpose(0, 1)], dim=-1)).squeeze(-1), 0.2)
        e = e.masked_fill(adj <= 0, float("-inf"))
        a = torch.softmax(e, dim=1)
        return a @ h

    def forward(self, x, A):
        h = F.relu(self.layer(self.l1(x), A, self.att1))
        h = self.do(h)
        h = F.relu(self.layer(self.l2(h), A, self.att2))
        return self.out(h).squeeze(-1)


def build_graph(te_mask, k=K_NN):
    """Test nodes connect only to training nodes; training nodes to each other."""
    n = len(te_mask)
    A = np.zeros((n, n), dtype=np.float32)
    tr = np.where(~te_mask)[0]
    te = np.where(te_mask)[0]
    dtr = np.linalg.norm(co[tr][:, None, :] - co[tr][None, :, :], axis=-1)
    np.fill_diagonal(dtr, np.inf)
    for i, gi in enumerate(tr):
        nn_idx = tr[np.argsort(dtr[i])[:k]]
        A[gi, nn_idx] = 1.0
    dte = np.linalg.norm(co[te][:, None, :] - co[tr][None, :, :], axis=-1)
    for i, gi in enumerate(te):
        nn_idx = tr[np.argsort(dte[i])[:k]]
        A[gi, nn_idx] = 1.0
    A = A + np.eye(n, dtype=np.float32)
    deg = A.sum(1, keepdims=True)
    return torch.tensor(A / deg, dtype=torch.float32), torch.tensor(te_mask)


def train_eval(model_cls, Xtr_s, yfull, te_mask, seed=0, epochs=350):
    """Train on the training nodes, early-stopping on a held-out group, predict test nodes."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    A, _ = build_graph(te_mask)
    Xt = torch.tensor(Xtr_s, dtype=torch.float32)
    yt = torch.tensor(yfull, dtype=torch.float32)
    tr_all = np.where(~np.asarray(te_mask))[0]
    # inner split by node index (groups are contiguous after sort, so shuffle)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(tr_all)
    n_val = max(int(0.2 * len(perm)), 10)
    val_idx = torch.tensor(perm[:n_val])
    tr_idx = torch.tensor(perm[n_val:])
    m = model_cls(Xt.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=5e-3, weight_decay=1e-2)
    best, best_state, patience = 1e9, None, 0
    for ep in range(epochs):
        m.train(); opt.zero_grad()
        loss = F.mse_loss(m(Xt, A)[tr_idx], yt[tr_idx])
        loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            v = F.mse_loss(m(Xt, A)[val_idx], yt[val_idx]).item()
        if v < best - 1e-5:
            best, best_state, patience = v, {k: t.clone() for k, t in m.state_dict().items()}, 0
        else:
            patience += 1
            if patience > 60:
                break
    if best_state:
        m.load_state_dict(best_state)
    m.eval()
    with torch.no_grad():
        pred = m(Xt, A).numpy()
    return pred[np.asarray(te_mask)]


results = []
for rep in range(N_REPEAT):
    folds = np.array_split(np.random.RandomState(rep).permutation(np.unique(groups)), N_FOLD)
    preds = {k: np.full(len(d), np.nan) for k in ("GCN", "GAT")}
    for f in folds:
        te_mask = d.loca.isin(f).values
        med = np.nanmedian(X[~te_mask], axis=0)
        Xf = np.where(np.isfinite(X), X, med)
        sc = StandardScaler().fit(Xf[~te_mask])
        Xs = np.column_stack([sc.transform(Xf), co])
        for name, cls in (("GCN", GCN), ("GAT", GAT)):
            acc = []
            for seed in range(3):
                acc.append(train_eval(cls, Xs, y, te_mask, seed=seed))
            preds[name][te_mask] = np.mean(acc, axis=0)
    for name, p in preds.items():
        m = np.isfinite(p)
        results.append({"repeat": rep, "model": name,
                        "r2": r2_score(y[m], p[m]),
                        "mae": float(np.mean(np.abs(y[m] - p[m]))),
                        # fines in %, target is log10(FC+1)
                        "mae_phys": float(np.mean(np.abs(10.0 ** y[m] - 10.0 ** p[m])))})

res = pd.DataFrame(results)
agg = res.groupby("model").agg(r2=("r2", "mean"), r2_sd=("r2", "std"),
                               mae=("mae", "mean"),
                               mae_phys=("mae_phys", "mean")).reset_index()
print(agg.round(3).to_string(index=False))
agg.to_csv(os.path.join(TAB, "gnn_benchmark.csv"), index=False)

# reference: LightGBM on the same folds
import lightgbm as lgb
for rep in range(N_REPEAT):
    folds = np.array_split(np.random.RandomState(rep).permutation(np.unique(groups)), N_FOLD)
    pred = np.full(len(d), np.nan)
    for f in folds:
        te_mask = d.loca.isin(f).values
        med = np.nanmedian(X[~te_mask], axis=0)
        Xf = np.where(np.isfinite(X), X, med)
        sc = StandardScaler().fit(Xf[~te_mask])
        m = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=15,
                              min_child_samples=10, subsample=0.9,
                              colsample_bytree=0.9, reg_lambda=1.0, verbose=-1,
                              random_state=0)
        m.fit(sc.transform(Xf[~te_mask]), y[~te_mask])
        pred[te_mask] = m.predict(sc.transform(Xf[te_mask]))
    mk = np.isfinite(pred)
    print(f"  LightGBM ref rep{rep}: R2={r2_score(y[mk], pred[mk]):.3f}")
