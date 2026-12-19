"""Fill the empty G0 cells in the benchmark: TabPFN and the two graph networks."""
import os, sys, warnings
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore"); torch.manual_seed(0)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out"); TAB = os.path.join(OUT, "tables")
K_NN, N_FOLD, N_REPEAT = 6, 5, 1

sites = pd.read_csv(os.path.join(OUT, "cpt_sites.csv")).set_index("site")
feat = pd.read_parquet(os.path.join(OUT, "features.parquet"))
feat["loca"] = feat.site.str.replace(r"_(CPT|SAM)$", "", regex=True)
xy = sites.assign(loca=sites.index.str.replace(r"_(CPT|SAM)$", "", regex=True))
xy = xy.groupby("loca")[["east", "north"]].median()
feat["zr"] = feat.z.round(2); feat["fac"] = feat.facies.astype(float)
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

ps = pd.read_parquet(os.path.join(OUT, "ps_cpt.parquet")).dropna(subset=["G0", "Qtn"]).copy()
ps["zr"] = ps.z.round(2)
ps = ps.drop(columns=[c for c in CTX + ["fac"] if c in ps.columns], errors="ignore")
ps = ps.merge(_ctx, on=["loca", "zr"], how="left")
ps[CTX] = ps[CTX].fillna(ps[CTX].median())
ps = ps.join(xy, on="loca").dropna(subset=["east", "north"]).reset_index(drop=True)
ps["sv"] = 8.75 * ps.z.clip(lower=0.1)
X = np.column_stack([np.log10(ps.Qtn.clip(lower=.5)), ps.Fr, ps.Ic,
                     np.log10(np.abs(ps.Bq).clip(lower=1e-4)), ps.z,
                     np.log10(ps.sv.clip(lower=1)), ps.fac.astype(float), ps[CTX].values])
X = np.where(np.isfinite(X), X, np.nanmedian(X, axis=0))
y = np.log10(ps.G0.values); groups = ps.loca.values
co = np.column_stack([ps.east.values / 1000.0, ps.north.values / 1000.0, ps.z.values / 30.0])
print("nodes:", len(ps), "locations:", ps.loca.nunique(), "features:", X.shape[1])

class GCN(nn.Module):
    def __init__(s, nin, nh=48, do=0.15):
        super().__init__(); s.l1 = nn.Linear(nin, nh); s.l2 = nn.Linear(nh, nh)
        s.o = nn.Linear(nh, 1); s.do = nn.Dropout(do)
    def forward(s, x, A):
        h = F.relu(A @ s.l1(x)); h = s.do(h); h = F.relu(A @ s.l2(h))
        return (A @ s.o(h)).squeeze(-1)

class GAT(nn.Module):
    def __init__(s, nin, nh=48, do=0.15):
        super().__init__(); s.l1 = nn.Linear(nin, nh); s.l2 = nn.Linear(nh, nh)
        s.a1 = nn.Linear(2*nh, 1); s.a2 = nn.Linear(2*nh, 1); s.o = nn.Linear(nh, 1); s.do = nn.Dropout(do)
    def layer(s, h, A, att):
        n = h.shape[0]; hb = h.unsqueeze(0).expand(n, n, -1)
        e = F.leaky_relu(att(torch.cat([hb, hb.transpose(0, 1)], -1)).squeeze(-1), .2)
        e = e.masked_fill(A <= 0, float("-inf"))
        return torch.softmax(e, 1) @ h
    def forward(s, x, A):
        h = F.relu(s.layer(s.l1(x), A, s.a1)); h = s.do(h)
        h = F.relu(s.layer(s.l2(h), A, s.a2))
        return s.o(h).squeeze(-1)

def graph(te_mask):
    n = len(te_mask); A = np.zeros((n, n), np.float32)
    tr = np.where(~te_mask)[0]; te = np.where(te_mask)[0]
    dtr = np.linalg.norm(co[tr][:, None, :] - co[tr][None, :, :], axis=-1); np.fill_diagonal(dtr, np.inf)
    for i, gi in enumerate(tr):
        A[gi, tr[np.argsort(dtr[i])[:K_NN]]] = 1.0
    dte = np.linalg.norm(co[te][:, None, :] - co[tr][None, :, :], axis=-1)
    for i, gi in enumerate(te):
        A[gi, tr[np.argsort(dte[i])[:K_NN]]] = 1.0
    A = A + np.eye(n, dtype=np.float32)
    return torch.tensor(A / A.sum(1, keepdims=True)), tr

def train_gnn(cls, Xs, te_mask, seed=0, epochs=150):
    torch.manual_seed(seed)
    A, tr = graph(te_mask)
    Xt = torch.tensor(Xs, dtype=torch.float32); yt = torch.tensor(y, dtype=torch.float32)
    rng = np.random.RandomState(seed); perm = rng.permutation(tr)
    nv = max(int(.2*len(perm)), 10); val = torch.tensor(perm[:nv]); fit = torch.tensor(perm[nv:])
    m = cls(Xt.shape[1]); opt = torch.optim.Adam(m.parameters(), lr=5e-3, weight_decay=1e-2)
    best, state, pat = 1e9, None, 0
    for ep in range(epochs):
        m.train(); opt.zero_grad()
        loss = F.mse_loss(m(Xt, A)[fit], yt[fit]); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad(): v = F.mse_loss(m(Xt, A)[val], yt[val]).item()
        if v < best - 1e-5: best, state, pat = v, {k:t.clone() for k,t in m.state_dict().items()}, 0
        else:
            pat += 1
            if pat > 50: break
    if state: m.load_state_dict(state)
    m.eval()
    with torch.no_grad(): p = m(Xt, A).numpy()
    return p[np.asarray(te_mask)]

def folds(rep):
    return np.array_split(np.random.RandomState(rep).permutation(np.unique(groups)), N_FOLD)

res = {k: [] for k in ("TabPFN", "GCN", "GAT")}
for rep in range(N_REPEAT):
    pred = {k: np.full(len(y), np.nan) for k in res}
    for f in folds(rep):
        te = np.isin(groups, f); tr = ~te
        sc = StandardScaler().fit(X[tr]); Xs = sc.transform(X)
        from tabpfn import TabPFNRegressor
        import time as _t; _t0=_t.time()
        tp = TabPFNRegressor(device="cpu", random_state=rep, n_estimators=2).fit(Xs[tr], y[tr])
        print("   tabpfn fold fit %.0f s" % (_t.time()-_t0), flush=True)
        pred["TabPFN"][te] = tp.predict(Xs[te])
        for nm, cls in (("GCN", GCN), ("GAT", GAT)):
            acc = [train_gnn(cls, Xs, te, seed=s) for s in range(2)]
            pred[nm][te] = np.mean(acc, axis=0)
    for k in res:
        m = np.isfinite(pred[k]); res[k].append(r2_score(y[m], pred[k][m]))
    print("repeat", rep, {k: round(v[-1], 3) for k, v in res.items()}, flush=True)

rows = [{"model": k, "r2": float(np.mean(v)), "r2_sd": float(np.std(v))} for k, v in res.items()]
pd.DataFrame(rows).to_csv(os.path.join(TAB, "g0_extra_models.csv"), index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False))
