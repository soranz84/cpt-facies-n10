"""Stage L: end-to-end sequence model for the described lithology (outlook item 2).

A 1-D dilated convolutional network over the CPT profile, trained on contiguous depth
sequences instead of independent 10 cm intervals. Compared with the tabular interval
classifier of stage F and with Viterbi decoding of its probabilities (stage I).
Grouped cross-validation by location, repeated splits.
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
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
torch.manual_seed(0)
np.random.seed(0)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")
CLASSES = ["fine sand", "medium sand", "coarse sand", "silt", "clay"]
N_FOLD, N_REPEAT, EPOCHS = 5, 3, 200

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

seqs = {}
for loc, g in feat.groupby("loca"):
    layers = geo[(geo.loca == loc) & geo.lith.isin(CLASSES)]
    if layers.empty:
        continue
    d = g.sort_values("z").iloc[::5].copy()
    cls = np.full(len(d), -1)
    for _, r in layers.iterrows():
        cls[(d.z.values >= r.top) & (d.z.values < r.bot)] = CLASSES.index(r.lith)
    keep = cls >= 0
    if keep.sum() < 40:
        continue
    X = np.column_stack([
        np.log10(d.Qtn.clip(lower=0.5)), d.Fr, d.Ic,
        np.log10(np.abs(d.Bq).clip(lower=1e-4)), d.z, np.log10((8.75 * d.z).clip(lower=1)),
        d.Qtn_grad.fillna(0), d.Qtn_sd5.fillna(d.Qtn_sd5.median()),
        d.Qtn_m1.fillna(d.Qtn), d.Ic_m1.fillna(d.Ic),
        d.Qtn_m5.fillna(d.Qtn), d.Ic_m5.fillna(d.Ic)])[keep]
    seqs[loc] = {"X": X, "y": cls[keep].astype(int)}
# median-impute the feature matrix (the tabular model tolerates NaN, a conv does not)
_allX = np.vstack([s_["X"] for s_ in seqs.values()])
_med = np.nanmedian(_allX, axis=0)
for k in seqs:
    X = seqs[k]["X"]
    seqs[k]["X"] = np.where(np.isfinite(X), X, _med)

locs = sorted(seqs)
print("locations:", len(locs), " intervals:", sum(len(s["y"]) for s in seqs.values()))
print("class counts:", np.bincount(np.concatenate([s["y"] for s in seqs.values()]),
                                   minlength=5).tolist())
NF = next(iter(seqs.values()))["X"].shape[1]


class SeqCNN(nn.Module):
    """Dilated 1-D convolutions along depth: receptive field +-15 intervals (+-1.5 m)."""

    def __init__(self, nin, nclass=5, ch=96, drop=0.10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(nin, ch, 5, padding=2), nn.ReLU(), nn.Dropout(drop),
            nn.Conv1d(ch, ch, 5, padding=4, dilation=2), nn.ReLU(), nn.Dropout(drop),
            nn.Conv1d(ch, ch, 5, padding=8, dilation=4), nn.ReLU(), nn.Dropout(drop),
            nn.Conv1d(ch, ch, 5, padding=16, dilation=8), nn.ReLU(),
            nn.Conv1d(ch, nclass, 1))

    def forward(self, x):                       # [B, T, F]
        return self.net(x.transpose(1, 2)).transpose(1, 2)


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


def train_cnn(tr_locs, scaler, seed=0, epochs=EPOCHS):
    torch.manual_seed(seed)
    cnt = np.bincount(np.concatenate([seqs[l]["y"] for l in tr_locs]), minlength=5)
    w = torch.tensor((cnt.sum() / (5 * np.maximum(cnt, 1))) ** 0.5, dtype=torch.float32)
    m = SeqCNN(NF)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    # inner split by location for early stopping
    rng = np.random.RandomState(seed)
    inner = rng.permutation(tr_locs)
    n_val = max(2, len(tr_locs) // 5)
    val_l, fit_l = list(inner[:n_val]), list(inner[n_val:])
    Xfit = [torch.tensor(scaler.transform(seqs[l]["X"]), dtype=torch.float32)
            for l in fit_l]
    yfit = [torch.tensor(seqs[l]["y"], dtype=torch.long) for l in fit_l]
    best, best_state, patience = -1, None, 0
    for ep in range(epochs):
        m.train()
        opt.zero_grad()
        loss = 0.0
        for x, yy in zip(Xfit, yfit):
            loss = loss + F.cross_entropy(m(x[None])[0], yy, weight=w)
        (loss / len(Xfit)).backward()
        opt.step(); sched.step()
        if ep % 5 == 4:
            m.eval()
            yt, pp = [], []
            with torch.no_grad():
                for l in val_l:
                    p = m(torch.tensor(scaler.transform(seqs[l]["X"]),
                                       dtype=torch.float32)[None])[0]
                    pp.append(p.argmax(1).numpy()); yt.append(seqs[l]["y"])
            f1 = f1_score(np.concatenate(yt), np.concatenate(pp), average="macro")
            if f1 > best + 1e-4:
                best, patience = f1, 0
                best_state = {k: v.clone() for k, v in m.state_dict().items()}
            else:
                patience += 1
                if patience >= 6:
                    break
    if best_state:
        m.load_state_dict(best_state)
    m.eval()
    return m


def mk_lgbm():
    return lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=15,
                              min_child_samples=10, subsample=0.9,
                              colsample_bytree=0.9, reg_lambda=1.0, verbose=-1,
                              random_state=0)


rows = []
for rep in range(N_REPEAT):
    folds = np.array_split(np.random.RandomState(rep).permutation(locs), N_FOLD)
    P = {"tabular": [], "tabular+viterbi": [], "cnn": [], "cnn+viterbi": []}
    Y = []
    for f in folds:
        te = list(f); tr = [l for l in locs if l not in te]
        # tabular baseline on the same arrays
        sc = StandardScaler().fit(np.vstack([seqs[l]["X"] for l in tr]))
        Xtr = sc.transform(np.vstack([seqs[l]["X"] for l in tr]))
        ytr = np.concatenate([seqs[l]["y"] for l in tr])
        clf = mk_lgbm().fit(Xtr, ytr)
        cnt = np.ones((5, 5)) * 2.0
        for l in tr:
            y = seqs[l]["y"]
            for a, b in zip(y[:-1], y[1:]):
                cnt[a, b] += 1
        trans = np.log(cnt / cnt.sum(axis=1, keepdims=True))
        m = train_cnn(tr, sc, seed=rep)
        with torch.no_grad():
            for l in te:
                ptab = clf.predict_proba(sc.transform(seqs[l]["X"]))
                P["tabular"].append(ptab.argmax(1))
                P["tabular+viterbi"].append(viterbi(np.log(np.clip(ptab, 1e-6, None)), trans))
                pcnn = F.log_softmax(
                    m(torch.tensor(sc.transform(seqs[l]["X"]),
                                   dtype=torch.float32)[None])[0], dim=1).numpy()
                P["cnn"].append(pcnn.argmax(1))
                P["cnn+viterbi"].append(viterbi(pcnn, trans))
                Y.append(seqs[l]["y"])
    y = np.concatenate(Y)
    for k, v in P.items():
        p = np.concatenate(v)
        rows.append({"repeat": rep, "model": k,
                     "f1": f1_score(y, p, average="macro"),
                     "acc": accuracy_score(y, p),
                     "bal": balanced_accuracy_score(y, p)})
    print(f"  repeat {rep}: " + "  ".join(
        f"{k}={rows[-len(P)+i]['f1']:.3f}" for i, k in enumerate(P)), flush=True)

res = pd.DataFrame(rows)
agg = res.groupby("model").agg(f1=("f1", "mean"), f1_sd=("f1", "std"),
                               acc=("acc", "mean"), bal=("bal", "mean")).reset_index()
print("\n" + agg.round(3).to_string(index=False))
agg.to_csv(os.path.join(TAB, "sequence_cnn.csv"), index=False)
print("\nstage F reference (tabular, independent): macro F1 0.480")
