"""Stage J: cross-site check of the sequence-decoding claim on two external datasets.

The Ontario and Netherlands datasets in the sister project contain lithology logs only
(x, y, z, class) -- there is no cone data, so the CPT model itself cannot be transferred.
What can be tested elsewhere is the one methodological claim that is not CPT-specific:
does decoding a depth profile with a class-transition prior beat independent
classification? Same protocol (grouped by borehole), two different geologies.
"""
import json
import os
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

RNG0 = 0
# the archive of a separate project, expected next to this repository
ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                    "boregsa", "data")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "analysis", "out", "tables")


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


def evaluate(name, xyz, cls, hole, nfold=5, nrep=2):
    classes = np.unique(cls)
    remap = {c: i for i, c in enumerate(classes)}
    y = np.array([remap[c] for c in cls])
    X = np.column_stack([xyz])
    holes = np.unique(hole)
    rows = []
    for rep in range(nrep):
        folds = np.array_split(np.random.RandomState(rep).permutation(holes), nfold)
        pi, ps, yy = [], [], []
        for f in folds:
            te = np.isin(hole, f); tr = ~te
            sc = StandardScaler().fit(X[tr])
            m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.06, num_leaves=15,
                                   min_child_samples=10, verbose=-1,
                                   random_state=0).fit(sc.transform(X[tr]), y[tr])
            p = m.predict_proba(sc.transform(X[te]))
            pi.append(p.argmax(1))
            cnt = np.ones((len(classes), len(classes))) * 2.0
            for h in holes[~np.isin(holes, f)]:
                s = y[(hole == h) & tr]
                for a, b in zip(s[:-1], s[1:]):
                    cnt[a, b] += 1
            trans = np.log(cnt / cnt.sum(axis=1, keepdims=True))
            seq = np.zeros(len(p), int)
            idx = np.where(te)[0]
            for h in f:
                sel = hole[idx] == h
                if sel.sum() < 2:
                    seq[sel] = p[sel].argmax(1)
                    continue
                order = np.argsort(xyz[idx][sel][:, 2])
                lp = np.log(np.clip(p[sel], 1e-6, None))
                seq[np.where(sel)[0][order]] = viterbi(lp[order], trans)
            ps.append(seq)
            yy.append(y[te])
        yy = np.concatenate(yy)
        for nm, p in (("independent", np.concatenate(pi)), ("viterbi", np.concatenate(ps))):
            rows.append({"site": name, "repeat": rep, "model": nm,
                         "acc": accuracy_score(yy, p),
                         "bal": balanced_accuracy_score(yy, p),
                         "f1": f1_score(yy, p, average="macro")})
    return pd.DataFrame(rows)


res = []
for name, npz in (("Ontario", "ontario_site.npz"), ("Netherlands", "nl_site.npz")):
    d = np.load(os.path.join(ROOT, npz), allow_pickle=True)
    xyz = np.column_stack([d["x"], d["y"], d["z"]])
    r = evaluate(name, xyz, d["cls"], d["hole"])
    res.append(r)
    print(f"{name}: {len(d['cls'])} cells, {len(np.unique(d['hole']))} boreholes, "
          f"{len(np.unique(d['cls']))} classes")
    print(r.groupby("model")[["acc", "bal", "f1"]].mean().round(3).to_string())

allres = pd.concat(res)
allres.to_csv(os.path.join(OUT, "transfer_sequence.csv"), index=False)
print("\nwrote tables/transfer_sequence.csv")
