"""Do the mechanical classes order the friction angle beyond depth?

    python analysis/60_phi_depth_check.py
-> analysis/out/tables/phi_depth_check.json

The class means are added to a cubic depth trend. The gain in R2 is compared
with permutations of the class labels (all tests; within soundings) and is
repeated on held-out locations.
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")

d = pd.read_parquet(os.path.join(OUT, "mech_cpt.parquet"))
d = d[d.phi_all.notna() & d.facies.notna() & d.Qtn.notna()].reset_index(drop=True)
y, z = d.phi_all.values, d.z.values / 50
fac = d.facies.astype(int).values
loc = d.site.astype(str).values
D = np.column_stack([z ** k for k in range(4)])
C = lambda f: np.column_stack([D] + [(f == k).astype(float) for k in range(2, 7)])
sst = ((y - y.mean()) ** 2).sum()


def r2(X):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return 1 - ((y - X @ b) ** 2).sum() / sst


def r2_cv(X):
    p = np.empty(len(y))
    for s in np.unique(loc):
        t = loc == s
        b, *_ = np.linalg.lstsq(X[~t], y[~t], rcond=None)
        p[t] = X[t] @ b
    return 1 - ((y - p) ** 2).sum() / sst


base, gain = r2(D), r2(C(fac)) - r2(D)
rng = np.random.default_rng(0)
N = 5000
free = np.array([r2(C(rng.permutation(fac))) - base for _ in range(N)])
idx = [np.flatnonzero(loc == s) for s in np.unique(loc)]


def within():
    f = fac.copy()
    for i in idx:
        f[i] = rng.permutation(f[i])
    return f


wit = np.array([r2(C(within())) - base for _ in range(N)])
deep = d.z.values > 30
med = {n: {int(k): [round(float(np.median(y[m & (fac == k)])), 2), int((m & (fac == k)).sum())]
           for k in range(1, 7) if (m & (fac == k)).any()} for n, m in (("above30", ~deep), ("below30", deep))}
out = {"n": len(d), "n_loc": len(idx), "r2_depth": base, "gain_class": gain,
       "gain_shuffled": free.mean(), "p_shuffled": (1 + (free >= gain).sum()) / (N + 1),
       "gain_within_sounding": wit.mean(), "p_within_sounding": (1 + (wit >= gain).sum()) / (N + 1),
       "r2_depth_loso": r2_cv(D), "r2_depth_class_loso": r2_cv(C(fac)),
       "r2_depth_logQtn": r2(np.column_stack([D, np.log10(d.Qtn.values)])), "medians": med}
out = {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in out.items()}
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(TAB, "phi_depth_check.json"), "w"), indent=2)
