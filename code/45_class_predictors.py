"""Do the mechanical classes predict the targets as a categorical predictor?

Same test as Section 4.3 for the friction angle, now for the small-strain
modulus G0: six mechanical classes as category means, six chart zones, a linear
fit on I_c, a linear fit on log Qtn, and the stress model of Eq. 6, all
leave-one-location-out (n = 1 838, 30 locations, log10 G0).

    python analysis/45_class_predictors.py
-> analysis/out/tables/class_predictors_g0.json, analysis/out/tables/e50_correlations.json
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")

ps = pd.read_parquet(os.path.join(OUT, "ps_cpt.parquet"))
d = ps[ps.G0.notna() & ps.Qtn.notna() & ps.facies.notna() & ps.Ic.notna()].copy()
d["loca"] = d.loca.astype(str)
d["y"] = np.log10(d.G0.values)
d["sv"] = 8.75 * d.z.clip(lower=0.1)
d["lq"] = np.log10(d.Qtn.clip(lower=0.5))
d["lsv"] = np.log10(d.sv.clip(lower=1))
y = d.y.values
loc = d.loca.values
print("G0 rows:", len(d), "locations:", d.loca.nunique())


def loo_cat(labels):
    p = np.empty(len(y))
    for L in np.unique(loc):
        te = loc == L
        mu = pd.Series(y[~te]).groupby(pd.Series(labels[~te])).mean()
        p[te] = pd.Series(labels[te]).map(mu).fillna(y[~te].mean()).values
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def loo_lin(xs):
    X = np.column_stack([np.ones(len(y))] + xs)
    p = np.empty(len(y))
    for L in np.unique(loc):
        te = loc == L
        b, *_ = np.linalg.lstsq(X[~te], y[~te], rcond=None)
        p[te] = X[te] @ b
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


zones = pd.cut(d.Ic.values, [0, 1.31, 2.05, 2.60, 2.95, 3.60, 9], labels=False)
out = {
    "n": len(d), "n_loc": int(d.loca.nunique()),
    "mechanical_classes": round(loo_cat(d.facies.values), 3),
    "chart_zones": round(loo_cat(zones), 3),
    "linear_Ic": round(loo_lin([d.Ic.values]), 3),
    "linear_logQtn": round(loo_lin([d.lq.values]), 3),
    "stress_and_Qtn": round(loo_lin([d.lsv.values, d.lq.values]), 3),
    "stress_only": round(loo_lin([d.lsv.values]), 3),
}
print(out)
json.dump(out, open(os.path.join(TAB, "class_predictors_g0.json"), "w"), indent=2)


# ---- operational stiffness: does E50 follow the cone resistance or the stress? (2026-12-23)
from scipy.stats import spearmanr
mech = pd.read_parquet(os.path.join(OUT, "mech_cpt.parquet"))
e = mech[mech.E50_tx.notna() & mech.Qtn.notna()].copy()
rq = spearmanr(e.E50_tx, e.Qtn)
rs = spearmanr(e.E50_tx, e.sv_eff)
b = np.polyfit(np.log10(e.Qtn), np.log10(e.E50_tx), 1)
res = np.log10(e.E50_tx) - np.polyval(b, np.log10(e.Qtn))
e50 = {"n": int(len(e)),
       "spearman_E50_Qtn": round(float(rq.statistic), 3), "p_E50_Qtn": round(float(rq.pvalue), 4),
       "spearman_E50_sveff": round(float(rs.statistic), 3), "p_E50_sveff": round(float(rs.pvalue), 4),
       "loglog_slope": round(float(b[0]), 3),
       "loglog_r2": round(float(1 - res.var() / np.log10(e.E50_tx).var()), 3),
       "n_per_class": {int(k): int(v) for k, v in e.facies.value_counts().sort_index().items()}}
print(e50)
json.dump(e50, open(os.path.join(TAB, "e50_correlations.json"), "w"), indent=2)
