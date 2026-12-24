"""The four simple predictors of the friction-angle benchmark (44) on the fines and G0 targets.

Same data sets as 14_models.py (455 grading tests, 1838 P-S readings), same grouped folds
(5 folds by location, repeats 0-3 with RandomState(rep)), same log targets
(log10(FC+1), log10 G0). R2 is on the log scale, as in the benchmark; MAE is back-transformed
to % and MPa. Writes analysis/out/tables/bench_simple.json.

    python analysis/54_bench_simple.py
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

N_REPEAT, N_FOLD = 4, 5
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")

lab = pd.read_parquet(os.path.join(OUT, "lab_cpt.parquet"))
d1 = lab[lab.fines.notna() & lab.Qtn.notna()].copy()
d1["loca"] = d1["site"]
ps = pd.read_parquet(os.path.join(OUT, "ps_cpt.parquet")).dropna(subset=["G0", "Qtn"]).copy()

TARGETS = {
    "fines": (d1, np.log10(d1.fines.values + 1.0), lambda v: 10.0 ** v - 1.0),
    "G0": (ps, np.log10(ps.G0.values), lambda v: 10.0 ** v),
}


def folds_for(groups, rep):
    return np.array_split(np.random.RandomState(rep).permutation(np.unique(groups)), N_FOLD)


def cv(d, y, inv, fit_predict):
    res = []
    for rep in range(N_REPEAT):
        pred = np.full(len(y), np.nan)
        for f in folds_for(d.loca.values, rep):
            te = d.loca.isin(f).values
            pred[te] = fit_predict(~te, te)
        ok = np.isfinite(pred)
        res.append((r2_score(y[ok], pred[ok]), mean_absolute_error(inv(y[ok]), inv(pred[ok]))))
    r = np.array(res)
    return {"r2": float(r[:, 0].mean()), "r2_sd": float(r[:, 0].std()),
            "mae_phys": float(r[:, 1].mean()), "n": int(len(y)),
            "n_loc": int(d.loca.nunique())}


out = {}
for tname, (d, y, inv) in TARGETS.items():
    zones = pd.cut(d.Ic.values, [0, 1.31, 2.05, 2.60, 2.95, 3.60, 9], labels=False)

    def cat(labels):
        lab_ = pd.Series(labels)

        def fp(tr, te):
            mu = pd.Series(y[tr]).groupby(lab_[tr].values).mean()
            return lab_[te].map(mu).fillna(y[tr].mean()).values
        return fp

    def lin(x):
        def fp(tr, te):
            b = np.polyfit(x[tr], y[tr], 1)
            return np.polyval(b, x[te])
        return fp

    out[tname] = {
        "mechanical classes": cv(d, y, inv, cat(d.facies.values)),
        "chart zones": cv(d, y, inv, cat(zones)),
        "linear on Ic": cv(d, y, inv, lin(d.Ic.values)),
        "linear on log Qtn": cv(d, y, inv, lin(np.log10(d.Qtn.clip(lower=0.5).values))),
    }
    for k, v in out[tname].items():
        print(f"{tname:6} {k:20} R2={v['r2']:+.3f} +-{v['r2_sd']:.3f}  MAE={v['mae_phys']:.2f}")

json.dump(out, open(os.path.join(TAB, "bench_simple.json"), "w"), indent=2)
print("wrote bench_simple.json")
