"""Kriging of the target alone, on the folds of the model benchmark (Table tab:bench).

19_borrowed.py scored kriging on a single split. Here it runs on the same protocol as
14_models.py: five folds grouped by location, four repeated shuffles, fines content as
log10(FC + 1) and G0 as log10(G0); the mean absolute error is back-transformed.

    python analysis/59_kriging_benchmark.py
-> analysis/out/tables/kriging_benchmark.json (read by 49_paper_tables.py)
"""
import ast
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")
N_REPEAT, N_FOLD = 4, 5

# variogram_fit and krige are taken from 19_borrowed.py, so both scripts use one implementation
_src = open(os.path.join(ROOT, "analysis", "19_borrowed.py"), encoding="utf-8").read()
_fun = [n for n in ast.parse(_src).body
        if isinstance(n, ast.FunctionDef) and n.name in ("variogram_fit", "krige")]
exec(compile(ast.Module(_fun, []), "19_borrowed.py", "exec"))


def load(target):
    f = {"fines": "lab_cpt", "G0": "ps_cpt"}[target]
    d = pd.read_parquet(os.path.join(OUT, f + ".parquet"))
    d = d[d[target].notna() & d.Qtn.notna()].copy()
    if "loca" not in d or target == "fines":
        d["loca"] = d["site"]
    s = pd.read_csv(os.path.join(OUT, "cpt_sites.csv"))
    s["loca"] = s.site.str.replace(r"_(CPT|SAM)$", "", regex=True)
    xy = s.groupby("loca")[["east", "north"]].first()
    d = d.drop(columns=[c for c in ("east", "north") if c in d]).join(xy, on="loca")
    return d.dropna(subset=["east", "north"]).reset_index(drop=True)


def one(args):
    target, rep = args
    d = load(target)
    y = np.log10(d[target].values + (1.0 if target == "fines" else 0.0))
    co = np.column_stack([d.east / 1000.0, d.north / 1000.0, d.z])
    pred = np.full(len(d), np.nan)
    for f in np.array_split(np.random.RandomState(rep).permutation(np.unique(d.loca)), N_FOLD):
        te = d.loca.isin(f).values
        pred[te] = krige(co[~te], y[~te], co[te], variogram_fit(co[~te], y[~te], seed=0))
    off = 1.0 if target == "fines" else 0.0
    return target, r2_score(y, pred), mean_absolute_error(10 ** y - off, 10 ** pred - off), \
        len(d), d.loca.nunique()


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(one, [(t, r) for t in ("fines", "G0") for r in range(N_REPEAT)]))
    out = {}
    for t in ("fines", "G0"):
        q = [r for r in res if r[0] == t]
        out[t] = {"r2": float(np.mean([r[1] for r in q])), "r2_sd": float(np.std([r[1] for r in q], ddof=1)),
                  "mae_phys": float(np.mean([r[2] for r in q])), "n": q[0][3], "n_loc": q[0][4]}
    with open(os.path.join(TAB, "kriging_benchmark.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=1))
