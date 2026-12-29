"""Drained secant modulus E50 per mechanical class, from the CID stress-strain records.

    python analysis/58_e50_drained.py      (before 47 and 56)

The E50 column of the AGS database holds undrained tests only (CIU, CAU), so the drained
modulus is derived here from the raw records. For each specimen
    E50 = (q50 - q0) / eps50,   q50 halfway between q0 and the peak deviator stress,
and E50 = E50ref * (sigma3 / 100 kPa)^m, with m from the tests run at several stresses
(within-test regression). One value per test: the geometric mean over its specimens.
The secant Poisson ratio is taken at the same point, nu50 = (1 - eps_v / eps_a) / 2, so that E50
and nu form a consistent pair for a linear elastic, perfectly plastic model.
Pairing with the class as in 08_mech.py: +-0.35 m, at least 3 readings, modal class.

Without the raw records the script starts from out/e50_specimens.csv, which it writes otherwise.

Writes out/e50_specimens.csv, tables/e50_cid.csv, e50_class.csv and e50_correlations.json.
"""
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")
CID = os.path.join(ROOT, "data", "N-10.1", "sm", "N-10-01_CID", "0_Asciis")


def num(s):
    return pd.to_numeric(s, errors="coerce")


rows = []
for f in sorted(glob.glob(os.path.join(CID, "*.csv"))):
    name = os.path.basename(f)
    mt = re.search(r"N10_(\d+[a-z]?)_([\d.]+)_", name)
    if not mt:
        continue
    d = pd.read_csv(f, low_memory=False)
    for s in "123":
        # most files name the stress of specimens 2 and 3 "SIG.3.2" instead of "SIG3.2"
        sig = f"SIG3.{s}" if f"SIG3.{s}" in d else f"SIG.3.{s}"
        cols = [f"STRAIN.{s}", f"DEVSTR.{s}", sig, f"VOLSTR.{s}"]
        if not all(c in d for c in cols):
            print("skipped", name, s)
            continue
        t = d[cols].apply(num)
        t = t[t.iloc[:, [0, 1, 3]].notna().all(axis=1)]
        if len(t) < 10:
            continue
        e, q, s3, ev = t.values.T
        half = q[0] + (q.max() - q[0]) / 2
        i = int(np.argmax(q >= half))
        if i == 0 or q.max() < 20:
            continue
        w = (half - q[i-1]) / (q[i] - q[i-1])
        eps = e[i-1] + w * (e[i] - e[i-1]) - e[0]
        vol = ev[i-1] + w * (ev[i] - ev[i-1]) - ev[0]
        if eps <= 0:
            continue
        rows.append(dict(file=name, site=mt[1], z=float(mt[2]), specimen=int(s),
                         sigma3=np.nanmedian(s3), qf=q.max(), eps50=eps,
                         first_interval=i == 1, nu50=(1 - vol / eps) / 2, E50=(half - q[0]) / (eps / 100) / 1000))
SPEC = os.path.join(OUT, "e50_specimens.csv")
if rows:
    pd.DataFrame(rows).to_csv(SPEC, index=False)
else:
    print("raw CID records not found: reading the deposited per-specimen values")
sp = pd.read_csv(SPEC, dtype={"site": str}, float_precision="round_trip")

# stress exponent from the tests with several confining stresses
sp["lx"], sp["ly"] = np.log10(sp.sigma3 / 100), np.log10(sp.E50)
multi = sp[sp.groupby("file").file.transform("size") > 1]


def slope(d, key="file"):
    w = d[["lx", "ly"]] - d.groupby(key)[["lx", "ly"]].transform("mean")
    return float((w.lx * w.ly).sum() / (w.lx ** 2).sum())


m = slope(multi)
rng = np.random.default_rng(0)
parts = [g for _, g in multi.groupby("file")]
boot = [slope(pd.concat([parts[j].assign(b=n) for n, j in
                         enumerate(rng.integers(0, len(parts), len(parts)))]), "b")
        for _ in range(500)]
sp["E50ref"] = sp.E50 / (sp.sigma3 / 100) ** m

feat = pd.read_parquet(os.path.join(OUT, "features.parquet"), columns=["site", "z", "Qtn", "facies"])
feat["loca"] = feat.site.str.replace(r"_(CPT|SAM)$", "", regex=True)
by = dict(list(feat.groupby("loca")))
T = sp.groupby("file").agg(site=("site", "first"), z=("z", "first"), n_spec=("E50", "size"),
                           sigma3=("sigma3", "median"), first=("first_interval", "mean"), nu50=("nu50", "median"),
                           E50ref=("E50ref", lambda v: np.exp(np.log(v).mean())),
                           E50ref_m05=("ly", "first")).reset_index()
T["E50ref_m05"] = T.file.map((sp.ly - 0.5 * sp.lx).groupby(sp.file).mean().rpow(10))
T["facies"], T["Qtn"] = np.nan, np.nan
for i, r in T.iterrows():
    c = by.get("N10_" + (r.site.zfill(2) if r.site.isdigit() else r.site))
    if c is None:
        continue
    c = c[(c.z - r.z).abs() <= 0.35]
    if len(c) >= 3:
        T.loc[i, "facies"], T.loc[i, "Qtn"] = c.facies.mode().iloc[0], c.Qtn.median()
P = T.dropna(subset=["facies"]).copy()
P["facies"] = P.facies.astype(int)
cls = P.groupby("facies").agg(E50=("E50ref", "median"), n_E50=("E50ref", "size"),
                              q25=("E50ref", lambda v: v.quantile(.25)),
                              q75=("E50ref", lambda v: v.quantile(.75)),
                              E50_m05=("E50ref_m05", "median"),
                              nu=("nu50", "median"), nu_q25=("nu50", lambda v: v.quantile(.25)),
                              nu_q75=("nu50", lambda v: v.quantile(.75)))
a, b = spearmanr(P.E50ref, P.Qtn), spearmanr(P.E50ref, P.z)
fi = sp.merge(P[["file", "facies"]], on="file")
out = {"n_tests": len(T), "n_specimens": len(sp), "n_paired": len(P),
       "nu50_all": round(float(T.nu50.median()), 3), "vol_contractive_share": round(float((sp.nu50 < 0.5).mean()), 3),
       "sigma3_range": [float(sp.sigma3.min()), float(sp.sigma3.max())],
       "n_multi": int(multi.file.nunique()), "m": round(m, 3),
       "m_ci95": [round(float(v), 3) for v in np.percentile(boot, [2.5, 97.5])],
       "spearman_Qtn": round(float(a.statistic), 3), "p_Qtn": float(a.pvalue),
       "spearman_z": round(float(b.statistic), 3), "p_z": float(b.pvalue),
       "first_interval_share": {int(k): round(float(v), 2) for k, v in
                                fi.groupby("facies").first_interval.mean().items()}}
T.to_csv(os.path.join(TAB, "e50_cid.csv"), index=False)
cls.to_csv(os.path.join(TAB, "e50_class.csv"))
json.dump(out, open(os.path.join(TAB, "e50_correlations.json"), "w"), indent=2)
print(cls.round(2).to_string())
print(json.dumps(out, indent=2))
