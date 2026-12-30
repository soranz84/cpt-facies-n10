"""Stage K: cross-site transfer to the neighbouring area N-10.2 (a second real site).

Same data type, same contractor, same portal -- different ground. The N-10.1 model is
applied unchanged to N-10.2, and the reverse question is asked: does adding a second
site improve the prediction of the first?
"""
import json
import os
import re
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import lightgbm as lgb
from ags import read_ags

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A2 = os.path.join(ROOT, "data", "N-10.2")
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")
PA, GAMMA_SAT, GAMMA_W = 100.0, 19.0, 10.25


def nn(s):
    return pd.to_numeric(pd.Series(s).replace("", np.nan), errors="coerce")


# ------------------------------------------------------------- CPT: N-10.2
def load_cpt(folder, prefix):
    rows = []
    for fn in sorted(os.listdir(folder)):
        if not fn.endswith(".ags"):
            continue
        g = read_ags(os.path.join(folder, fn))
        L = g["LOCA"]["rows"][0]
        scpt = pd.DataFrame(g["SCPT"]["rows"]).drop_duplicates("SCPT_DPTH")
        z = nn(scpt.SCPT_DPTH).values
        qc = nn(scpt.SCPT_RES).values * 1000.0
        fs = nn(scpt.SCPT_FRES).values
        u2 = nn(scpt.SCPT_PWP2).values
        ok = np.isfinite(z) & np.isfinite(qc) & np.isfinite(fs) & (qc > 0) & (z >= 0.2)
        sv0 = GAMMA_SAT * z
        sve = np.maximum(sv0 - GAMMA_W * z, 2.0)
        n = np.ones_like(z)
        for _ in range(6):
            Qtn = (qc - sv0) / PA * (PA / sve) ** n
            Fr = np.clip(fs / np.maximum(qc - sv0, 1e-3) * 100, 0.05, 20)
            Ic = np.sqrt((3.47 - np.log10(np.maximum(Qtn, 1e-3))) ** 2 +
                         (np.log10(Fr) + 1.22) ** 2)
            n = np.clip(0.381 * Ic + 0.05 * sve / PA - 0.15, 0.5, 1.0)
        loca = re.sub(r"\.ags$", "", fn)
        rows.append(pd.DataFrame({
            "site": prefix + loca, "loca": prefix + loca.split("_")[0] + "_" +
            loca.split("_")[1], "z": z, "Qtn": Qtn, "Fr": Fr, "Ic": Ic,
            "Bq": np.where(np.isfinite(u2), (u2 - GAMMA_W * z) /
                           np.maximum(qc - sv0, 1e-3), np.nan)})[ok])
    return pd.concat(rows, ignore_index=True)


c2 = load_cpt(os.path.join(A2, "ags"), "102_")
print("N-10.2 CPT intervals:", len(c2), " soundings:", c2.site.nunique(),
      " z:", round(c2.z.min(), 2), "-", round(c2.z.max(), 2))

# ------------------------------------------------- grading from the N-10.2 DB
g2 = read_ags(os.path.join(A2, "gdf", "GeoDin_DB_N10-2_final_rev1_20241030.AGS"))
gr = pd.DataFrame(g2["GRAG"]["rows"]).drop_duplicates(["LOCA_ID", "SAMP_REF"])
gr["z"] = nn(gr.SPEC_DPTH)
gr["fines"] = nn(gr.GRAG_FINE)
gr["D60"] = nn(gr.GRAG_D60)
gr["loca"] = "102_" + gr.LOCA_ID.str.extract(r"(N10_[0-9]+)")[0]
gr = gr.dropna(subset=["z", "fines"])
print("N-10.2 grading tests:", len(gr), " locations:", gr.loca.nunique())

rows = []
for loc, d in c2.groupby("loca"):
    s = gr[gr.loca == loc]
    if s.empty:
        continue
    m = pd.merge_asof(s.sort_values("z"), d.sort_values("z"),
                      on="z", tolerance=0.4, direction="nearest")
    rows.append(m)
lab2 = pd.concat(rows, ignore_index=True).dropna(subset=["Qtn"])
if "loca_x" in lab2.columns:
    lab2["loca"] = lab2["loca_x"]
print("matched N-10.2 samples:", len(lab2))

# ---------------------------------------------- taxonomy transfer (facies)
cent = pd.read_csv(os.path.join(TAB, "facies_centroids.csv"), index_col=0)


def assign_facies(df):
    lq = np.log10(df.Qtn.values)[:, None]
    lf = np.log10(df.Fr.clip(lower=0.1).values)[:, None]
    d = np.hypot(lq - np.log10(cent.Qtn.values)[None, :],
                 lf - np.log10(cent.Fr.values)[None, :])
    return cent.index.values[np.argmin(d, axis=1)]


lab2["facies"] = assign_facies(lab2)
print("facies mix N-10.2:", pd.Series(lab2.facies).value_counts().sort_index().to_dict())

# ------------------------------------------------------------------ model
lab1 = pd.read_parquet(os.path.join(OUT, "lab_cpt.parquet"))
lab1 = lab1[lab1.fines.notna() & lab1.Qtn.notna()].copy()
lab1["loca"] = lab1["site"]


def features(df):
    return np.column_stack([
        np.log10(df.Qtn.clip(lower=0.5)), df.Fr, df.Ic,
        np.log10(np.abs(df.Bq).clip(lower=1e-4)), df.z,
        np.log10((8.75 * df.z).clip(lower=1)), df.facies.astype(float)])


def mk():
    return lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=15,
                             min_child_samples=10, subsample=0.9,
                             colsample_bytree=0.9, reg_lambda=1.0, verbose=-1,
                             random_state=0)


def fit_predict(tr, te):
    Xtr, Xte = features(tr), features(te)
    med = np.nanmedian(Xtr, axis=0)
    Xtr = np.where(np.isfinite(Xtr), Xtr, med); Xte = np.where(np.isfinite(Xte), Xte, med)
    sc = StandardScaler().fit(Xtr)
    m = mk().fit(sc.transform(Xtr), np.log10(tr.fines.values + 1))
    p = m.predict(sc.transform(Xte))
    return 10 ** p - 1


def r2_log(y, p):
    """R2 on log10(fines + 1), the scale the models are fitted on and the paper reports."""
    return r2_score(np.log10(np.asarray(y) + 1), np.log10(np.clip(p, 0, None) + 1))


res = {}
# 1. within N-10.2 (grouped by location; only 8-9 locations)
pred = np.full(len(lab2), np.nan)
nf = max(3, lab2.loca.nunique())   # leave-one-location-out
for tr_i, te_i in GroupKFold(n_splits=nf).split(lab2, groups=lab2.loca):
    pred[te_i] = fit_predict(lab2.iloc[tr_i], lab2.iloc[te_i])
pred_local = pred.copy()
res["N-10.2 only (grouped CV)"] = {"r2": r2_score(lab2.fines, pred),
        "r2_log": r2_log(lab2.fines, pred),
                                   "mae": mean_absolute_error(lab2.fines, pred),
                                   "n": len(lab2)}

# 2. transfer N-10.1 -> N-10.2
p = fit_predict(lab1, lab2)
res["N-10.1 -> N-10.2 (zero-shot)"] = {"r2": r2_score(lab2.fines, p),
        "r2_log": r2_log(lab2.fines, p),
                                       "mae": mean_absolute_error(lab2.fines, p),
                                       "n": len(lab2)}
# 3. combined training, evaluated on N-10.2 by location
comb = pd.concat([lab1[["loca", "z", "Qtn", "Fr", "Ic", "Bq", "facies", "fines"]],
                  lab2[["loca", "z", "Qtn", "Fr", "Ic", "Bq", "facies", "fines"]]],
                 ignore_index=True)
pred = np.full(len(lab2), np.nan)
for tr_i, te_i in GroupKFold(n_splits=nf).split(lab2, groups=lab2.loca):
    tr = pd.concat([lab1[["loca", "z", "Qtn", "Fr", "Ic", "Bq", "facies", "fines"]],
                    lab2.iloc[tr_i][["loca", "z", "Qtn", "Fr", "Ic", "Bq",
                                     "facies", "fines"]]], ignore_index=True)
    pred[te_i] = fit_predict(tr, lab2.iloc[te_i])
res["N-10.1 + N-10.2 (grouped CV)"] = {"r2": r2_score(lab2.fines, pred),
        "r2_log": r2_log(lab2.fines, pred),
                                       "mae": mean_absolute_error(lab2.fines, pred),
                                       "n": len(lab2)}
pd.DataFrame({"loca": lab2.loca.values, "z": lab2.z.values, "fines": lab2.fines.values,
              "facies": lab2.facies.values, "local": pred_local, "transfer": p,
              "pooled": pred}).to_csv(os.path.join(TAB, "n102_predictions.csv"), index=False)
# 4. baseline of the target mean
res["mean predictor"] = {"r2": 0.0, "mae": float(np.mean(np.abs(
    lab2.fines - lab2.fines.mean()))), "n": len(lab2)}

print()
for k, v in res.items():
    print(f"  {k:32} R2log={v.get('r2_log', np.nan):+.3f}  R2={v['r2']:+.3f}  MAE={v['mae']:6.1f}  n={v['n']}")
with open(os.path.join(TAB, "transfer_n102.json"), "w") as fh:
    json.dump(res, fh, indent=2)
print("\nwrote tables/transfer_n102.json")
