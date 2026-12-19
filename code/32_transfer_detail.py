"""Per-site breakdown of the two transfer tests (answers oracle point A8)."""
import io, os, re, warnings
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ags import read_ags
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out"); TAB = os.path.join(OUT, "tables")
PA, GS, GW = 100.0, 19.0, 10.25

def nn(s): return pd.to_numeric(pd.Series(s).replace("", np.nan), errors="coerce")

# ---------- N-10.2 features (same processing as 23_n102.py)
rows = []
for fn in sorted(os.listdir(os.path.join(ROOT, "data", "N-10.2", "ags"))):
    if not fn.endswith(".ags"):
        continue
    g = read_ags(os.path.join(ROOT, "data", "N-10.2", "ags", fn))
    sc = pd.DataFrame(g["SCPT"]["rows"]).drop_duplicates("SCPT_DPTH")
    z = nn(sc.SCPT_DPTH).values; qc = nn(sc.SCPT_RES).values * 1000; fs = nn(sc.SCPT_FRES).values
    ok = np.isfinite(z) & np.isfinite(qc) & np.isfinite(fs) & (qc > 0) & (z >= 0.2)
    sv0 = GS * z; sve = np.maximum(sv0 - GW * z, 2.0); n = np.ones_like(z)
    for _ in range(6):
        Qtn = (qc - sv0) / PA * (PA / sve) ** n
        Fr = np.clip(fs / np.maximum(qc - sv0, 1e-3) * 100, 0.05, 20)
        Ic = np.sqrt((3.47 - np.log10(np.maximum(Qtn, 1e-3))) ** 2 + (np.log10(Fr) + 1.22) ** 2)
        n = np.clip(0.381 * Ic + 0.05 * sve / PA - 0.15, 0.5, 1.0)
    loc = re.sub(r"\.ags$", "", fn).split("_")
    rows.append(pd.DataFrame({"loca": "102_" + loc[0] + "_" + loc[1], "z": z, "Qtn": Qtn,
                              "Fr": Fr, "Ic": Ic})[ok])
c2 = pd.concat(rows, ignore_index=True)
g2 = read_ags(os.path.join(ROOT, "data", "N-10.2", "gdf", "GeoDin_DB_N10-2_final_rev1_20241030.AGS"))
gr = pd.DataFrame(g2["GRAG"]["rows"]).drop_duplicates(["LOCA_ID", "SAMP_REF"])
gr["z"] = nn(gr.SPEC_DPTH); gr["fines"] = nn(gr.GRAG_FINE)
gr["loca"] = "102_" + gr.LOCA_ID.str.extract(r"(N10_[0-9]+)")[0]
gr = gr.dropna(subset=["z", "fines"])
m = []
for loc, d in c2.groupby("loca"):
    s = gr[gr.loca == loc]
    if s.empty: continue
    m.append(pd.merge_asof(s.sort_values("z"), d.sort_values("z"), on="z", tolerance=0.4,
                           direction="nearest"))
lab2 = pd.concat(m, ignore_index=True).dropna(subset=["Qtn"])
if "loca_x" in lab2: lab2["loca"] = lab2["loca_x"]
cent = pd.read_csv(os.path.join(TAB, "facies_centroids.csv"), index_col=0)
def fac(df):
    lq = np.log10(df.Qtn.values)[:, None]; lf = np.log10(df.Fr.clip(lower=0.1).values)[:, None]
    d = np.hypot(lq - np.log10(cent.Qtn.values)[None, :], lf - np.log10(cent.Fr.values)[None, :])
    return cent.index.values[np.argmin(d, axis=1)]
lab2["facies"] = fac(lab2)
lab1 = pd.read_parquet(os.path.join(OUT, "lab_cpt.parquet"))
lab1 = lab1[lab1.fines.notna() & lab1.Qtn.notna()].copy(); lab1["loca"] = lab1["site"]
lab1["facies"] = fac(lab1)

def X(df):
    return np.column_stack([np.log10(df.Qtn.clip(lower=.5)), df.Fr, df.Ic, df.z,
                            np.log10((8.75 * df.z).clip(lower=1)), df.facies.astype(float)])
def fit(tr, te):
    med = np.nanmedian(X(tr), axis=0)
    a = np.where(np.isfinite(X(tr)), X(tr), med); b = np.where(np.isfinite(X(te)), X(te), med)
    sc = StandardScaler().fit(a)
    mdl = lgb.LGBMRegressor(n_estimators=600, learning_rate=.05, num_leaves=15,
                            min_child_samples=10, subsample=.9, colsample_bytree=.9,
                            reg_lambda=1., verbose=-1, random_state=0).fit(sc.transform(a), np.log10(tr.fines+1))
    return 10 ** mdl.predict(sc.transform(b)) - 1

loc_rows = []
for loc in sorted(lab2.loca.unique()):
    te = lab2[lab2.loca == loc]
    if len(te) < 8: continue
    tr = lab2[lab2.loca != loc]
    p_loc = fit(tr, te); p_tr = fit(lab1, te)
    p_pool = fit(pd.concat([lab1[["loca","z","Qtn","Fr","Ic","facies","fines"]],
                            tr[["loca","z","Qtn","Fr","Ic","facies","fines"]]]), te)
    loc_rows.append({"loca": loc.replace("102_", ""), "n": len(te),
                     "local": mean_absolute_error(te.fines, p_loc),
                     "transfer": mean_absolute_error(te.fines, p_tr),
                     "pooled": mean_absolute_error(te.fines, p_pool)})
L = pd.DataFrame(loc_rows).sort_values("loca")
print(L.round(3).to_string(index=False))

# ---------- Graz per basin
cols = ["Qtn (-)", "Fr (%)", "Oberhollenzer_classes", "basin_valley"]
d = pd.read_csv(os.path.join(ROOT, "data", "TUGraz", "CPT_PremstallerGeotechnik_revised.csv"),
                usecols=lambda c: c in cols, low_memory=False)
d = d.rename(columns={"Qtn (-)": "Qtn", "Fr (%)": "Fr", "Oberhollenzer_classes": "oc"})
d["oc"] = pd.to_numeric(d.oc, errors="coerce")
d = d[(d.oc >= 1) & (d.oc <= 7) & (d.Qtn > 0) & (d.Fr > 0)].copy()
d["facies"] = fac(d)
ct = pd.crosstab(d.oc, d.facies, normalize="index")
major = ct.idxmax(axis=1)
d["correct"] = [major[o] == f for o, f in zip(d.oc, d.facies)]
B = d.groupby("basin_valley").agg(n=("oc", "size"), acc=("correct", "mean"))
B["shareF1F2"] = d.assign(soft=d.facies.isin([1, 2])).groupby("basin_valley").soft.mean()
B = B[B.n > 5000].sort_values("n", ascending=False)
print("\n", B.head(8).round(3).to_string())

BS = chr(92)
r1 = [f"{r.loca} & {int(r.n)} & {r.local:.1f} & {r.transfer:.1f} & {r.pooled:.1f} " + BS*2
      for _, r in L.iterrows()]
r2 = [f"{str(i).replace('_',' ')} & {int(r.n)} & {100*r.acc:.0f} & {100*r.shareF1F2:.0f} " + BS*2
      for i, r in B.head(6).iterrows()]
txt = (BS+"begin{tabular}{@{}lrrrr@{}}\n"+BS+"toprule\n"
 +"{" +BS+"textbf{N-10.2 location}} & {"+BS+"textbf{n}} & {"+BS+"textbf{local}} & {"
 +BS+"textbf{transferred}} & {"+BS+"textbf{pooled (MAE, pp)}} "+BS*2+"\n"+BS+"midrule\n"
 +"\n".join(r1)+"\n"+BS+"midrule\n"
 +BS+"multicolumn{5}{l}{"+BS+"textit{external archive: described class recovered, per basin}}\\\n"
 +BS+"midrule\n"
 +"{"+BS+"textbf{basin or valley}} & {"+BS+"textbf{n}} & {"+BS+"textbf{majority facies [$"+BS+"%$]}} & {"
 +BS+"textbf{in F1--F2 [$"+BS+"%$]}} & \\\\\n"+"\n".join(r2)
 +"\n"+BS+"bottomrule\n"+BS+"end{tabular}\n")
io.open(os.path.join(ROOT,"paper","tab_transfer.tex"),"w",encoding="utf-8",newline="\n").write(txt)
L.to_csv(os.path.join(TAB,"transfer_per_location.csv"), index=False)
B.to_csv(os.path.join(TAB,"graz_per_basin.csv"))
print("\nwrote tab_transfer.tex")
