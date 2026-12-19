"""Transfer unit weight and water content models from N-10.1 to the Felic archive."""
import os, sys, warnings
import numpy as np, pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = os.path.join(ROOT, "analysis", "out", "tables")

lab = pd.read_parquet(os.path.join(ROOT, "analysis", "out", "lab_cpt.parquet"))
F = ["Qtn","Fr","Ic","z","facies"]
def X_of(df):
    z = df.z.values
    return np.column_stack([np.log10(np.clip(df.Qtn,.5,None)), df.Fr, df.Ic, z,
                            np.log10(np.clip(8.75*z,1,None)), df.facies.astype(float)])
lab = lab.dropna(subset=["Qtn","Fr","Ic"]).copy()
Xtr_all = X_of(lab)

# ---------- Felic
d = pd.read_parquet(os.path.join(ROOT, "data", "Felic", "d2.parquet"))
PA=100.0; z=d["Depth (m)"].values
qc=d["qc (MPa)"].values*1000; fs=d["fs (MPa)"].values*1000
gam=d["gamma (kN/m3)"].fillna(19.0).values
sv0=gam*z; u0=10.25*z; sve=np.maximum(sv0-u0,2.0); n=np.ones_like(z)
for _ in range(6):
    Qtn=(qc-sv0)/PA*(PA/sve)**n
    Fr=np.clip(fs/np.maximum(qc-sv0,1e-3)*100,0.05,20)
    Ic=np.sqrt((3.47-np.log10(np.maximum(Qtn,1e-3)))**2+(np.log10(Fr)+1.22)**2)
    n=np.clip(0.381*Ic+0.05*sve/PA-0.15,0.5,1.0)
d["Qtn"]=Qtn; d["Fr"]=Fr; d["Ic"]=Ic; d["z"]=z
cent=pd.read_csv(os.path.join(TAB,"facies_centroids.csv"),index_col=0)
lq=np.log10(np.clip(Qtn,1e-2,None))[:,None]; lf=np.log10(np.clip(Fr,0.1,None))[:,None]
d["facies"]=cent.index.values[np.argmin(np.hypot(lq-np.log10(cent.Qtn.values)[None,:],
                                                 lf-np.log10(cent.Fr.values)[None,:]),axis=1)]
g2 = d["CPT_name"].astype(str).values

def lgbm():
    return lgb.LGBMRegressor(n_estimators=500,learning_rate=.05,num_leaves=15,
                             min_child_samples=10,verbose=-1,random_state=0)

tests = [("unit weight [kN/m3]", lab.rho_b.values*9.81, pd.to_numeric(d["gamma (kN/m3)"],errors="coerce").values),
         ("water content [%]",   lab.w.values,            pd.to_numeric(d["water_content (%)"],errors="coerce").values)]
rows=[]
for name, y1raw, y2raw in tests:
    m1 = np.isfinite(y1raw) & np.isfinite(Xtr_all).all(1)
    m2 = np.isfinite(y2raw) & np.isfinite(X_of(d)).all(1)
    X1, y1 = Xtr_all[m1], y1raw[m1]
    X2, y2 = X_of(d)[m2], y2raw[m2]
    sc = StandardScaler().fit(X1)
    mdl = lgbm().fit(sc.transform(X1), y1)
    p = mdl.predict(sc.transform(X2))
    r2 = r2_score(y2,p); mae = mean_absolute_error(y2,p); bias = float(np.mean(p-y2))
    # reference: trained inside Felic, grouped CV by sounding
    pred = np.full(len(y2), np.nan)
    gg = g2[m2]
    for tr,te in GroupKFold(n_splits=5).split(X2,y2,gg):
        s2 = StandardScaler().fit(X2[tr])
        pred[te] = lgbm().fit(s2.transform(X2[tr]), y2[tr]).predict(s2.transform(X2[te]))
    r2l, mael = r2_score(y2,pred), mean_absolute_error(y2,pred)
    rows.append({"target":name,"n_train":len(y1),"n_test":len(y2),
                 "transfer_r2":r2,"transfer_mae":mae,"bias":bias,
                 "local_r2":r2l,"local_mae":mael,
                 "measured_mean":float(y2.mean())})
    print(f"{name:22} train={len(y1):5d} test={len(y2):4d} | transferred R2={r2:+.3f} MAE={mae:.2f} "
          f"bias={bias:+.2f} | local R2={r2l:+.3f} MAE={mael:.2f}", flush=True)
pd.DataFrame(rows).to_csv(os.path.join(TAB,"felic_other_targets.csv"),index=False)
