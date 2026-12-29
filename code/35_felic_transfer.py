"""Transfer a friction-angle model trained on N-10.1 to the Felic archive."""
import os, sys, warnings
import numpy as np, pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = os.path.join(ROOT, "analysis", "out", "tables")
rng = np.random.RandomState(0)

# ---------- N-10.1 training set
m = pd.read_parquet(os.path.join(ROOT, "analysis", "out", "mech_cpt.parquet"))
m = m.dropna(subset=["phi_all", "Qtn", "Fr", "Ic"])
def feat(df, zcol="z"):
    z = df[zcol].values
    return np.column_stack([np.log10(np.clip(df.Qtn, .5, None)), df.Fr, df.Ic, z,
                            np.log10(np.clip(8.75*z, 1, None)), df.facies.astype(float)])
X1 = feat(m); y1 = m.phi_all.values; g1 = m.site.astype(str).values
print("N-10.1 training:", len(y1), "angles from", len(np.unique(g1)), "locations")

# ---------- Felic test set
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
d["Qtn"]=Qtn; d["Fr"]=Fr; d["Ic"]=Ic
cent=pd.read_csv(os.path.join(TAB,"facies_centroids.csv"),index_col=0)
lq=np.log10(np.clip(Qtn,1e-2,None))[:,None]; lf=np.log10(np.clip(Fr,0.1,None))[:,None]
d["facies"]=cent.index.values[np.argmin(np.hypot(lq-np.log10(cent.Qtn.values)[None,:],
                                                 lf-np.log10(cent.Fr.values)[None,:]),axis=1)]
y2=pd.to_numeric(d["phi_CD (degree)"],errors="coerce").values
g2=d["CPT_name"].astype(str).values
d["z"]=z
ok=np.isfinite(y2)&np.isfinite(feat(d)).all(1)
X2=feat(d); X2=np.where(np.isfinite(X2),X2,np.nanmedian(X2,axis=0))
X2,y2,g2=X2[ok],y2[ok],g2[ok]
print("Felic test:", len(y2), "angles from", len(np.unique(g2)), "soundings")

def metrics(pred):
    return dict(r2=r2_score(y2,pred), mae=mean_absolute_error(y2,pred), bias=float(np.mean(pred-y2)))

def lgbm():
    return lgb.LGBMRegressor(n_estimators=400,learning_rate=.05,num_leaves=15,
                             min_child_samples=10,verbose=-1,random_state=0)

out={}
# (a) N-10.1 relation
lin = 17.4+7.6*np.log10(np.clip(d["Qtn"].values[ok],1,None))
out["empirical relation (N-10.1)"]=metrics(lin)
# (b) LightGBM trained on N-10.1
sc=StandardScaler().fit(X1); mdl=lgbm().fit(sc.transform(X1),y1)
out["LightGBM trained on N-10.1"]=metrics(mdl.predict(sc.transform(X2)))
# (c) TabPFN trained on N-10.1
from tabpfn import TabPFNRegressor
tp=TabPFNRegressor(device="cpu",random_state=0,n_estimators=4).fit(X1,y1)
out["TabPFN trained on N-10.1"]=metrics(tp.predict(X2))
# (d) few-shot: add k Felic soundings, leave-one-sounding-out on the rest
snd=np.unique(g2)
for k in (0,2,5,10,20):
    preds=np.full(len(y2),np.nan)
    for i,held in enumerate(snd):
        te=g2==held
        add=np.array([s for j,s in enumerate(snd) if s!=held][:k])
        tr_add=np.isin(g2,add)
        Xtr=np.vstack([X1,X2[tr_add]]) if k else X1
        ytr=np.concatenate([y1,y2[tr_add]]) if k else y1
        sc2=StandardScaler().fit(Xtr)
        p=lgbm().fit(sc2.transform(Xtr),ytr).predict(sc2.transform(X2[te]))
        preds[te]=p
    out[f"LightGBM + {k} local soundings"]=metrics(preds)
# (e) the mechanical classes as predictor: N-10.1 class medians, assigned by nearest centre
med = m.groupby("facies").phi_all.median()
fac_te = d["facies"].values[ok]
out["mechanical class medians (N-10.1)"] = metrics(med.reindex(fac_te).values)
print("N-10.1 class medians:", med.round(1).to_dict())
print("Felic records per class:", pd.Series(fac_te).value_counts().sort_index().to_dict())
t=pd.DataFrame(out).T.round(3)
print(t.to_string())
t.to_csv(os.path.join(TAB,"felic_transfer.csv"))
# per-record table for the figure: assigned class, measured angle, N-10.1 class median
pd.DataFrame({"sounding": g2, "facies": fac_te, "phi": y2,
              "phi_class_median": med.reindex(fac_te).values,
              "Qtn": d["Qtn"].values[ok]}).to_csv(os.path.join(TAB, "felic_records.csv"), index=False)
m[["site", "facies", "phi_all"]].to_csv(os.path.join(TAB, "n101_phi_records.csv"), index=False)
