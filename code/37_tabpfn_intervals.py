"""Prediction intervals from TabPFN's native predictive distribution (fines target)."""
import os, sys, warnings
import numpy as np, pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = os.path.join(ROOT, "analysis", "out", "tables")
sites = pd.read_csv(os.path.join(ROOT,"analysis","out","cpt_sites.csv")).set_index("site")
feat = pd.read_parquet(os.path.join(ROOT,"analysis","out","features.parquet"))
feat["loca"]=feat.site.str.replace(r"_(CPT|SAM)$","",regex=True)
xy=sites.assign(loca=sites.index.str.replace(r"_(CPT|SAM)$","",regex=True)).groupby("loca")[["east","north"]].median()
feat["zr"]=feat.z.round(2); feat["fac"]=feat.facies.astype(float)
CTX=["Qtn_m1","Ic_m1","Qtn_m5","Ic_m5","Qtn_grad","Qtn_sd5"]
def ctx(g):
    g=g.sort_values("z").copy()
    for w in (1.0,5.0):
        n=max(int(w/0.02),5)
        g[f"Qtn_m{w:g}"]=g.Qtn.rolling(n,center=True,min_periods=5).median()
        g[f"Ic_m{w:g}"]=g.Ic.rolling(n,center=True,min_periods=5).median()
    g["Qtn_grad"]=np.gradient(np.log10(g.Qtn.values))
    g["Qtn_sd5"]=g.Qtn.rolling(250,center=True,min_periods=5).std()
    return g
feat=pd.concat([ctx(g) for _,g in feat.groupby("loca")],ignore_index=True)
_ctx=feat[["loca","zr"]+CTX+["fac"]]
lab=pd.read_parquet(os.path.join(ROOT,"analysis","out","lab_cpt.parquet"))
d=lab[lab.fines.notna()&lab.Qtn.notna()].copy(); d["loca"]=d["site"]; d["zr"]=d["z_cpt"].round(2)
d=d.drop(columns=[c for c in CTX+["fac"] if c in d.columns],errors="ignore").merge(_ctx,on=["loca","zr"],how="left")
d[CTX]=d[CTX].fillna(d[CTX].median()); d=d.join(xy,on="loca").dropna(subset=["east","north"]).reset_index(drop=True)
X=np.column_stack([np.log10(d.Qtn.clip(lower=.5)),d.Fr,d.Ic,np.log10(np.abs(d.Bq).clip(lower=1e-4)),
                   d.z,np.log10((8.75*d.z).clip(lower=1)),d.fac.astype(float),d[CTX].values])
X=np.where(np.isfinite(X),X,np.nanmedian(X,axis=0))
y=np.log10(d.fines.values+1.0); g=d.loca.values
print("samples",len(y),"locations",len(np.unique(g)))
from tabpfn import TabPFNRegressor
rows=[]
for rep in range(3):
    lo=np.full(len(y),np.nan); hi=np.full(len(y),np.nan); pt=np.full(len(y),np.nan)
    for tr,te in GroupKFold(n_splits=5).split(X,y,g):
        sc=StandardScaler().fit(X[tr])
        m=TabPFNRegressor(device="cpu",random_state=rep,n_estimators=4).fit(sc.transform(X[tr]),y[tr])
        q=m.predict(sc.transform(X[te]), output_type="quantiles", quantiles=[0.05,0.5,0.95])
        lo[te],pt[te],hi[te]=q[0],q[1],q[2]
    ok=np.isfinite(lo)
    cov=np.mean((y[ok]>=lo[ok])&(y[ok]<=hi[ok]))
    w=np.median(10**hi[ok]-10**lo[ok])
    mid=0.5*(lo[ok]+hi[ok]); low=mid<np.median(mid)
    covok=((y[ok]>=lo[ok])&(y[ok]<=hi[ok]))
    rows.append(dict(rep=rep,coverage=float(cov),width_pp=float(w),r2=float(r2_score(y[ok],pt[ok])),
                     cov_low=float(covok[low].mean()),cov_high=float(covok[~low].mean())))
    print(rows[-1])
t=pd.DataFrame(rows)
print(t.mean(numeric_only=True).round(3).to_dict())
t.to_csv(os.path.join(TAB,"tabpfn_intervals.csv"),index=False)
