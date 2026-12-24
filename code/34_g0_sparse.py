"""G0 benchmark for TabPFN, GCN and GAT with sparse k-NN edges (memory safe)."""
import os, sys, time, warnings
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore"); torch.manual_seed(0)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out"); TAB = os.path.join(OUT, "tables")
K_NN, N_FOLD, N_REPEAT = 6, 5, 2

sites = pd.read_csv(os.path.join(OUT, "cpt_sites.csv")).set_index("site")
feat = pd.read_parquet(os.path.join(OUT, "features.parquet"))
feat["loca"] = feat.site.str.replace(r"_(CPT|SAM)$", "", regex=True)
xy = sites.assign(loca=sites.index.str.replace(r"_(CPT|SAM)$", "", regex=True)).groupby("loca")[["east","north"]].median()
feat["zr"] = feat.z.round(2); feat["fac"] = feat.facies.astype(float)
CTX = ["Qtn_m1","Ic_m1","Qtn_m5","Ic_m5","Qtn_grad","Qtn_sd5"]
def ctx(g):
    g = g.sort_values("z").copy()
    for w in (1.0,5.0):
        n=max(int(w/0.02),5)
        g[f"Qtn_m{w:g}"]=g.Qtn.rolling(n,center=True,min_periods=5).median()
        g[f"Ic_m{w:g}"]=g.Ic.rolling(n,center=True,min_periods=5).median()
    g["Qtn_grad"]=np.gradient(np.log10(g.Qtn.values))
    g["Qtn_sd5"]=g.Qtn.rolling(250,center=True,min_periods=5).std()
    return g
feat = pd.concat([ctx(g) for _,g in feat.groupby("loca")], ignore_index=True)
_ctx = feat[["loca","zr"]+CTX+["fac"]]
ps = pd.read_parquet(os.path.join(OUT,"ps_cpt.parquet")).dropna(subset=["G0","Qtn"]).copy()
ps["zr"]=ps.z.round(2)
ps = ps.drop(columns=[c for c in CTX+["fac"] if c in ps.columns], errors="ignore").merge(_ctx,on=["loca","zr"],how="left")
ps[CTX]=ps[CTX].fillna(ps[CTX].median())
ps = ps.join(xy,on="loca").dropna(subset=["east","north"]).reset_index(drop=True)
ps["sv"]=8.75*ps.z.clip(lower=0.1)
X=np.column_stack([np.log10(ps.Qtn.clip(lower=.5)),ps.Fr,ps.Ic,np.log10(np.abs(ps.Bq).clip(lower=1e-4)),
                   ps.z,np.log10(ps.sv.clip(lower=1)),ps.fac.astype(float),ps[CTX].values])
X=np.where(np.isfinite(X),X,np.nanmedian(X,axis=0))
y=np.log10(ps.G0.values); g=ps.loca.values
co=np.column_stack([ps.east.values/1e3,ps.north.values/1e3,ps.z.values/30.0])
print("nodes",len(ps),"loc",ps.loca.nunique(),flush=True)

def edges(te_mask):
    n=len(te_mask); tr=np.where(~te_mask)[0]; te=np.where(te_mask)[0]
    d=np.linalg.norm(co[tr][:,None,:]-co[tr][None,:,:],axis=-1); np.fill_diagonal(d,np.inf)
    s=[];t=[]
    for i,gi in enumerate(tr):
        for j in tr[np.argsort(d[i])[:K_NN]]: s.append(int(j)); t.append(int(gi))
    if len(te):
        dt=np.linalg.norm(co[te][:,None,:]-co[tr][None,:,:],axis=-1)
        for i,gi in enumerate(te):
            for j in tr[np.argsort(dt[i])[:K_NN]]: s.append(int(j)); t.append(int(gi))
    s=np.array(s); t=np.array(t)
    s=np.concatenate([s,np.arange(n)]); t=np.concatenate([t,np.arange(n)])  # self loops
    deg=np.bincount(t,minlength=n).astype(np.float32)
    return torch.tensor(s),torch.tensor(t),torch.tensor(deg),tr

class GCN(nn.Module):
    def __init__(s,nin,nh=48,do=.15):
        super().__init__(); s.ws1=nn.Linear(nin,nh); s.wn1=nn.Linear(nin,nh)
        s.ws2=nn.Linear(nh,nh); s.wn2=nn.Linear(nh,nh); s.o=nn.Linear(nh,1); s.do=nn.Dropout(do)
    def forward(s,x,ei,ej,deg):
        agg=torch.zeros_like(x).index_add_(0,ej,x[ei])/deg.unsqueeze(1)
        h=F.relu(s.ws1(x)+s.wn1(agg)); h=s.do(h)
        agg=torch.zeros_like(h).index_add_(0,ej,h[ei])/deg.unsqueeze(1)
        return s.o(F.relu(s.ws2(h)+s.wn2(agg))).squeeze(-1)

class GAT(nn.Module):
    def __init__(s,nin,nh=48,do=.15):
        super().__init__(); s.w1=nn.Linear(nin,nh); s.a1=nn.Linear(2*nh,1)
        s.w2=nn.Linear(nh,nh); s.a2=nn.Linear(2*nh,1); s.o=nn.Linear(nh,1); s.do=nn.Dropout(do)
    def lyr(s,Wh,ei,ej,a):
        e=F.leaky_relu(a(torch.cat([Wh[ei],Wh[ej]],1)).squeeze(1),.2)
        m=torch.full((Wh.shape[0],),-1e9).index_reduce_(0,ej,e,"amax",include_self=False)
        e=torch.exp(e-m[ej]); d=torch.zeros(Wh.shape[0]).index_add_(0,ej,e)
        al=e/(d[ej]+1e-9)
        return torch.zeros_like(Wh).index_add_(0,ej,Wh[ei]*al.unsqueeze(1))
    def forward(s,x,ei,ej,deg):
        h=F.relu(s.lyr(s.w1(x),ei,ej,s.a1)); h=s.do(h)
        h=F.relu(s.lyr(s.w2(h),ei,ej,s.a2))
        return s.o(h).squeeze(-1)

def train(cls,Xs,te_mask,seed=0,ep=150):
    torch.manual_seed(seed); ei,ej,deg,tr=edges(te_mask)
    Xt=torch.tensor(Xs,dtype=torch.float32); yt=torch.tensor(y,dtype=torch.float32)
    rng=np.random.RandomState(seed); p=rng.permutation(tr); nv=max(len(p)//5,10)
    val=torch.tensor(p[:nv]); fit=torch.tensor(p[nv:])
    m=cls(Xt.shape[1]); opt=torch.optim.Adam(m.parameters(),lr=5e-3,weight_decay=1e-2)
    best,st,pat=1e9,None,0
    for _ in range(ep):
        m.train(); opt.zero_grad(); F.mse_loss(m(Xt,ei,ej,deg)[fit],yt[fit]).backward(); opt.step()
        m.eval()
        with torch.no_grad(): v=F.mse_loss(m(Xt,ei,ej,deg)[val],yt[val]).item()
        if v<best-1e-5: best,st,pat=v,{k:t.clone() for k,t in m.state_dict().items()},0
        else:
            pat+=1
            if pat>40: break
    if st: m.load_state_dict(st)
    m.eval()
    with torch.no_grad(): return m(Xt,ei,ej,deg).numpy()[np.asarray(te_mask)]

res={k:[] for k in ("TabPFN","GCN","GAT")}; mae={k:[] for k in res}
for rep in range(N_REPEAT):
    pred={k:np.full(len(y),np.nan) for k in res}
    for f in np.array_split(np.random.RandomState(rep).permutation(np.unique(g)),N_FOLD):
        te=np.isin(g,f); tr=~te; sc=StandardScaler().fit(X[tr]); Xs=sc.transform(X)
        t0=time.time()
        from tabpfn import TabPFNRegressor
        pred["TabPFN"][te]=TabPFNRegressor(device="cpu",random_state=rep,n_estimators=2).fit(Xs[tr],y[tr]).predict(Xs[te])
        for nm,cls in (("GCN",GCN),("GAT",GAT)):
            pred[nm][te]=np.mean([train(cls,Xs,te,seed=s) for s in range(2)],axis=0)
        print("  fold done %4.0fs" % (time.time()-t0), flush=True)
    for k in res:
        m=np.isfinite(pred[k]); res[k].append(r2_score(y[m],pred[k][m]))
        mae[k].append(float(np.mean(np.abs(10**y[m]-10**pred[k][m]))))  # MPa
    print("repeat",rep,{k:round(v[-1],3) for k,v in res.items()},flush=True)
rows=[{"model":k,"r2":float(np.mean(v)),"r2_sd":float(np.std(v)),"mae_phys":float(np.mean(mae[k]))} for k,v in res.items()]
pd.DataFrame(rows).to_csv(os.path.join(TAB,"g0_extra_models.csv"),index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False))
