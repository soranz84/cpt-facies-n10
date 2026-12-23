"""K-means versus the Gaussian mixture: stability, partition agreement, external validity."""
import os, sys, warnings
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out"); TAB = os.path.join(OUT, "tables")
rs = np.random.RandomState(0)

f = pd.read_parquet(os.path.join(OUT, "features.parquet"))
X = np.column_stack([np.log10(f.Qtn.values), np.log10(np.clip(f.Fr.values, 0.1, None))])
Xs = StandardScaler().fit_transform(X)
sub = rs.choice(len(Xs), 30000, replace=False)

def stability(make, k=6, nboot=8, n=20000):
    val = rs.choice(len(Xs), 8000, replace=False)
    labs = []
    for s in range(nboot):
        idx = np.random.RandomState(1000+s).choice(len(Xs), n, replace=False)
        m = make(k, s).fit(Xs[idx])
        labs.append(m.predict(Xs[val]))
    aris = [adjusted_rand_score(a, b) for i, a in enumerate(labs) for b in labs[i+1:]]
    return float(np.mean(aris))

km = lambda k, s: KMeans(n_clusters=k, n_init=10, random_state=s)
gm = lambda k, s: GaussianMixture(n_components=k, covariance_type="full", n_init=3, random_state=s)

# --- K selection for K-means (elbow and silhouette)
print("K   inertia      silhouette(K-means)  silhouette(GMM)")
rows=[]
for k in range(2, 11):
    m = KMeans(n_clusters=k, n_init=10, random_state=0).fit(Xs)
    sil = silhouette_score(Xs[sub], m.labels_[sub])
    g = GaussianMixture(n_components=k, covariance_type="full", n_init=3, random_state=0).fit(Xs)
    silg = silhouette_score(Xs[sub], g.predict(Xs[sub]))
    print(f"{k:2d}  {m.inertia_:11.0f}  {sil:8.3f}            {silg:8.3f}")
    rows.append(dict(k=k, inertia=float(m.inertia_), sil_kmeans=float(sil), sil_gmm=float(silg)))

# --- K=6 comparison
km6 = KMeans(n_clusters=6, n_init=20, random_state=0).fit(Xs)
gm6 = GaussianMixture(n_components=6, covariance_type="full", n_init=10, random_state=0).fit(Xs)
lab_km, lab_gm = km6.labels_, gm6.predict(Xs)
ari = adjusted_rand_score(lab_gm, lab_km)
st_km = stability(km); st_gm = stability(gm)
print(f"\nARI(GMM, K-means) = {ari:.3f}")
print(f"bootstrap stability: K-means {st_km:.3f} | GMM {st_gm:.3f}")
print(f"silhouette:          K-means {silhouette_score(Xs[sub], lab_km[sub]):.3f} | "
      f"GMM {silhouette_score(Xs[sub], lab_gm[sub]):.3f}")

def runlen(lab):
    f2 = f.assign(lab=lab).sort_values("z")
    rl = [len(g)/(1+np.sum(g.lab.values[1:] != g.lab.values[:-1]))*0.02
          for _, g in f2.groupby("site")]
    return float(np.mean(rl))
print(f"mean run length:     K-means {runlen(lab_km):.3f} m | GMM {runlen(lab_gm):.3f} m")

# --- external validity: LOO categorical predictor for phi (same test as the paper)
m = pd.read_parquet(os.path.join(OUT, "mech_cpt.parquet")).dropna(subset=["phi_all", "Qtn", "Fr"])
def loo_cat(labels, vals, groups):
    pred = np.full(len(vals), np.nan)
    for gset in np.unique(groups):
        te = groups == gset; tr = ~te
        mu = pd.Series(vals[tr]).groupby(labels[tr]).mean()
        pred[te] = pd.Series(labels[te]).map(mu).fillna(vals[tr].mean()).values
    ok = np.isfinite(pred)
    return 1 - np.sum((vals[ok]-pred[ok])**2)/np.sum((vals[ok]-vals[ok].mean())**2)
# assign K-means labels to the phi samples: recompute on the mech samples themselves
Xm = StandardScaler().fit(X).transform(np.column_stack([np.log10(m.Qtn.values), np.log10(np.clip(m.Fr.values,.1,None))]))
km_lab_m = km6.predict(Xm)
gm_lab_m = gm6.predict(Xm)
print(f"LOO R2 of phi from K-means facies: {loo_cat(km_lab_m, m.phi_all.values, m.site.values):+.3f}")
print(f"LOO R2 of phi from GMM facies    : {loo_cat(gm_lab_m, m.phi_all.values, m.site.values):+.3f}")

pd.DataFrame(rows).to_csv(os.path.join(TAB,"kmeans_selection.csv"), index=False)
pd.DataFrame([dict(ari=ari, stab_kmeans=st_km, stab_gmm=st_gm,
                   runlen_kmeans=runlen(lab_km), runlen_gmm=runlen(lab_gm))]).to_csv(
    os.path.join(TAB,"kmeans_vs_gmm.csv"), index=False)
print("\nwrote tables/kmeans_selection.csv and kmeans_vs_gmm.csv")

# ---- restart check (2026-12-22): does K-means reach a better optimum with 200 restarts than 20?
# Done on both feature sets the paper reports: log Qtn with linear Fr (as 02_cluster.py) and
# both axes logarithmic (as above). The paper's sentence on 20 vs 200 restarts reads from here.
import json
f_lin = np.column_stack([np.log10(f.Qtn.values), f.Fr.values])
Xl = StandardScaler().fit_transform(f_lin)
restarts = {}
for name, Z in (("linear_Fr", Xl), ("log_Fr", Xs)):
    i20 = KMeans(n_clusters=6, n_init=20, random_state=0).fit(Z).inertia_
    i200 = KMeans(n_clusters=6, n_init=200, random_state=0).fit(Z).inertia_
    restarts[name] = {"inertia_20": float(i20), "inertia_200": float(i200),
                      "improvement_pct": float(100 * (i20 - i200) / i20)}
    print(f"K-means restarts {name}: 20 -> {i20:.2f}, 200 -> {i200:.2f}, "
          f"improvement {restarts[name]['improvement_pct']:.4f}%")
json.dump(restarts, open(os.path.join(TAB, "kmeans_restarts.json"), "w"), indent=2)
