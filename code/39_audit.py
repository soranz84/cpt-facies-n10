"""Stage AI: independent audit of the headline numbers in paper/main.tex.

Read-only: writes only to analysis/out/audit/. Nothing in the paper or the
existing outputs is modified.

Sections
  A  counts behind every headline number
  B  fines content per facies: 455 grading subset vs all 5078 lab rows
  C  lithology percentages (78 / 84 / 348 layers)
  D  friction angle: shear-box subset vs combined, and the 30.5-39.5 claim
  E  run length against a shuffled-label null
  F  within-1 m window test of the facies as a predictor (+ permuted null)
  G  the spatial-IDW feature: is it a no-op?
  H  transfer to N-10.2: bootstrap CI on the local-vs-transfer ranking
  I  TU Graz: chance-corrected agreement and the gravel share
  J  k = 3..7 sensitivity: does the facies count change the conclusion?
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, cohen_kappa_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
RNG = 42
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")
AUD = os.path.join(OUT, "audit")
os.makedirs(AUD, exist_ok=True)

feat = pd.read_parquet(os.path.join(OUT, "features.parquet"))
lab_cpt = pd.read_parquet(os.path.join(OUT, "lab_cpt.parquet"))
mech_cpt = pd.read_parquet(os.path.join(OUT, "mech_cpt.parquet"))
ps_cpt = pd.read_parquet(os.path.join(OUT, "ps_cpt.parquet"))
geol = pd.read_parquet(os.path.join(OUT, "geol_facies.parquet"))
cent = pd.read_csv(os.path.join(TAB, "facies_centroids.csv"), index_col=0)

rep = {}
print("=" * 78)
print("A. counts behind the headline numbers")
print("=" * 78)
n_iv = len(feat)
n_grad = int(lab_cpt.fines.notna().sum())
n_phi = int((mech_cpt.get("phi_sb").notna() | mech_cpt.get("phi_tx").notna()).sum())
n_g0 = int(ps_cpt.G0.notna().sum())
n_lay = len(geol)
print(f"intervals                {n_iv:>8}   paper: 96754")
print(f"grading tests (fines)    {n_grad:>8}   paper: 455")
print(f"friction angles          {n_phi:>8}   paper: 142")
print(f"G0 measurements          {n_g0:>8}   paper: 1838")
print(f"described layers         {n_lay:>8}   paper: 348 (abstract) / 512 (Sec 4.3)")
print(f"sites in features        {feat.site.nunique():>8}   paper: 39 soundings / 38 locations")
print(f"locations (loca)         {feat.loca.nunique():>8}   paper: 30-31 locations in the CV")
rep["counts"] = dict(intervals=n_iv, grading=n_grad, phi=n_phi, g0=n_g0,
                     layers=n_lay, sites=feat.site.nunique())

fac = feat.groupby("facies").agg(n=("z", "size"), Qtn=("Qtn", "median"),
                                 Fr=("Fr", "median"), Ic=("Ic", "median"),
                                 z=("z", "median"))
fac["share_pct"] = 100 * fac.n / fac.n.sum()
print("\nfacies table as recomputed:")
print(fac.round(3).to_string())
print("share sum:", round(fac.share_pct.sum(), 2))
rep["facies_table"] = fac.round(4).to_dict()

print("\n" + "=" * 78)
print("B. fines per facies: 455 grading subset vs all lab rows")
print("=" * 78)
allrows = lab_cpt.groupby("facies").agg(n_all=("facies", "size"),
                                        fines_all=("fines", "median"))
grad = lab_cpt[lab_cpt.fines.notna() & (lab_cpt.samp_type_ok if "samp_type_ok" in
                                       lab_cpt.columns else True)]
grad = lab_cpt[lab_cpt.fines.notna()].groupby("facies").agg(
    n_grad=("facies", "size"), fines_grad=("fines", "median"))
cmp_b = allrows.join(grad)
print(cmp_b.round(2).to_string())
print("total rows behind the per-facies fines medians:", int(allrows.n_all.sum()))
print("total grading tests:", int(grad.n_grad.sum()))
rep["fines_by_facies"] = cmp_b.round(3).to_dict()

print("\n" + "=" * 78)
print("C. described lithology")
print("=" * 78)
print("layer names in geol_facies:", se := geol.lith.value_counts().head(12).to_dict())
for name, sel, target in [("clay", geol.lith == "clay", [1, 2]),
                          ("coarse sand", geol.lith == "coarse sand", [5, 6])]:
    s = geol[sel & geol.facies.notna()]
    by_count = s.facies.isin(target).mean()
    by_thick = s.loc[s.facies.isin(target), "thick"].sum() / s.thick.sum()
    print(f"{name:12} layers n={len(s):>4}  into F{target}: count {100*by_count:5.1f}%  "
          f"thickness {100*by_thick:5.1f}%")
print("paper: clay 78% into F1+F2; coarse sand 84% into F5+F6")
print("clay layers landing in F4 or F6 (paper says none):",
      int(((geol.lith == "clay") & geol.facies.isin([4, 6])).sum()))
rep["lithology"] = dict(n_layers=int(len(geol)),
                        n_layers_facies=int(geol.facies.notna().sum()))

print("\n" + "=" * 78)
print("D. friction angle per facies: shear box vs combined")
print("=" * 78)
mech_cpt["phi_comb"] = np.where(mech_cpt.phi_sb.notna(), mech_cpt.phi_sb, np.nan)
mech_cpt["phi_comb"] = mech_cpt[["phi_sb", "phi_tx"]].mean(axis=1)
d = mech_cpt.groupby("facies").agg(n=("facies", "size"),
                                   phi_sb=("phi_sb", "median"),
                                   phi_tx=("phi_tx", "median"),
                                   phi_mean=("phi_comb", "median"))
print(d.round(2).to_string())
print("paper: 'rises from 30.5 in F2 to 39.5 in F6' -> that is the shear-box column only")
print("combined column: F1 %.1f -> F6 %.1f" % (d.phi_mean.iloc[0], d.phi_mean.iloc[-1]))
rep["phi"] = d.round(3).to_dict()

print("\n" + "=" * 78)
print("E. run length against a shuffled-label null")
print("=" * 78)


def mean_run_per_site(frame, label="facies"):
    out = []
    for _, g in frame.groupby("site"):
        v = g.sort_values("z")[label].values
        if len(v) < 3:
            continue
        out.append(len(v) / (1 + np.sum(v[1:] != v[:-1])))
    return float(np.mean(out))


obs = mean_run_per_site(feat)
rng = np.random.RandomState(RNG)
null = []
groups = [g.sort_values("z").facies.values for _, g in feat.groupby("site")]
for _ in range(200):
    vals = []
    for v in groups:
        if len(v) < 3:
            continue
        vs = rng.permutation(v)          # shuffle the labels within the sounding
        vals.append(len(vs) / (1 + np.sum(vs[1:] != vs[:-1])))
    null.append(np.mean(vals))
null = np.array(null)
print(f"observed mean run length   {obs:8.2f} intervals = {obs*0.02:.2f} m")
print(f"shuffled-label null        {null.mean():8.2f} +- {null.std():.2f} intervals "
      f"= {null.mean()*0.02:.3f} +- {null.std()*0.02:.3f} m")
print(f"observed / null ratio      {obs/null.mean():8.2f}")
print("-> the facies are much more persistent along depth than a shuffle of their own")
print("   abundance produces; this is the null model the manuscript should report")
rep["run_length"] = dict(observed=obs, null_mean=float(null.mean()),
                         null_sd=float(null.std()), ratio=float(obs / null.mean()))

print("\n" + "=" * 78)
print("F. within-1 m window: does the facies still predict fines after the depth trend?")
print("=" * 78)
w = lab_cpt[lab_cpt.fines.notna()].copy()
w = w[w.facies.notna() & w.z.notna()]
w["y"] = np.log10(w.fines.values + 0.5)
w["locid"] = w.site.astype(str)


def r2_of(X, y):
    X1 = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    r = y - X1 @ beta
    return 1 - (r @ r) / ((y - y.mean()) @ (y - y.mean()))


out_f = {}
NPERM = 1000                              # p resolvable down to 1/NPERM (2026-12-23)
rng_f = np.random.RandomState(20261223)   # seeded: the permutations are reproducible
for width in (1.0, 2.0, 5.0, 10.0):
    w["win"] = w.locid + "_" + (w.z // width).astype(int).astype(str)
    nun = w.groupby("win").facies.transform("nunique")
    ws = w[nun >= 2].copy()
    print(f"\nwindow {width:4.1f} m: samples with >=2 facies in the window: {len(ws)} "
          f"({ws.win.nunique()} windows)")
    if len(ws) < 30:
        continue
    W = pd.get_dummies(ws.win, dtype=float).values
    Z = pd.get_dummies(ws.facies, dtype=float).values
    r2_win = r2_of(W, ws.y.values)
    d_r2 = r2_of(np.column_stack([W, Z]), ws.y.values) - r2_win
    nulls = []
    for _ in range(NPERM):
        sh = ws.groupby("win").facies.transform(
            lambda s: rng_f.permutation(s.values))
        Z2 = pd.get_dummies(pd.Series(sh.values), dtype=float).values
        nulls.append(r2_of(np.column_stack([W, Z2]), ws.y.values) - r2_win)
    nulls = np.array(nulls)
    p = float((nulls >= d_r2).mean())
    print(f"   partial R2 of facies after the window mean: {d_r2:6.3f}  "
          f"null {nulls.mean():6.3f} +- {nulls.std():.3f}  p={p:.3f}")
    out_f[f"window_{width:g}m"] = dict(n=len(ws), partial=float(d_r2), p=p,
                                       null_mean=float(nulls.mean()), null_sd=float(nulls.std()),
                                       n_perm=NPERM)

# within location, after a smooth depth trend
L = pd.get_dummies(w["locid"], dtype=float).values
zl = (w.z.values - w.z.mean()) / w.z.std()
P = np.column_stack([zl ** d for d in range(1, 6)])
Z = pd.get_dummies(w.facies, dtype=float).values
base = r2_of(np.column_stack([L, P]), w.y.values)
d_r2 = r2_of(np.column_stack([L, P, Z]), w.y.values) - base
nulls = []
for _ in range(NPERM):
    sh = w.groupby("locid").facies.transform(lambda s: rng_f.permutation(s.values))
    Z2 = pd.get_dummies(pd.Series(sh.values), dtype=float).values
    nulls.append(r2_of(np.column_stack([L, P, Z2]), w.y.values) - base)
nulls = np.array(nulls)
print(f"\nwithin location + 5th-order depth trend: partial R2 of facies {d_r2:6.3f} "
      f"| null {nulls.mean():6.3f} +- {nulls.std():.3f} | p={(nulls >= d_r2).mean():.3f}")
out_f["within_location_depth_spline"] = dict(n=len(w), partial=float(d_r2),
                                             p=float((nulls >= d_r2).mean()),
                                             null_mean=float(nulls.mean()),
                                             null_sd=float(nulls.std()), n_perm=NPERM)
rep["within_window"] = out_f

print("\n" + "=" * 78)
print("G. the spatial-IDW feature: is it a no-op?")
print("=" * 78)
sites = pd.read_csv(os.path.join(OUT, "cpt_sites.csv")).set_index("site")
xy = sites.assign(loca=sites.index.str.replace(r"_(CPT|SAM)$", "", regex=True))
xy = xy.groupby("loca")[["east", "north"]].median()
d1 = lab_cpt[lab_cpt.fines.notna()].merge(
    xy, left_on="site", right_index=True, how="left")
print("fines rows with coordinates:", int(d1.east.notna().sum()), "of", len(d1))
locs = d1.site.unique()
fold = locs[:len(locs) // 5]
te = d1.site.isin(fold).values
tr = ~te
# exactly as 14_models.py builds it: training column is filled with zeros
col_tr = np.zeros(tr.sum())
col_te = []
a = d1.loc[tr, ["east", "north", "z"]].values
for e, n, z in d1.loc[te, ["east", "north", "z"]].values:
    dd = np.hypot(a[:, 0] - e, a[:, 1] - n)
    m = (dd < 4000.0) & (np.abs(a[:, 2] - z) < 8.0)
    col_te.append(np.float64("nan") if not m.sum() else
                  np.average(d1.fines.values[tr][m], weights=1.0 / (dd[m] + 50.0) ** 2))
col_te = np.nan_to_num(np.array(col_te, dtype=float),
                       nan=float(np.median(d1.fines.values[tr])))
print(f"training column: min={col_tr.min():.1f} max={col_tr.max():.1f} "
      f"sd={col_tr.std():.1f}  -> zero variance, no tree can split on it")
print(f"test column    : min={col_te.min():.1f} max={col_te.max():.1f} sd={col_te.std():.1f}")
print("-> identical R2 for HGB and HGB+spatial IDW is a property of the code, "
      "not a finding about spatial information")
rep["idw"] = dict(train_sd=float(col_tr.std()), test_sd=float(col_te.std()),
                  test_min=float(col_te.min()), test_max=float(col_te.max()))

print("\n" + "=" * 78)
print("H. transfer to N-10.2: how firm is 'transfer beats local'?")
print("=" * 78)
tp = pd.read_csv(os.path.join(TAB, "transfer_per_location.csv"))
tr_ = json.load(open(os.path.join(TAB, "transfer_n102.json")))
print(tp.round(2).to_string(index=False))
print("\naggregate R2 on log10(fines+1), as in the paper: local %.2f, transfer %.2f, pooled %.2f"
      % (tr_["N-10.2 only (grouped CV)"]["r2_log"],
         tr_["N-10.1 -> N-10.2 (zero-shot)"]["r2_log"],
         tr_["N-10.1 + N-10.2 (grouped CV)"]["r2_log"]))
print("but mean absolute error: local %.2f pp, transfer %.2f pp, pooled %.2f pp"
      % (tr_["N-10.2 only (grouped CV)"]["mae"],
         tr_["N-10.1 -> N-10.2 (zero-shot)"]["mae"],
         tr_["N-10.1 + N-10.2 (grouped CV)"]["mae"]))
diff = tp.local.values - tp.transfer.values
rng = np.random.RandomState(RNG)
boot = np.array([np.mean(rng.choice(diff, len(diff), replace=True)) for _ in range(5000)])
print(f"\nper-location MAE, local minus transfer: mean {diff.mean():+.2f} pp, "
      f"95% bootstrap CI [{np.percentile(boot, 2.5):+.2f}, {np.percentile(boot, 97.5):+.2f}]")
print("negative = the local model has the lower error, i.e. transfer is worse at "
      f"{int((diff < 0).sum())} of {len(diff)} locations")
rep["transfer"] = dict(mae=dict(local=tr_["N-10.2 only (grouped CV)"]["mae"],
                                transfer=tr_["N-10.1 -> N-10.2 (zero-shot)"]["mae"],
                                pooled=tr_["N-10.1 + N-10.2 (grouped CV)"]["mae"]),
                       mae_diff_mean=float(diff.mean()),
                       mae_diff_ci=[float(np.percentile(boot, 2.5)),
                                    float(np.percentile(boot, 97.5))])

print("\n" + "=" * 78)
print("I. TU Graz: does the class ordering follow the described groups?")
print("=" * 78)
tz = json.load(open(os.path.join(TAB, "tugraz_transfer.json")))
comp = pd.DataFrame({int(k): v for k, v in tz["composition"].items()}).T.sort_index()
comp = comp.div(comp.sum(axis=1), axis=0)
comp.index = comp.index.astype(int)
comp.columns = comp.columns.astype(int)
# groups of Oberhollenzer et al. (2021), Data in Brief 34:106618, Table 3:
# 1 gravel, 2 organic soil, 3 organic sand, 4 gravelly sand, 5 silty sand, 6 sandy silt,
# 7 clay and silt. Groups 2 and 3 are organic and lie outside the grain-size sequence.
print("composition (rows = described group 1..7, cols = MC1..MC6):")
print((100 * comp).round(1).to_string())
mean_idx = comp.apply(lambda r: float(np.sum(r.values * np.arange(1, 7))), axis=1)
print("mean class index per group:", mean_idx.round(2).to_dict())
SEQ = [1, 4, 5, 6, 7]                     # coarse -> fine, organic groups excluded
pairs = [(a, b) for i, a in enumerate(SEQ) for b in SEQ[i + 1:]]
ok = sum(1 for a, b in pairs if mean_idx[a] > mean_idx[b])   # coarser group is stiffer
print(f"grain-size pairs in which the coarser group has the higher mean class index: "
      f"{ok}/{len(pairs)}")
soft = 100 * (comp[1] + comp[2])
print("share in MC1+MC2 per group [%]:", soft.round(0).to_dict())
print(f"per-basin majority accuracy range: {100*tz['accuracy_majority']:.0f}% overall")
pb = pd.read_csv(os.path.join(TAB, "graz_per_basin.csv"))
print(f"  across basins: {100*pb.acc.min():.0f}% to {100*pb.acc.max():.0f}%  "
      f"(paper says 39% to 70%)")
print(f"  share in F1+F2 across basins: {100*pb.shareF1F2.min():.0f}% to "
      f"{100*pb.shareF1F2.max():.0f}%  (paper says 22% to 82%)")
print(f"  basins in the CSV: {len(pb)}, basins in the paper's table: 6")
oc1 = comp.loc[1]
print(f"gravel (OC1) into F5+F6: {100*(oc1[5]+oc1[6]):.0f}% (paper says 40%, "
      f"which is the F6 column alone)")
oc7 = comp.loc[7]
print(f"clay-silt (OC7) into F1+F2: {100*(oc7[1]+oc7[2]):.0f}% (paper says 96%)")
rep["graz"] = dict(mean_class_index={int(k): float(v) for k, v in mean_idx.items()},
                   ordered_pairs=ok, n_pairs=len(pairs),
                   share_mc1_mc2={int(k): float(v) for k, v in soft.items()},
                   acc_min=float(pb.acc.min()), acc_max=float(pb.acc.max()),
                   share_min=float(pb.shareF1F2.min()), share_max=float(pb.shareF1F2.max()),
                   gravel_f5f6=float(oc1[5] + oc1[6]))

print("\n" + "=" * 78)
print("J. k = 3..7: does the number of facies change the conclusion?")
print("=" * 78)
X = np.column_stack([np.log10(feat.Qtn.values), feat.Fr.values])
sc = StandardScaler().fit(X)
Xs = sc.transform(X)
g6 = feat.facies.values
rows = []
for k in (3, 4, 5, 6, 7):
    gm = GaussianMixture(n_components=k, covariance_type="full", n_init=5,
                          random_state=RNG).fit(Xs)
    lab = gm.predict(Xs)
    ari = adjusted_rand_score(g6, lab) if k != 6 else 1.0
    # assign the lab_cpt rows by the same centroids
    Z = lab_cpt[["Qtn", "Fr"]].values.astype(float)
    m = np.isfinite(Z).all(axis=1) & (Z[:, 0] > 0) & (Z[:, 1] > 0)
    Zs = sc.transform(np.column_stack([np.log10(np.maximum(Z[m, 0], 1e-3)), Z[m, 1]]))
    d = gm._estimate_weighted_log_prob(Zs).argmax(axis=1)
    sub = lab_cpt[m]
    if k == 6:                       # k = 6 is the published partition itself
        d = np.asarray(sub.facies.values, dtype=float)
    y = np.log10(sub.fines.values + 0.5)
    ok = np.isfinite(y) & sub.facies.notna()
    d, y, loc, ic = d[ok], y[ok], sub.site.values[ok], sub.Ic.values[ok]
    # leave-one-location-out R2, categorical k versus continuous Ic
    def loo_cat(d, y, loc):
        p = np.empty(len(y))
        for L in np.unique(loc):
            te = loc == L
            mu = pd.Series(y[~te]).groupby(pd.Series(d[~te])).mean()
            p[te] = pd.Series(d[te]).map(mu).fillna(np.mean(y[~te])).values
        return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)

    def loo_lin(x, y, loc):
        p = np.empty(len(y))
        for L in np.unique(loc):
            te = loc == L
            b = np.polyfit(x[~te], y[~te], 1)
            p[te] = np.polyval(b, x[te])
        return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)

    rows.append(dict(k=k, ari_vs_k6=round(ari, 3),
                      r2_categorical=round(loo_cat(d, y, loc), 3),
                      r2_linear_Ic=round(loo_lin(ic, y, loc), 3)))
    print(f"k={k}  ARI vs k=6 {ari:5.3f}   LOO R2 fines: k categories "
          f"{loo_cat(d, y, loc):6.3f} | linear on Ic {loo_lin(ic, y, loc):6.3f}")
jt = pd.DataFrame(rows)
jt.to_csv(os.path.join(AUD, "k_sensitivity.csv"), index=False)
rep["k_sensitivity"] = rows

print("\n" + "=" * 78)
print("K. facies as a predictor of the friction angle (leave-one-location-out)")
print("=" * 78)
mm = pd.read_parquet(os.path.join(OUT, "mech_cpt.parquet"))
mm = mm[mm.get("phi_all").notna() & mm.facies.notna()].copy()
yy, loc = mm.phi_all.values, mm.site.values
zn = pd.cut(mm.Ic.values, [0, 1.31, 2.05, 2.60, 2.95, 3.60, 9], labels=False)


def loo_cat2(lab):
    p = np.empty(len(yy))
    for L in np.unique(loc):
        te = loc == L
        mu = pd.Series(yy[~te]).groupby(pd.Series(lab[~te])).mean()
        p[te] = pd.Series(lab[te]).map(mu).fillna(yy[~te].mean()).values
    return 1 - np.sum((yy - p) ** 2) / np.sum((yy - yy.mean()) ** 2)


def loo_lin2(x):
    p = np.empty(len(yy))
    for L in np.unique(loc):
        te = loc == L
        b = np.polyfit(x[~te], yy[~te], 1)
        p[te] = np.polyval(b, x[te])
    return 1 - np.sum((yy - p) ** 2) / np.sum((yy - yy.mean()) ** 2)


phi_pred = dict(n=len(mm), facies=round(loo_cat2(mm.facies.values), 3),
                chart_zones=round(loo_cat2(zn), 3),
                linear_Ic=round(loo_lin2(mm.Ic.values), 3),
                linear_logQtn=round(loo_lin2(np.log10(mm.Qtn.values)), 3))
print(phi_pred)
rep["phi_predictor"] = phi_pred

print("\n" + "=" * 78)
print("summary written to analysis/out/audit/")
print("=" * 78)
json.dump(rep, open(os.path.join(AUD, "audit.json"), "w"), indent=2, default=float)
print("done")
