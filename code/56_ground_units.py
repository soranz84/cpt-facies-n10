"""Ground units from the mechanical-class logs.

1. Class proportions of every sounding in 0.5 m depth bins (bins with fewer than five
   readings count as gaps).
2. Units defined by their class mixture: M ordered units with one mixture vector each,
   fitted jointly over all soundings ("stratigraphic k-means"). Each sounding is cut by
   dynamic programming into the units in fixed top-down order; a unit may be absent
   (pinch-out) at a cost LAM per skipped unit. Centres and cuts are iterated to a fixed
   point.
3. Unit parameters: class-share-weighted means of the class medians of Table tab:lib
   (geometric mean for the permeability).
4. Leave-one-sounding-out tests, with the unit mixtures refitted without the held-out
   sounding: (i) unit boundaries from IDW (power 2), the nearest sounding and the site
   median; (ii) class proportions predicted by M = 1 to 6 units at site-median depths and
   by the plain depth profile of class shares.
5. Distance of the unit boundaries to the nearest boundary of the logged borehole layers
   at the same location, against random depths.

Writes tables/ground_units.csv, ground_boundaries.csv and ground_loo.json.
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")

M = 4          # number of units
B = 0.5        # bin size [m]
LAM = 2.0      # cost of a missing unit
MIN_READ = 5   # readings per bin

hl = pd.read_parquet(os.path.join(OUT, "hmm_layers.parquet"))      # 53_hmm_layers.py
sites = pd.read_csv(os.path.join(OUT, "cpt_sites.csv")).set_index("site")
lib = pd.read_csv(os.path.join(TAB, "material_library.csv")).set_index("facies")
# tops of the logged borehole layers: from the raw database, else from the deposited extract
AGS = os.path.join(ROOT, "data", "N-10.1", "gdf", "GeoDin_DB_N10-1_final_rev1_20241030.AGS")
TOPS = os.path.join(OUT, "geol_tops.csv")
if os.path.exists(AGS):
    from ags import read_ags
    geo = pd.DataFrame(read_ags(AGS)["GEOL"]["rows"])
    geo["top"] = pd.to_numeric(geo.GEOL_TOP, errors="coerce")
    geo["loca"] = geo.LOCA_ID.str.extract(r"(N10_[0-9]+[a-z]?)")[0]
    geo.loc[geo.top > 0, ["loca", "top"]].to_csv(TOPS, index=False)
geo = pd.read_csv(TOPS)
gtop = geo.groupby("loca").top.apply(np.array)



def props(g):
    b = np.floor(g.z.values / B).astype(int)
    P = np.zeros((b.max() + 1, 6))
    np.add.at(P, (b, g.facies.values - 1), 1)
    n = P.sum(1)
    ok = n >= MIN_READ
    P[ok] /= n[ok][:, None]
    return P, ok


D = {}
for s, g in hl.groupby("site"):
    P, ok = props(g.sort_values("z"))
    if ok.sum() >= 20 and g.z.max() >= 30:
        D[s] = (P, ok)


def fit_one(P, ok, C):
    n, M = len(P), len(C)
    cost = np.where(ok[:, None], ((P[:, None, :] - C[None]) ** 2).sum(2), 0.0)
    F = np.full((n + 1, M), np.inf)
    F[0, :] = LAM * np.arange(M)
    bt = np.zeros((n + 1, M), int)
    for i in range(1, n + 1):
        for m in range(M):
            best, arg = F[i - 1, m], m
            if i > 1:
                for k in range(m):
                    v = F[i - 1, k] + LAM * (m - k - 1)
                    if v < best:
                        best, arg = v, k
            F[i, m] = best + cost[i - 1, m]
            bt[i, m] = arg
    m = int(np.argmin(F[n]))
    lab = np.zeros(n, int)
    for i in range(n, 0, -1):
        lab[i - 1] = m
        m = bt[i, m]
    return lab, F[n].min()


def fit(M=M, keys=None, iters=50):
    DD = {s: D[s] for s in (keys if keys is not None else D)}
    allP = np.vstack([P[ok] for P, ok in DD.values()])
    allz = np.concatenate([np.where(ok)[0] * B for P, ok in DD.values()])
    if M == 1:
        C = allP.mean(0, keepdims=True)
        return C, {s: np.zeros(len(P), int) for s, (P, ok) in DD.items()}
    q = np.quantile(allz, np.linspace(0, 1, M + 1))
    C = np.array([allP[(allz >= q[k]) & (allz <= q[k + 1])].mean(0) for k in range(M)])
    for _ in range(iters):
        labs = {s: fit_one(P, ok, C)[0] for s, (P, ok) in DD.items()}
        num, den = np.zeros_like(C), np.zeros(M)
        for s, (P, ok) in DD.items():
            for m in range(M):
                sel = (labs[s] == m) & ok
                num[m] += P[sel].sum(0)
                den[m] += sel.sum()
        Cn = np.where(den[:, None] > 0, num / np.maximum(den, 1)[:, None], C)
        if np.allclose(Cn, C, atol=1e-7):
            break
        C = Cn
    return C, labs


C, labs = fit()

# ---- unit table: mixture and weighted parameters
def wmean(col, logscale=False):
    v = lib[col].reindex(range(1, 7)).values.astype(float)
    out = []
    for p in C:
        ok = np.isfinite(v)
        w = p[ok] / p[ok].sum()
        out.append(10 ** (w @ np.log10(v[ok])) if logscale else w @ v[ok])
    return out


units = pd.DataFrame(C * 100, columns=[f"MC{k}" for k in range(1, 7)])
units.index = [f"U{m + 1}" for m in range(M)]
units["mean_class"] = C @ np.arange(1, 7)
units["gamma"] = wmean("gamma")
units["phi"] = wmean("phi")
units["c"] = wmean("c")
units["E50"] = wmean("E50")
units["G0"] = wmean("G0")
units["k"] = wmean("k", logscale=True)
units["nu"] = wmean("nu")

# ---- boundaries per sounding: top of unit k = first data bin assigned to a unit >= k
rows = []
for s, (P, ok) in D.items():
    l = labs[s]
    r = {"site": s, "east": sites.loc[s, "east"], "north": sites.loc[s, "north"],
         "zmax": np.where(ok)[0].max() * B + B}
    for k in range(1, M):
        idx = np.where((l >= k) & ok)[0]
        r[f"b{k}"] = idx[0] * B if len(idx) else np.nan        # nan: sounding ends above
    for m in range(M):
        r[f"thick_U{m + 1}"] = ((l == m) & ok).sum() * B
    rows.append(r)
bd = pd.DataFrame(rows)
thick = bd[[f"thick_U{m + 1}" for m in range(M)]]
units["present_share"] = (thick > 0).mean().values
units["mean_thickness_m"] = thick.mean().values
units["median_top_m"] = [0.0] + [float(np.nanmedian(bd[f"b{k}"])) for k in range(1, M)]

# ---- leave-one-sounding-out tests; the unit mixtures are refitted without the held-out sounding
def tops(lab, ok, M):
    out = []
    for k in range(1, M):
        idx = np.where((lab >= k) & ok)[0]
        out.append(idx[0] * B if len(idx) else np.nan)
    return np.array(out)


names = list(D)
xy = bd[["east", "north"]].values / 1000.0
loo_err = {"IDW": [], "nearest sounding": [], "site median": []}
curve, per_sounding = {}, {}
for Mk in range(1, 7):
    sse = []
    for i, s in enumerate(names):
        others = names[:i] + names[i + 1:]
        Ck, labk = fit(Mk, others)
        P, ok = D[s]
        z = np.arange(len(P)) * B
        if Mk > 1:
            tb = np.array([tops(labk[o], D[o][1], Mk) for o in others])
            med_k = np.nanmedian(tb, axis=0)
            u = np.searchsorted(med_k, z, side="right")
        else:
            u = np.zeros(len(P), int)
        sse.append(((P[ok] - Ck[u[ok]]) ** 2).sum(1).mean())
        if Mk == M:                       # boundary interpolation test
            own = tops(fit_one(P, ok, Ck)[0], ok, M)
            o_idx = [names.index(o) for o in others]
            d = np.maximum(np.hypot(*(xy[o_idx] - xy[i]).T), 0.05)
            for k in range(M - 1):
                if not np.isfinite(own[k]):
                    continue
                v, f = tb[:, k], np.isfinite(tb[:, k])
                loo_err["IDW"].append((k, abs((v[f] / d[f] ** 2).sum() / (1 / d[f] ** 2).sum() - own[k])))
                loo_err["nearest sounding"].append((k, abs(v[f][np.argmin(d[f])] - own[k])))
                loo_err["site median"].append((k, abs(np.median(v[f]) - own[k])))
    curve[Mk] = float(np.mean(sse))
    per_sounding[Mk] = np.array(sse)
    print(f"M={Mk}: leave-one-out error of the class proportions {curve[Mk]:.4f}", flush=True)
loo = {}
for n, r in loo_err.items():
    r = np.array(r)
    loo[n] = {f"b{k + 1}": float(r[r[:, 0] == k, 1].mean()) for k in range(M - 1)}
    loo[n]["all"] = float(r[:, 1].mean())

# depth profile without units: mean class proportions of the other soundings in every bin
dp = []
for i, s in enumerate(names):
    P, ok = D[s]
    acc, cnt = np.zeros((len(P), 6)), np.zeros(len(P))
    for o in names[:i] + names[i + 1:]:
        Q, okq = D[o]
        m = min(len(P), len(Q))
        acc[:m][okq[:m]] += Q[:m][okq[:m]]
        cnt[:m] += okq[:m]
    sel = ok & (cnt > 0)
    pr = acc / np.maximum(cnt, 1)[:, None]
    dp.append(((P[sel] - pr[sel]) ** 2).sum(1).mean())
diff = per_sounding[M] - per_sounding[2]

# ---- check against the logged borehole layers at the same location
rng = np.random.default_rng(0)
dist, dist_rand = [], []
for s in names:
    loca = s.replace("_CPT", "").replace("_SAM", "")
    if loca not in gtop.index:
        continue
    g = gtop[loca]
    for v in bd.set_index("site").loc[s, [f"b{k}" for k in range(1, M)]].values:
        if np.isfinite(v) and 0 < v <= g.max():
            dist.append(np.abs(g - v).min())
            r = rng.uniform(0, g.max(), 2000)
            dist_rand.append(np.abs(g[None, :] - r[:, None]).min(1).mean())
summary = {"M": M, "bin_m": B, "lam": LAM, "n_soundings": len(D),
           "boundary_median_m": {f"b{k}": float(np.nanmedian(bd[f"b{k}"])) for k in range(1, M)},
           "boundary_sd_m": {f"b{k}": float(np.nanstd(bd[f"b{k}"])) for k in range(1, M)},
           "loo_mae_m": loo,
           "loo_proportion_error_by_M": curve,
           "loo_proportion_error_depth_profile": float(np.mean(dp)),
           "paired_vs_best": {str(k): {"mean": float((per_sounding[k] - per_sounding[min(curve, key=curve.get)]).mean()),
                                        "se": float((per_sounding[k] - per_sounding[min(curve, key=curve.get)]).std(ddof=1) / np.sqrt(len(names)))}
                               for k in curve},
           "paired_M_vs_2": {"mean": float(diff.mean()),
                             "se": float(diff.std(ddof=1) / np.sqrt(len(diff))),
                             "n_better": int((diff < 0).sum()), "n": int(len(diff))},
           "driller_check": {"n_boundaries": len(dist),
                             "median_distance_m": float(np.median(dist)),
                             "median_distance_random_m": float(np.median(dist_rand))},
           "nn_distance_km_median": float(np.median(
               [np.sort(np.hypot(*(xy - xy[i]).T))[1] for i in range(len(xy))]))}

units.to_csv(os.path.join(TAB, "ground_units.csv"), float_format="%.4g")
bd.to_csv(os.path.join(TAB, "ground_boundaries.csv"), index=False)
# per-bin labels for the figure
lab_rows = []
for s, (P, ok) in D.items():
    for i in np.where(ok)[0]:
        lab_rows.append((s, i * B, int(labs[s][i]) + 1))
pd.DataFrame(lab_rows, columns=["site", "z", "unit"]).to_csv(
    os.path.join(TAB, "ground_unit_bins.csv"), index=False)
json.dump(summary, open(os.path.join(TAB, "ground_loo.json"), "w"), indent=2)
print(units.round(2).to_string())
print(json.dumps(summary, indent=2))

# ---- LaTeX table of the units
NAME = ["very dense sand", "transition", "dense sand", "interbedded soft unit"]
lines = [r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{@{}lrrrrrrrrrrrrrr@{}}", r"\toprule",
         r" & \multicolumn{6}{c}{share of the class [\%]} & & \multicolumn{7}{c}{weighted parameters} \\",
         r"\cmidrule(lr){2-7}\cmidrule(l){9-15}",
         r"unit & MC1 & MC2 & MC3 & MC4 & MC5 & MC6 & top [m] & "
         r"$\gamma$ [kN/m$^3$] & $\varphi'$ [°] & $c'$ [kPa] & $E_{50}^{ref}$ [MPa] & $G_0$ [MPa] & $k$ [m/s] & $\nu$ \\",
         r"\midrule"]
for m, (u, r) in enumerate(units.iterrows()):
    e = int(np.floor(np.log10(r.k)))
    shares = " & ".join(f"{r[f'MC{k}']:.0f}" for k in range(1, 7))
    lines.append(f"{u} & {shares} & {r.median_top_m:.0f} & {r.gamma:.1f} & "
                 f"{r.phi:.1f} & {r.c:.1f} & {r.E50:.1f} & {r.G0:.0f} & "
                 f"${r.k / 10 ** e:.1f}\\times10^{{{e}}}$ & {r.nu:.2f} \\\\")
lines += [r"\bottomrule", r"\end{tabular}", "}"]
open(os.path.join(ROOT, "paper", "tab_units.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("wrote paper/tab_units.tex")
