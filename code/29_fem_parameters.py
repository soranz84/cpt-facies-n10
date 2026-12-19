"""Stage O: complete the FEM parameter set from the raw element-test records.

1. Drained Poisson's ratio from the CID volumetric strain:
       eps_rad = (eps_vol - eps_ax) / 2   ->   nu = -eps_rad / eps_ax
   evaluated as a secant over the first part of the test and reported per unit.
2. Modulus degradation G/G0 from the direct simple shear curves:
       G = tau / gamma  ->  normalised by the small-strain value, sampled at fixed
   shear strains and fitted with G/G0 = 1 / (1 + (gamma/gamma_ref)^a).
"""
import glob
import json
import os
import re

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SM = os.path.join(ROOT, "data", "N-10.1", "sm")
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")
UNITS = [(0, 15, "U1"), (15, 35, "U2"), (35, 55, "U3"), (55, 70, "U4"), (70, 90, "U5")]


def unit_of(z):
    for a, b, u in UNITS:
        if a <= z < b:
            return u
    return None


def num(s):
    return pd.to_numeric(s, errors="coerce")


# ------------------------------------------------------------------ 1. nu from CID
rows = []
for f in sorted(glob.glob(os.path.join(SM, "N-10-01_CID", "0_Asciis", "*.csv"))):
    m = re.search(r"N10_(\d+[a-z]?)_([\d.]+)_", os.path.basename(f))
    if not m:
        continue
    z = float(m.group(2))
    d = pd.read_csv(f, low_memory=False)
    res = {}
    for st in ("1", "2", "3"):
        ea = num(d.get(f"STRAIN.{st}"))
        ev = num(d.get(f"VOLSTR.{st}"))
        ok = ea.notna() & ev.notna()
        if ok.sum() < 20:
            continue
        ea, ev = ea[ok].values, ev[ok].values
        # secant over the early linear part, small strains only (drained sand)
        sel = (ea > 0.02) & (ea <= max(0.3, np.nanpercentile(ea, 20)))
        if sel.sum() < 8:
            continue
        nu_s = float(np.median((1.0 - ev[sel] / ea[sel]) / 2.0))
        if -0.2 < nu_s < 0.49:
            res[f"nu_s{st}"] = nu_s
    if res:
        rows.append({"site": m.group(1), "z": z,
                     "nu": float(np.nanmedian(list(res.values())))})
nu = pd.DataFrame(rows)
nu["unit"] = nu.z.map(unit_of)
print("CID tests with a usable nu:", len(nu), " median nu =", round(nu.nu.median(), 3))
print(nu.groupby("unit").nu.agg(["count", "median"]).round(3).to_string())

# ------------------------------------------------------- 2. G/G0 from the DSS
GAM = np.array([0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0])   # per cent
curves = []
for f in sorted(glob.glob(os.path.join(SM, "N-10-01_DSS", "0_Asciis", "*.csv"))):
    m = re.search(r"N10_(\d+[a-z]?)_([\d.]+)_", os.path.basename(f))
    if not m:
        continue
    d = pd.read_csv(f, low_memory=False)
    ga = ta = None
    for sc, sx in (("Stat1ShrStrain", "Stat1ShrStress"),
                   ("Pld1ShrStrain", "Pld1ShrStress"),
                   ("Cyc1ShrStrain", "Cyc1ShrStress")):
        if sc in d and sx in d:
            a, b = num(d[sc]), num(d[sx])
            if (a.notna() & b.notna()).sum() >= 15:
                ga, ta = a, b
                break
    if ga is None:
        continue
    ok = ga.notna() & ta.notna() & (ga.abs() > 0) & (ta.abs() > 0)
    if ok.sum() < 15:
        continue
    g = np.abs(ga[ok].values)
    t = np.abs(ta[ok].values)
    order = np.argsort(g)
    g, t = g[order], t[order]
    G = t / (g / 100.0)                    # tau [kPa] / engineering shear strain
    low = g <= 1.0
    g0 = float(np.max(G[low])) if low.any() else float(np.max(G))   # Gmax plateau
    if not np.isfinite(g0) or g0 <= 0:
        continue
    interp = np.clip(np.interp(GAM, g, G / g0, left=np.nan, right=np.nan), 0.02, 1.05)
    curves.append(pd.DataFrame([{"site": m.group(1), "z": float(m.group(2)),
                                 **{f"g{gam:g}": v for gam, v in zip(GAM, interp)}}]))
gg = pd.concat(curves, ignore_index=True) if curves else pd.DataFrame()
gg["unit"] = gg.z.map(unit_of) if len(gg) else None
print("\nDSS curves:", len(gg))
if len(gg):
    print(gg.groupby("unit")[[f"g{x:g}" for x in GAM]].median().round(3).to_string())
    # fit  G/G0 = 1/(1+(gamma/gamma_ref)^a)  on the pooled curve
    from scipy.optimize import curve_fit

    def model(x, gref, a):
        return 1.0 / (1.0 + (x / gref) ** a)

    xs, ys = [], []
    for _, r in gg.iterrows():
        for gam in GAM:
            v = r[f"g{gam:g}"]
            if np.isfinite(v) and 0 < v <= 1.1:
                xs.append(gam); ys.append(v)
    try:
        popt, _ = curve_fit(model, np.array(xs), np.array(ys), p0=[0.1, 0.9],
                            bounds=([1e-3, 0.3], [10, 2.0]), maxfev=20000)
        fit = {"gamma_ref_pct": float(popt[0]), "exponent": float(popt[1]),
               "n_points": len(xs)}
    except Exception as e:
        fit = {"error": str(e)}
    print("\ndegradation fit:", fit)

summary = {
    "nu": {"n": int(len(nu)), "median": float(nu.nu.median()),
           "p10": float(nu.nu.quantile(0.10)), "p90": float(nu.nu.quantile(0.90)),
           "by_unit": {k: {"n": int(v), "median": float(m)}
                       for k, (v, m) in nu.groupby("unit").nu.agg(["count", "median"]).iterrows()}},
    "G": {"n_curves": int(len(gg)),
          "by_unit": {k: {c: float(v) for c, v in row.items()}
                      for k, row in gg.groupby("unit")[[f"g{x:g}" for x in GAM]].median().iterrows()},
          "fit": fit},
}
with open(os.path.join(TAB, "fem_parameters.json"), "w") as fh:
    json.dump(summary, fh, indent=2)
nu.to_csv(os.path.join(TAB, "nu_cid.csv"), index=False)
gg.to_csv(os.path.join(TAB, "gg0_dss.csv"), index=False)
print("\nwrote fem_parameters.json")
