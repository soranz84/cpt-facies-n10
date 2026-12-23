"""Sensitivity of the laboratory-CPT depth pairing to the window half-width.

05_lab.py and 08_mech.py pair each laboratory sample with the CPT readings within
+-0.35 m of its depth (05: if fewer than three readings, the three nearest within 1 m;
08: no fallback). This script repeats both pairings for several half-widths and
recomputes, leave-one-location-out, the predictor test of Table 3 for the fines content
and the friction angle, plus the per-class medians the text quotes. Nothing published
is overwritten.

    python analysis/50_window_sensitivity.py
-> analysis/out/tables/window_sensitivity.csv
"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")
WINDOWS = [0.15, 0.25, 0.35, 0.50, 1.00]

feat = pd.read_parquet(os.path.join(OUT, "features.parquet"))
feat["loca"] = feat.site.str.replace(r"_(CPT|SAM)$", "", regex=True)
cpt = {k: v for k, v in feat.groupby("loca")}

lab = pd.read_parquet(os.path.join(OUT, "lab.parquet"))
lab = lab[lab.fines.notna()].copy()

# the soil-mechanics samples before their CPT join: run 08_mech.py up to that point
src = open(os.path.join(ROOT, "analysis", "08_mech.py"), encoding="utf-8").read()
cut = src.index("# ------------------------------------------------------------------- join CPT")
ns = {"__file__": os.path.join(ROOT, "analysis", "08_mech.py"), "__name__": "x"}
exec(compile(src[:cut], "08_mech_prejoin", "exec"), ns)
mech = ns["mech"]
mech = mech[mech.phi_all.notna()].copy()


def pair(samples, tol, fallback):
    rows = []
    for i, r in samples.iterrows():
        d = cpt.get(r.site)
        if d is None or not np.isfinite(r.z):
            continue
        dd = d[(d.z - r.z).abs() <= tol]
        if len(dd) < 3:
            if not fallback:
                continue
            dd = d.iloc[np.argsort((d.z - r.z).abs())[:3]]
            if (dd.z - r.z).abs().min() > 1.0:
                continue
        rows.append({"idx": i, "Qtn": dd.Qtn.median(), "Ic": dd.Ic.median(),
                     "facies": dd.facies.mode().iloc[0]})
    m = pd.DataFrame(rows).set_index("idx")
    out = samples.join(m, how="inner")
    return out[out.Qtn.notna() & out.Ic.notna()]


def loo(df, y):
    loc = df.site.astype(str).values

    def cat(labels):
        p = np.empty(len(y))
        for L in np.unique(loc):
            te = loc == L
            mu = pd.Series(y[~te]).groupby(pd.Series(labels[~te])).mean()
            p[te] = pd.Series(labels[te]).map(mu).fillna(y[~te].mean()).values
        return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)

    def lin(x):
        p = np.empty(len(y))
        for L in np.unique(loc):
            te = loc == L
            b = np.polyfit(x[~te], y[~te], 1)
            p[te] = np.polyval(b, x[te])
        return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)

    z = np.asarray(pd.cut(df.Ic.values, [0, 1.31, 2.05, 2.60, 2.95, 3.60, 9], labels=False), float)
    return dict(classes=cat(np.asarray(df.facies, float)), zones=cat(z),
                Ic=lin(df.Ic.values), logQtn=lin(np.log10(df.Qtn.values)))


res = []
for tol in WINDOWS:
    lf = pair(lab, tol, fallback=True)
    rf = loo(lf, np.log10(lf.fines.values + 0.5))
    fm = lf.groupby("facies").fines.median()
    mp = pair(mech, tol, fallback=False)
    rp = loo(mp, mp.phi_all.values)
    pm = mp.groupby("facies").phi_all.median()
    res.append({
        "window_m": tol,
        "fines_n": len(lf), "fines_classes": rf["classes"], "fines_zones": rf["zones"],
        "fines_Ic": rf["Ic"], "fines_logQtn": rf["logQtn"],
        "fines_med_F2": fm.get(2, np.nan), "fines_med_F3": fm.get(3, np.nan),
        "fines_med_F4F6": lf[lf.facies >= 4].fines.median(),
        "phi_n": len(mp), "phi_classes": rp["classes"], "phi_zones": rp["zones"],
        "phi_Ic": rp["Ic"], "phi_logQtn": rp["logQtn"],
        "phi_med_F1": pm.get(1, np.nan), "phi_med_F6": pm.get(6, np.nan),
    })
    print(f"+-{tol:.2f} m: fines n={len(lf)} classes {rf['classes']:.3f} zones {rf['zones']:.3f} "
          f"Ic {rf['Ic']:.3f} logQtn {rf['logQtn']:.3f} | phi n={len(mp)} classes {rp['classes']:.3f} "
          f"Ic {rp['Ic']:.3f} logQtn {rp['logQtn']:.3f}")
pd.DataFrame(res).to_csv(os.path.join(TAB, "window_sensitivity.csv"), index=False)
print("wrote tables/window_sensitivity.csv")
