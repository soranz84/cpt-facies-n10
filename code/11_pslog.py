"""Stage E: borehole geophysics (P-S logging, LAS 3.0) -> CPT join.

Parses the multi-block LAS files of the 2023 campaign (natural gamma, caliper,
P/S wave velocities, shear/Young/bulk modulus, density) and joins them to the CPT
intervals of the same location and depth.
"""
import glob
import json
import os
import re

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PS = os.path.join(ROOT, "data", "N-10.1", "ps")
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")

CANON = {
    "DEPTH": "z", "NATURAL_GAMMA": "GR", "NAUTRAL_GAMMA": "GR", "CALIPER": "cal",
    "P-WAVE": "vp", "S1-WAVE_(NORMAL)": "vs1", "S2-WAVE_(COMPLEMENTARY)": "vs2",
    "SHEAR_MODULUS": "G0", "POISSON'S_RATIO": "nu", "YOUNG'S_MODULUS": "E0",
    "BULK_MODULUS": "K0", "BULK_DENSITY": "rho", "BIT_SIZE": "bit",
}
NUM = re.compile(r"^[+-]?\d*\.?\d+(?:[eE][+-]?\d+)?")


def to_float(tok):
    m = NUM.match(tok)
    return float(m.group(0)) if m else np.nan


def parse_las(path):
    """Return {column_name: np.array} for all data blocks of a LAS 3.0 file."""
    blocks = {}
    mode, cols, rows = None, None, None
    for line in open(path, encoding="latin-1"):
        s = line.strip()
        if not s:
            continue
        if s.startswith("~LOG_DEFINITION"):
            if cols is not None and rows is not None:
                blocks.setdefault(tuple(cols), []).append(np.array(rows, float))
            cols, rows, mode = [], None, "def"
            continue
        if s.startswith("~LOG_DATA"):
            mode = "data"
            continue
        if s.startswith("~"):
            mode = None
            continue
        if mode == "def" and not s.startswith("#"):
            name = s.split(":")[0].strip().split(".")[0].strip()
            name = re.sub(r"\(SECTION_\d+\)", "", name).strip()
            if name and not name[0].isdigit():
                cols.append(CANON.get(name, name))
        elif mode == "data" and s[0] in "-0123456789.":
            parts = [p for p in re.split(r"[,\s]+", s) if p]
            if rows is None:
                rows = []
            if len(parts) == len(cols):
                rows.append([to_float(p) for p in parts])
    if cols is not None and rows is not None:
        blocks.setdefault(tuple(cols), []).append(np.array(rows, float))
    # concatenate identical column sets, keep unique depth
    frames = []
    for cols, arrs in blocks.items():
        a = np.vstack(arrs)
        d = pd.DataFrame(a, columns=list(cols)).apply(pd.to_numeric,
                                                      errors="coerce")
        d = d.replace(-999.25, np.nan).drop_duplicates(subset=["z"]).sort_values("z")
        frames.append(d.set_index("z"))
    return pd.concat(frames, axis=1).reset_index() if frames else None


recs = []
for path in sorted(glob.glob(os.path.join(PS, "*.las"))):
    base = os.path.basename(path)
    loca = re.match(r"BSH_(N10_[0-9]+[a-z]?_(?:CPT|SAM|BGL))", base)
    site = loca.group(1) if loca else base
    d = parse_las(path)
    if d is None:
        print("!! no data:", base)
        continue
    d["loca"] = re.sub(r"_(CPT|SAM|BGL)$", "", site)
    d["file"] = base
    recs.append(d)
    print(f"{site:12} cols={list(d.columns[:9])} n={len(d)} z={d.z.min():.1f}..{d.z.max():.1f}")

ps = pd.concat(recs, ignore_index=True)
ps = ps.replace(-999.25, np.nan)
ps = ps.sort_values(["loca", "z"]).drop_duplicates(["loca", "z"], keep="first")
ps["vs"] = ps[["vs1", "vs2"]].mean(axis=1, skipna=True)
print("\ncolumns:", list(ps.columns))
print("records:", len(ps), " locations:", ps.loca.nunique())
for c in ["GR", "vp", "vs", "G0", "E0", "nu", "rho"]:
    if c in ps:
        print(f"  {c:5} n={ps[c].notna().sum():6d}  median={ps[c].median():8.2f}")

# sanity: recompute G0 from Vs and density
if {"vs", "rho", "G0"}.issubset(ps.columns):
    g_re = ps.rho * ps.vs ** 2 / 1000.0        # Mg/m3 * (m/s)^2 -> MPa
    ok = np.isfinite(g_re) & np.isfinite(ps.G0)
    print("\nG0 check (recomputed vs reported): median ratio %.3f"
          % np.nanmedian((g_re[ok] / ps.G0[ok]).replace([np.inf, -np.inf], np.nan)))

# ---------------------------------------------------------------- join to CPT
feat = pd.read_parquet(os.path.join(OUT, "features.parquet"))
feat["loca"] = feat.site.str.replace(r"_(CPT|SAM)$", "", regex=True)
by_loca = {k: v for k, v in feat.groupby("loca")}

rows = []
for loc, d in ps.groupby("loca"):
    c = by_loca.get(loc)
    if c is None:
        continue
    dd = d[(d.z >= 0.3) & (d.z <= c.z.max())].copy()
    if dd.empty:
        continue
    m = pd.merge_asof(dd.sort_values("z"), c[["z", "qt_used", "Qtn", "Fr", "Ic", "Bq", "facies"]]
                      .sort_values("z"), on="z", tolerance=0.5, direction="nearest")
    rows.append(m)
psc = pd.concat(rows, ignore_index=True).dropna(subset=["Qtn"])
# G0 in MPa -> kPa, divided by the measured tip resistance qt in kPa
psc["G0_over_qt"] = psc.G0 * 1000.0 / psc.qt_used
psc["vs_over_vs1"] = psc.vs / psc.vs1

print(f"\njoined records: {len(psc)}  locations: {psc.loca.nunique()}")
print("  with G0:", psc.G0.notna().sum(), " with GR:", psc.GR.notna().sum())

# ------------------------------------------------------------------ relations
from scipy import stats

fits = {}


def lin(x, y, name, logx=False, logy=False):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    if m.sum() < 15:
        return
    xx = np.log10(x[m]) if logx else x[m]
    yy = np.log10(y[m]) if logy else y[m]
    sl, ic, r, p, se = stats.linregress(xx, yy)
    res = yy - (ic + sl * xx)
    fits[name] = {"slope": float(sl), "intercept": float(ic), "r2": float(r ** 2),
                  "n": int(m.sum()), "rmse": float(np.sqrt(np.mean(res ** 2))),
                  "logx": logx, "logy": logy}
    print(f"  {name:22} r2={r**2:.3f} n={m.sum():5d} rmse={np.sqrt(np.mean(res**2)):.3f}")


print("\nfits:")
lin(psc.Qtn, psc.G0, "G0_vs_Qtn", logx=True, logy=True)
lin(psc.Qtn, psc.vs, "vs_vs_Qtn", logx=True, logy=True)
lin(psc.z, psc.vs, "vs_vs_depth", logx=False, logy=False)
lin(psc.Qtn, psc.E0, "E0_vs_Qtn", logx=True, logy=True)
lin(psc.Ic, psc.GR, "GR_vs_Ic")

byf = psc.groupby("facies").agg(n=("G0", "count"), G0=("G0", "median"),
                                G0_qt=("G0_over_qt", "median"), vs=("vs", "median"),
                                nu=("nu", "median"), GR=("GR", "median"),
                                Qtn=("Qtn", "median"))
byf.to_csv(os.path.join(TAB, "ps_by_facies.csv"))
print("\nby facies:\n", byf.round(2).to_string())

with open(os.path.join(TAB, "ps_fits.json"), "w") as fh:
    json.dump(fits, fh, indent=2)
ps.to_parquet(os.path.join(OUT, "ps_logs.parquet"), index=False)
psc.to_parquet(os.path.join(OUT, "ps_cpt.parquet"), index=False)
print("\nwrote ps_logs.parquet / ps_cpt.parquet / ps_by_facies.csv")

# ------------------------------------------------- lithology from the borehole logs
from ags import read_ags

gg = read_ags(os.path.join(ROOT, "data", "N-10.1", "gdf",
                           "GeoDin_DB_N10-1_final_rev1_20241030.AGS"))["GEOL"]["rows"]
geo = pd.DataFrame(gg)
geo["top"] = pd.to_numeric(geo.GEOL_TOP, errors="coerce")
geo["bot"] = pd.to_numeric(geo.GEOL_BASE, errors="coerce")
geo["loca"] = geo.LOCA_ID.str.extract(r"(N10_[0-9]+[a-z]?)")[0]


def litho(txt):
    """Dominant soil name from the first clause of the layer description."""
    head = str(txt).lower().split(",")[0]
    for key in ("peat", "till", "boulder", "clay", "silt", "gravel",
                "coarse sand", "medium sand", "fine sand", "sand"):
        if key in head:
            return key
    return "other"


geo["lith"] = geo.GEOL_DESC.map(litho)
print("\nlithology classes:", geo.lith.value_counts().to_dict())

rows = []
for _, r in geo.iterrows():
    d = feat[(feat.loca == r.loca) & (feat.z >= r.top) & (feat.z < r.bot)]
    if len(d) < 5:
        continue
    rows.append({"lith": r.lith, "facies": d.facies.mode().iloc[0],
                 "Qtn": d.Qtn.median(), "Ic": d.Ic.median(), "thick": r.bot - r.top})
gf = pd.DataFrame(rows)
if len(gf):
    ct = pd.crosstab(gf.lith, gf.facies, normalize="index")
    print("\nfacies vs described lithology (row %):")
    print((100 * ct).round(0).fillna(0).to_string())
    gf.to_parquet(os.path.join(OUT, "geol_facies.parquet"), index=False)
    with open(os.path.join(TAB, "geol_summary.json"), "w") as fh:
        json.dump({"n_layers": int(len(gf)),
                   "n_locations": int(geo.loca.nunique()),
                   "median_Qtn": {k: float(v) for k, v in
                                  gf.groupby("lith").Qtn.median().items()}}, fh, indent=2)
