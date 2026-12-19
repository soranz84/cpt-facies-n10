"""Stage D: soil-mechanics tests -> sample table -> CPT + classification join.

Inputs : data/N-10.1/gdf/*.AGS, features.parquet, lab.parquet
Outputs: out/mech.parquet, out/mech_cpt.parquet,
         tables/lab_correlations_all.csv, mech_fits.json, mech_by_facies.csv
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

from ags import read_ags

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB = os.path.join(ROOT, "data", "N-10.1", "gdf",
                  "GeoDin_DB_N10-1_final_rev1_20241030.AGS")
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")

GAMMA_SAT, GAMMA_W = 19.0, 10.25
g = read_ags(DB)


def nn(s):
    return pd.to_numeric(pd.Series(s).replace("", np.nan), errors="coerce")


def grp(name, numeric, text=(), rename=None):
    d = pd.DataFrame(g[name]["rows"]).drop_duplicates(["LOCA_ID", "SAMP_REF"])
    out = pd.DataFrame({"LOCA_ID": d.LOCA_ID, "SAMP_REF": d.SAMP_REF,
                        "z": nn(d.SPEC_DPTH)})
    for k in numeric:
        out[k] = nn(d[k])
    for k in text:
        out[k] = d[k]
    return out.rename(columns=rename or {})


sb = grp("SHBG", ["SHBG_PHI", "SHBG_PCOH"], ["SHBG_TYPE", "SHBG_COND"],
         {"SHBG_PHI": "phi_sb", "SHBG_PCOH": "c_sb", "SHBG_TYPE": "sbg_type",
          "SHBG_COND": "sbg_cond"})
tx = grp("TREG", ["TREG_PHI", "TREG_COH"], ["TREG_TYPE"],
         {"TREG_PHI": "phi_tx", "TREG_COH": "c_tx", "TREG_TYPE": "treg_type"})
tt = grp("TRET", ["TRET_CU", "TRET_E50", "TRET_EP50", "TRET_STRR", "TRET_DDEN"],
         rename={"TRET_CU": "su_tx", "TRET_E50": "E50_tx", "TRET_EP50": "eps50_tx",
                 "TRET_STRR": "sig_eff_tx", "TRET_DDEN": "rho_d_tx"})
ds = grp("DSSG", ["DSSG_CU", "DSSG_GAMP", "DSSG_DDEN"],
         rename={"DSSG_CU": "tau_dss", "DSSG_GAMP": "gam_p_dss",
                 "DSSG_DDEN": "rho_d_dss"})
cg = grp("CONG", ["CONG_EPCP", "CONG_CGPC", "CONG_IVR"],
         rename={"CONG_EPCP": "sig_p", "CONG_CGPC": "Cc", "CONG_IVR": "e0"})
pt = grp("PTST", ["PTST_K", "PTST_DDEN", "PTST_PDEN"],
         rename={"PTST_K": "k_oed", "PTST_DDEN": "rho_d_pt", "PTST_PDEN": "rho_s_pt"})

frames = [sb, tx, tt, ds, cg, pt]
zmap = pd.concat([f.set_index(["LOCA_ID", "SAMP_REF"])["z"] for f in frames])
zmap = zmap[~zmap.index.duplicated()]
mech = frames[0]
for f in frames[1:]:
    mech = mech.merge(f.drop(columns="z"), on=["LOCA_ID", "SAMP_REF"], how="outer")
mech["z"] = pd.MultiIndex.from_frame(mech[["LOCA_ID", "SAMP_REF"]]).map(zmap)
mech["z"] = pd.to_numeric(mech["z"], errors="coerce")

mech["site"] = mech.LOCA_ID.str.extract(r"(N10_[0-9]+[a-z]?)")[0]
mech["sv0"] = GAMMA_SAT * mech.z
mech["sv_eff"] = (GAMMA_SAT - GAMMA_W) * mech.z
mech["OCR"] = mech.sig_p / mech.sv_eff

# quality filters
mech.loc[(mech.phi_sb < 15) | (mech.phi_sb > 50), "phi_sb"] = np.nan
mech.loc[(mech.phi_tx < 15) | (mech.phi_tx > 50), "phi_tx"] = np.nan
mech.loc[mech.su_tx <= 0, ["su_tx", "E50_tx", "eps50_tx"]] = np.nan
mech.loc[mech.E50_tx <= 0.5, ["E50_tx"]] = np.nan
mech.loc[mech.tau_dss <= 0, "tau_dss"] = np.nan
mech.loc[mech.k_oed <= 0, "k_oed"] = np.nan
mech["phi_all"] = mech.phi_sb.where(mech.sbg_type == "SB", mech.phi_tx)

print(f"soil-mechanics samples: {len(mech)}")
for c in ["phi_sb", "phi_tx", "phi_all", "c_sb", "su_tx", "E50_tx", "tau_dss",
          "sig_p", "OCR", "Cc", "k_oed"]:
    print(f"  {c:8} n={mech[c].notna().sum():4d}  median={mech[c].median():.2f}")

# --------------------------------------------------- join classification (exact)
lab = pd.read_parquet(os.path.join(OUT, "lab.parquet"))
keep = ["LOCA_ID", "SAMP_REF", "fines", "silt", "clay", "sand", "gravel", "D10",
        "D60", "Cu", "w", "rho_d", "k_m_s", "LL", "PI", "CaCO3_CO2", "LOI"]
mech = mech.merge(lab[keep], on=["LOCA_ID", "SAMP_REF"], how="left")

# ------------------------------------------------------------------- join CPT
feat = pd.read_parquet(os.path.join(OUT, "features.parquet"))
feat["loca"] = feat.site.str.replace(r"_(CPT|SAM)$", "", regex=True)
cpt_by_loca = {k: v for k, v in feat.groupby("loca")}

rows = []
for i, r in mech.iterrows():
    d = cpt_by_loca.get(r.site)
    if d is None or not np.isfinite(r.z):
        continue
    dd = d[(d.z - r.z).abs() <= 0.35]
    if len(dd) < 3:
        continue
    rows.append({"idx": i, "Qtn": dd.Qtn.median(), "Fr": dd.Fr.median(),
                 "Ic": dd.Ic.median(), "Bq": dd.Bq.median(),
                 "facies": dd.facies.mode().iloc[0]})
mechc = mech.join(pd.DataFrame(rows).set_index("idx"), how="inner")
mechc["E50_over_qt"] = mechc.E50_tx * 1000.0 / (mechc.Qtn * 100.0)
print(f"\nmatched to CPT: {len(mechc)} samples, {mechc.site.nunique()} locations")
print("  facies:", mechc.groupby("facies").size().to_dict())
print("  phi:", mechc.phi_all.notna().sum(), " sig_p:", mechc.sig_p.notna().sum(),
      " E50:", mechc.E50_tx.notna().sum(), " k_oed:", mechc.k_oed.notna().sum())

# ------------------------------------------------------------------ relations
fits = {}


def lin(x, y, name, logy=False):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y) & (y > 0 if logy else True)
    if m.sum() < 10:
        return
    yy = np.log10(y[m]) if logy else y[m]
    sl, ic, r, p, se = stats.linregress(x[m], yy)
    res = yy - (ic + sl * x[m])
    fits[name] = {"slope": float(sl), "intercept": float(ic), "r2": float(r ** 2),
                  "n": int(m.sum()), "rmse": float(np.sqrt(np.mean(res ** 2))),
                  "logy": logy}


lin(np.log10(mechc.Qtn), mechc.phi_all, "phi_vs_logQtn")
lin(mechc.Ic, mechc.phi_all, "phi_vs_Ic")
lin(np.log10(mechc.Qtn), mechc.sig_p, "sigp_vs_logQtn", logy=True)
lin(mechc.fines, mechc.Cc, "Cc_vs_fines")
lin(mechc.Ic, mechc.k_oed, "k_vs_Ic", logy=True)
lin(mechc.Qtn, mechc.E50_tx, "E50_vs_Qtn", logy=True)
lin(np.log10(mechc.Qtn), mechc.OCR, "OCR_vs_logQtn", logy=True)

print("\nfits:")
for k, v in fits.items():
    print(f"  {k:18} r2={v['r2']:.3f} n={v['n']:3d} rmse={v['rmse']:.2f}")

# ------------------------------------------------- combined correlation matrix
CPT_VARS = ["Qtn", "Ic", "Fr", "Bq"]
LAB_VARS = ["fines", "silt", "clay", "sand", "gravel", "D10", "D60", "Cu", "w",
            "rho_d", "k_m_s", "LL", "PI", "CaCO3_CO2", "LOI",
            "phi_all", "phi_sb", "phi_tx", "c_sb", "su_tx", "E50_tx", "tau_dss",
            "sig_p", "OCR", "Cc", "k_oed"]
corr = []
for c in CPT_VARS:
    for l in LAB_VARS:
        a, b = mechc[c].values, mechc[l].values
        m = np.isfinite(a) & np.isfinite(b)
        rho = stats.spearmanr(a[m], b[m]).statistic if m.sum() >= 12 else np.nan
        corr.append({"cpt": c, "lab": l, "spearman": rho, "n": int(m.sum())})
corr = pd.DataFrame(corr)
corr.to_csv(os.path.join(TAB, "lab_correlations_all.csv"), index=False)
print("\ntop |rho| (n>=20):")
mask = corr.n >= 20
print(corr[mask].reindex(corr[mask].spearman.abs().sort_values(ascending=False).index)
      .head(18).round(3).to_string(index=False))

byf = mechc.groupby("facies").agg(
    n=("phi_all", "size"), phi=("phi_all", "median"),
    phi_sb=("phi_sb", "median"), phi_tx=("phi_tx", "median"),
    su=("su_tx", "median"), E50=("E50_tx", "median"),
    E50_qt=("E50_over_qt", "median"), Cc=("Cc", "median"),
    OCR=("OCR", "median"), k=("k_oed", "median"), Qtn=("Qtn", "median"))
byf.to_csv(os.path.join(TAB, "mech_by_facies.csv"))
print("\nby facies:\n", byf.round(2).to_string())

with open(os.path.join(TAB, "mech_fits.json"), "w") as fh:
    json.dump(fits, fh, indent=2)
mech.to_parquet(os.path.join(OUT, "mech.parquet"), index=False)
mechc.to_parquet(os.path.join(OUT, "mech_cpt.parquet"), index=False)
print("\nwrote mech.parquet / mech_cpt.parquet / tables")
