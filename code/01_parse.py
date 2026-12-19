"""Stage A: parse the N-10.1 CPT AGS4 files into one tidy table + QC report."""
import glob
import json
import os
import re

import numpy as np
import pandas as pd

from ags import read_ags

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AGS = os.path.join(ROOT, "data", "N-10.1", "ags")
OUT = os.path.join(ROOT, "analysis", "out")
os.makedirs(OUT, exist_ok=True)


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


records, locs, qc = [], [], []
for path in sorted(glob.glob(os.path.join(AGS, "*.ags"))):
    fn = os.path.basename(path)
    g = read_ags(path)
    L = g["LOCA"]["rows"][0]
    loca = L["LOCA_ID"]
    # some exporters put the test name into LOCA_ID -> fall back to the file name
    loca_ok = bool(re.match(r"^N10_\d+a?$", loca))
    sid = os.path.splitext(fn)[0]          # unique: e.g. N10_28_SAM vs N10_28_CPT

    scpg = pd.DataFrame(g["SCPG"]["rows"])
    scpt = pd.DataFrame(g["SCPT"]["rows"])
    for c in scpt.columns:
        if c not in ("LOCA_ID", "SCPG_TESN", "FILE_FSET"):
            scpt[c] = pd.to_numeric(scpt[c], errors="coerce")
    scpt["z"] = scpt["SCPT_DPTH"]

    rec = pd.DataFrame({
        "site": sid,
        "file": fn,
        "test": scpt["SCPG_TESN"],
        "z": scpt["z"],
        "qt": scpt.get("SCPT_QT"),
        "qc": scpt.get("SCPT_RES"),
        "fs": scpt.get("SCPT_FRES"),
        "fr": scpt.get("SCPT_FRR"),
        "u2": scpt.get("SCPT_PWP2"),
        "u1": scpt.get("SCPT_PWP1"),
        "qnet": scpt.get("SCPT_QNET"),
        "bq": scpt.get("SCPT_BQ"),
        "qtn": scpt.get("SCPT_NQC1"),
        "frn": scpt.get("SCPT_NRF1"),
        "ic": scpt.get("SCPT_CIC1"),
        "ic_nonnorm": scpt.get("SCPT_CIC2"),
        "dr": scpt.get("SCPT_DR"),
        "cu": scpt.get("SCPT_CU"),
    })
    records.append(rec)

    types = scpg["SCPG_TYPE"].value_counts().to_dict() if "SCPG_TYPE" in scpg else {}
    locs.append({
        "site": sid,
        "loca_id_raw": loca,
        "east": num(L["LOCA_NATE"]),
        "north": num(L["LOCA_NATN"]),
        "wdep": num(L["LOCA_WDEP"]),
        "fdep": num(L["LOCA_FDEP"]),
        "mudl": num(L["LOCA_MUDL"]),
        "vessel": L["LOCA_VESS"],
        "date": L["LOCA_STAR"],
        "n_push": len(scpg),
        "types": "/".join(sorted(types)),
    })
    qc.append({
        "file": fn,
        "site": sid,
        "loca_id_in_file": loca,
        "loca_id_valid": loca_ok,
        "n_rows": len(scpt),
        "z_max": float(np.nanmax(scpt["z"])) if len(scpt) else np.nan,
        "fdep_header": num(L["LOCA_FDEP"]),
        "n_push": len(scpg),
    })

df = pd.concat(records, ignore_index=True)
meta = pd.DataFrame(locs).set_index("site")
meta["z_max"] = df.groupby("site")["z"].max()
meta["n_rows"] = df.groupby("site")["z"].size()

# ---- fill rates of the supplied derived columns -------------------------
fill = {c: float(df[c].notna().mean()) for c in
        ["qt", "qc", "fs", "fr", "u1", "u2", "qnet", "bq", "qtn", "frn",
         "ic", "ic_nonnorm", "dr", "cu"]}
print("fill rates:", json.dumps({k: round(v, 3) for k, v in fill.items()}, indent=0))

qcdf = pd.DataFrame(qc)
qcdf["fdep_mismatch"] = (qcdf["fdep_header"] - qcdf["z_max"]).abs() > 1.0

print(f"\nfiles={len(qcdf)}  sites={df.site.nunique()}  rows={len(df)}")
print("depth:", df.z.min(), "-", df.z.max(), "m")
print("sampling dz:", np.unique(np.round(np.diff(df[df.site == df.site.iloc[0]].z.values), 3))[:5])
print("\nQC issues:")
print(qcdf[(~qcdf.loca_id_valid) | qcdf.fdep_mismatch].to_string(index=False))

# physical sanity
bad = {
    "qt<=0": int((df.qt <= 0).sum()),
    "fs<0": int((df.fs < 0).sum()),
    "negative u2": int((df.u2 < 0).sum()),
    "duplicate (site,test,z)": int(df.duplicated(["site", "test", "z"]).sum()),
    "duplicate (site,z)": int(df.duplicated(["site", "z"]).sum()),
    "qt>60MPa": int((df.qt > 60).sum()),
}
print("\nsanity:", bad)

df.to_parquet(os.path.join(OUT, "cpt_rows.parquet"), index=False)
meta.to_csv(os.path.join(OUT, "cpt_sites.csv"))
qcdf.to_csv(os.path.join(OUT, "cpt_qc.csv"), index=False)
with open(os.path.join(OUT, "qc_summary.json"), "w") as fh:
    json.dump({"fill": fill, "sanity": bad, "n_files": len(qcdf)}, fh, indent=2)

print("\nper-site summary head:")
print(meta[["east", "north", "wdep", "z_max", "n_rows", "vessel", "types"]].head(8).to_string())
print("\nwater depth range:", meta.wdep.min(), "-", meta.wdep.max())
