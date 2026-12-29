"""Stage P: cross-site validation of the facies taxonomy on an external CPT archive.

Data: Oberhollenzer et al. (2021), Data in Brief 34:106618 -- 1339 CPT/CPTu from Alpine
basins and valleys (Austria, southern Germany), 490 of them with a soil class from an
adjacent borehole (7 grain-size groups, 0 = unclassified).

The N-10.1 model cannot be applied directly (no cone-to-fines calibration exists there),
but the taxonomy can: every interval is assigned to the nearest of the six N-10.1 facies
centroids in (log Qtn, Fr) space, and the association with the driller's classification is
then measured. This is a test of the facies concept, not of the regression.
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, "data", "TUGraz", "CPT_PremstallerGeotechnik_revised.csv")
TAB = os.path.join(ROOT, "analysis", "out", "tables")

cols = ["ID", "test_type", "Depth (m)", "qc (MPa)", "fs (kPa)", "Qtn (-)", "Fr (%)",
        "Ic (-)", "Oberhollenzer_classes", "EN_ISO_14688_classes"]
d = pd.read_csv(CSV, usecols=lambda c: c in cols, low_memory=False)
print("rows:", len(d), " tests:", d.ID.nunique())
d = d.rename(columns={"Depth (m)": "z", "qc (MPa)": "qc", "fs (kPa)": "fs",
                      "Qtn (-)": "Qtn", "Fr (%)": "Fr", "Ic (-)": "Ic",
                      "Oberhollenzer_classes": "oc"})
d["oc"] = pd.to_numeric(d.oc, errors="coerce")
lab = d[(d.oc >= 1) & (d.oc <= 7) & d.Qtn.notna() & d.Fr.notna()].copy()
lab = lab[(lab.Qtn > 0) & (lab.Fr > 0) & (lab.z >= 0)]
print("classified intervals:", len(lab), " tests:", lab.ID.nunique())
print("class shares:", lab.oc.value_counts(normalize=True).round(3).to_dict())

# ---- assign the six N-10.1 facies by nearest centroid in (log Qtn, log Fr)
cent = pd.read_csv(os.path.join(TAB, "facies_centroids.csv"), index_col=0)
cq, cf = np.log10(cent.Qtn.values), np.log10(cent.Fr.values)
lq, lf = np.log10(lab.Qtn.values), np.log10(lab.Fr.values)
dist = np.hypot(lq[:, None] - cq[None, :], lf[:, None] - cf[None, :])
lab["facies"] = cent.index.values[np.argmin(dist, axis=1)]
print("\nfacies share:", lab.facies.value_counts(normalize=True).round(3).to_dict())

ct = pd.crosstab(lab.oc, lab.facies, normalize="index")
print("\nfacies composition of each described class (row %):")
print((100 * ct).round(0).to_string())

# ---- how well does the facies identify the class?
major = ct.idxmax(axis=1)
acc = float(np.mean([major[o] == f for o, f in zip(lab.oc, lab.facies)]))
ari = float(adjusted_rand_score(lab.oc, lab.facies))
med_ic = lab.groupby("oc").Ic.median()
med_qtn = lab.groupby("oc").Qtn.median()
print(f"\nmajority-facies accuracy = {acc:.3f}   ARI = {ari:.3f}")
print("median Ic by class:", med_ic.round(2).to_dict())
print("median Qtn by class:", med_qtn.round(1).to_dict())

# ---- monotonicity: does the facies index track the grain-size class?
spear = float(pd.Series(lab.facies.astype(float)).corr(pd.Series(lab.oc.astype(float)),
                                                       method="spearman"))
print("Spearman(facies index, OC class) =", round(spear, 3))

out = {"rows": int(len(lab)), "tests": int(lab.ID.nunique()),
       "facies_share": {int(k): float(v) for k, v in
                        lab.facies.value_counts(normalize=True).items()},
       "accuracy_majority": acc, "ari": ari, "spearman": spear,
       "median_Ic_by_class": {int(k): float(v) for k, v in med_ic.items()},
       "Ic_quantiles_by_class": {int(k): {str(q): float(g.Ic.quantile(q)) for q in
                                          (0.05, 0.25, 0.5, 0.75, 0.95)}
                                 for k, g in lab.groupby("oc")},
       "composition": {int(o): {int(f): float(v) for f, v in row.items()}
                       for o, row in ct.iterrows()}}
with open(os.path.join(TAB, "tugraz_transfer.json"), "w") as fh:
    json.dump(out, fh, indent=2)
print("\nwrote tables/tugraz_transfer.json")
