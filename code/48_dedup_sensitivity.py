"""Sensitivity of the six mechanical classes to the treatment of duplicate depths.

02_cluster.py averages every (site, z) duplicate. Of the 494 duplicates, 434 are identical
copies and 60 are conflicting readings, mostly where one push ends and the next begins.
Here 02_cluster.py is re-run unchanged except that the first record in file order (the
end of the earlier push) is kept instead of the mean. Its outputs go to
out/dedup_sensitivity/, never over the published ones, and the comparison is written to
out/tables/dedup_sensitivity.json.

    python analysis/48_dedup_sensitivity.py        (about 8 min)
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
TAB = os.path.join(OUT, "tables")
ALT = os.path.join(OUT, "dedup_sensitivity")
os.makedirs(ALT, exist_ok=True)

# ---------------------------------------------------------- duplicate census
raw = pd.read_parquet(os.path.join(OUT, "cpt_rows.parquet"))
dup = raw[raw.duplicated(["site", "z"], keep=False)]
g = dup.groupby(["site", "z"])
spread = g.qc.agg(lambda x: x.max() - x.min())
n_dup = int(raw.duplicated(["site", "z"]).sum())
n_ident = int((spread < 1e-2).sum())
n_conf = int((spread >= 1e-2).sum())

# ----------------------------------------- 02_cluster.py with keep-first dedup
src = open(os.path.join(ROOT, "analysis", "02_cluster.py"), encoding="utf-8").read()
old = '''df = df.groupby(["site", "z"], as_index=False).agg(
    {c: "mean" for c in ["qt", "qc", "fs", "fr", "u2", "bq", "qnet", "qtn", "frn", "ic",
                         "ic_nonnorm", "dr"]})'''
new = '''df = df.drop_duplicates(["site", "z"], keep="first")[["site", "z", "qt", "qc", "fs", "fr",
    "u2", "bq", "qnet", "qtn", "frn", "ic", "ic_nonnorm", "dr"]].reset_index(drop=True)'''
assert src.count(old) == 1, "02_cluster.py dedup block changed; update this script"
src = src.replace(old, new)
src = src.replace('TAB = os.path.join(OUT, "tables")', f'TAB = r"{ALT}"')
src = src.replace('os.path.join(OUT, "features.parquet")', 'os.path.join(TAB, "features.parquet")')
src = src.replace('os.path.join(OUT, "cluster_meta.json")', 'os.path.join(TAB, "cluster_meta.json")')
ns = {"__file__": os.path.join(ROOT, "analysis", "02_cluster.py"), "__name__": "__main__"}
exec(compile(src, "02_cluster_keepfirst", "exec"), ns)

# ---------------------------------------------------------------- comparison
a = pd.read_parquet(os.path.join(OUT, "features.parquet"))
b = pd.read_parquet(os.path.join(ALT, "features.parquet"))
m = a.merge(b, on=["site", "z"], how="inner", suffixes=("_a", "_b"))
lab_changed = int((m.facies_a != m.facies_b).sum())

ca = pd.read_csv(os.path.join(TAB, "facies_centroids.csv"), index_col=0)
cb = pd.read_csv(os.path.join(ALT, "facies_centroids.csv"), index_col=0)
rel = ((cb - ca) / ca.abs()).abs()
sa = pd.read_csv(os.path.join(TAB, "cluster_selection.csv")).set_index("k")
sb = pd.read_csv(os.path.join(ALT, "cluster_selection.csv")).set_index("k")
ma = json.load(open(os.path.join(OUT, "cluster_meta.json")))
mb = json.load(open(os.path.join(ALT, "cluster_meta.json")))

res = {
    "duplicates": {"total": n_dup, "identical": n_ident, "conflicting": n_conf},
    "rows": {"published": int(len(a)), "keep_first": int(len(b))},
    "labels_changed": lab_changed,
    "labels_changed_share": lab_changed / len(m),
    "centroid_max_rel_change": {c: float(rel[c].max()) for c in ["Qtn", "Fr", "Ic", "share"]},
    "silhouette_k6": {"published": ma["silhouette"], "keep_first": mb["silhouette"]},
    "stability": {int(k): {"published": float(sa.loc[k, "stability"]),
                           "keep_first": float(sb.loc[k, "stability"])} for k in sa.index},
    "stability_max_abs_change": float((sa.stability - sb.stability).abs().max()),
}
with open(os.path.join(TAB, "dedup_sensitivity.json"), "w") as fh:
    json.dump(res, fh, indent=2)
print(json.dumps(res, indent=2))
