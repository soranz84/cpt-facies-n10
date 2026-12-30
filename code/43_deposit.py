"""Assemble the public deposit: code, derived tables, audit output and data-derived tables.

    python analysis/43_deposit.py

Writes `deposit/` (staged files) and `deposit/zenodo_metadata.json` (the metadata the
API or the web form needs). Row-level data are deliberately excluded: the CPT, laboratory
and seismic records belong to BSH, TU Graz and the Felić et al. archive, and the reader
downloads them from the sources named in the README.
"""
import glob
import json
import os
import shutil

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEP = os.path.join(ROOT, "deposit")

DIRS = {
    "code": [os.path.join(ROOT, "analysis", "*.py")],
    "tables": [os.path.join(ROOT, "analysis", "out", "tables", "*.csv"),
               os.path.join(ROOT, "analysis", "out", "tables", "*.json")],
    "audit": [os.path.join(ROOT, "analysis", "out", "audit", "*.csv"),
              os.path.join(ROOT, "analysis", "out", "audit", "*.json")],
    "data-derived": [os.path.join(ROOT, "analysis", "out", "*.parquet"),
                     os.path.join(ROOT, "analysis", "out", "*.csv"),
                     os.path.join(ROOT, "analysis", "out", "*.json"),
                     os.path.join(ROOT, "analysis", "out", "*.npy")],
    "data-digitised": [os.path.join(ROOT, "data", "digitised", "*")],
}

# row-level records of third-party archives (measurements per depth, sample, test or
# logged layer, and the coordinates of the soundings): never staged
EXCLUDE = {
    "felic_records.csv",
    # data-derived
    "cpt_rows.parquet", "features.parquet", "cpt_sites.csv",
    "lab.parquet", "lab_cpt.parquet", "mech.parquet", "mech_cpt.parquet",
    "ps_logs.parquet", "ps_cpt.parquet", "e50_specimens.csv",
    "geol_facies.parquet", "geol_layers.csv", "geol_tops.csv", "resid.npy",
    # tables
    "e50_cid.csv", "nu_cid.csv", "gg0_dss.csv", "n101_phi_records.csv",
    "n102_predictions.csv",
}
# columns left out of a staged table
DROP_COLUMNS = {"ground_boundaries.csv": ["east", "north"]}

# the deposit directory is itself a git repository: clean its contents, keep .git
if os.path.isdir(DEP):
    for sub in DIRS:
        p = os.path.join(DEP, sub)
        if os.path.isdir(p):
            shutil.rmtree(p)

n = 0
for sub, patterns in DIRS.items():
    os.makedirs(os.path.join(DEP, sub), exist_ok=True)
    for pat in patterns:
        for f in sorted(glob.glob(pat)):
            if os.path.basename(f) in EXCLUDE:
                continue
            drop = DROP_COLUMNS.get(os.path.basename(f))
            if drop:
                pd.read_csv(f, dtype=str, keep_default_na=False).drop(columns=drop).to_csv(
                    os.path.join(DEP, sub, os.path.basename(f)), index=False)
            else:
                shutil.copy2(f, os.path.join(DEP, sub))
            n += 1

README = r"""# Unsupervised CPT mechanical classes for offshore ground models

Code, derived tables and independent audit for

> Soranzo, E. and Peña Olarte, A. A. *Unsupervised classification of cone penetration
> tests into mechanical classes for offshore ground models: multi-source validation and the
> limits of prediction.* Geodata and AI (Elsevier).

## What is in this record

| folder | content |
|---|---|
| `code/` | the full processing chain, `01_parse.py` to `61_literature_comparison.py`, in the order given below |
| `tables/` | the tables and diagnostic numbers behind the paper, as CSV and JSON, without the records of single tests |
| `audit/` | the independent re-derivation of the headline numbers (`39_audit.py`, `k_sensitivity.csv`) |
| `data-derived/` | the class and hidden Markov label of every depth interval, and summary files |
| `data-digitised/` | the zones of the Robertson (1990) chart, digitised from Robertson (2016, Fig. 2), with a README on the method |

`data-derived/` holds the results of the classification (`hmm_layers.parquet`: sounding, depth, class
and hidden Markov label), the quality control of the CPT files and the summary of the fits.
Measured values per depth, sample, test or logged layer are not redistributed, and neither are the
coordinates of the soundings (`tables/ground_boundaries.csv` is given without them). They belong to
the Bundesamt für Seeschifffahrt und Hydrographie (BSH), to TU Graz and to the archive of Felić et al.
The scripts produce the intermediate files from the raw archives, so rebuilding the tables and the
figures needs these archives. The manuscript source and the figures are not part of this record.
The archives are obtained from their owners; the sources and the expected layout are given below.

## Data

| source | where | licence |
|---|---|---|
| BSH PINTA, site N-10.1 and N-10.2 | https://pinta.bsh.de | open, cite the hub |
| TU Graz CPT archive (Oberhollenzer et al., 2021) | doi:10.1016/j.dib.2021.106618 | CC BY 4.0 |
| CPT-coupled laboratory archive (Felić et al., 2026) | doi:10.5281/zenodo.21793782 | see record |

Expected layout, from the repository root:

```
data/N-10.1/    N-10-01_CPT_raw_data_rev1.zip, N-10-01_database_gdf_rev1.zip,
                N-10-01_classification.zip, N-10-01_soil_mechanics.zip,
                N-10-01_PS_logging.zip, N-10_GroundTruthing_HydrogrV_processed.zip
data/N-10.2/    N-10-02_CPT_raw_data_rev1.zip, N-10-02_database_gdf_rev1.zip
data/TUGraz/    CPT_PremstallerGeotechnik_revised.csv
data/Felic/     the 1544-record table as published
```

The MD5 of the N-10.1 CPT archive used here is `7c3b6ae21b46615d0aa950c5fc98c9ec`
(revision 27 March 2025).

## Reproducing the paper

The scripts expect the working layout, not the folders of this record. Copy `code/` to
`analysis/` and `data-digitised/` to `data/digitised/`, put the raw archives in `data/` as shown above,
create empty folders `analysis/out/tables/`, `analysis/out/audit/` and `paper/figs/`, and run the
scripts in this order. The files in `tables/` and `audit/` serve to compare the results.
`22_transfer.py` needs a separate archive that is not part of the paper.

```bash
python 01_parse.py        # AGS4 -> out/cpt_rows.parquet + QC
python 02_cluster.py      # normalisation, SBT, Gaussian mixture: six mechanical classes
python 03_figures.py      # exploratory figures
python 04_tables.py
python 05_lab.py 06_labfigs.py 07_labtables.py
python 08_mech.py 09_mechfigs.py 10_mechtables.py
python 11_pslog.py 12_psfigs.py 13_pstables.py
python 14_models.py       # benchmark (slow: TabPFN in every fold)
python 15_geomodel.py 16_gnn.py 17_modelfigs.py 18_model_tables.py
python 34_g0_sparse.py     # TabPFN and graph networks on G0 (slow)
python 19_borrowed.py 21_sequence.py 22_transfer.py 23_n102.py
python 24_cnn.py 25_multitask.py 27_intervals.py 29_fem_parameters.py
python 30_tugraz.py 32_transfer_detail.py 35_felic_transfer.py 36_felic_other.py
python 39_audit.py        # re-derives every headline number from out/
python 42_idw_fix.py      # spatial-IDW rows, leave-one-sounding-out
python 44_phi_benchmark.py 45_class_predictors.py 46_pred_tables.py
python 58_e50_drained.py        # drained E50 from the CID records
python 47_material_library.py   # class parameter table
python 41_tables.py       # tab_window.tex, tab_ksens.tex
python 54_bench_simple.py  # simple predictors on fines and G0, benchmark folds
python 59_kriging_benchmark.py # kriging rows of tab_bench
python 60_phi_depth_check.py  # friction angle per class beyond depth
python 49_paper_tables.py # tab_bench, tab_intervals, tab_facies, tab_graz, tab_fewshot
python 50_window_sensitivity.py   # depth window of the cone-laboratory pairing
python 51_robertson2016_check.py  # classes on the updated chart of Robertson (2016)
python 52_g0_robertson.py         # Robertson (2009) G0 correlations against the measurements
python 53_hmm_layers.py           # hidden Markov layering of the class logs (~15 min)
python 55_diagnostics.py          # learning curve and residual variogram
python 56_ground_units.py         # ground units, their parameters and leave-one-out tests (~3 min)
python 61_literature_comparison.py  # logs per ground unit and published correlations
python 40_figures.py      # the figures of the paper  -> paper/figs
python 57_ground_figure.py        # figure of the ground model
# optional: 48_dedup_sensitivity.py compares two treatments of duplicate depths (~8 min)
# 40_figures.py, 46_pred_tables.py and 51-53 expect data/digitised/ (this record: data-digitised/)
```

The manuscript is not part of this record.

Python 3.13; the packages are the ones imported at the top of each script
(numpy, pandas, scikit-learn, matplotlib, pyarrow, and TabPFN for `14_models.py`).

## Two numbers worth knowing

- The mean run length of a mechanical class along depth is 16.9 intervals (0.34 m at 2 cm spacing),
  against 3.0 for the same labels shuffled within a sounding; `39_audit.py` recomputes it.
- The 2026-12-18 audit corrected four numbers of an earlier draft (coarse sand 84 -> 89 %,
  Graz gravel 40 -> 46 %, basin range 39-70 -> 26-70 %, 512 -> 348 layers) and the
  spatial-IDW feature, which had zero variance in training. `audit/` holds the evidence.

## Licence

Code: MIT. Derived tables and audit output: CC BY 4.0.
"""

open(os.path.join(DEP, "README.md"), "w", encoding="utf-8").write(README)

LICENSE = """MIT License

Copyright (c) 2026 Enrico Soranzo, Andrés Alfonso Peña Olarte

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
open(os.path.join(DEP, "LICENSE"), "w", encoding="utf-8").write(LICENSE)

abstract = ("Code and derived tables for a study that "
            "classifies 96 747 cone penetration intervals from the public BSH site N-10.1 "
            "in the German North Sea into six mechanical classes without supervision, "
            "validates them against 455 grain size analyses, 142 friction angles and 1 838 "
            "downhole seismic measurements, and measures where prediction stops. The record "
            "contains the full processing chain, the tables behind the paper and an "
            "independent audit of the headline numbers. Row-level "
            "data are not redistributed; the README gives the sources and the layout the "
            "scripts expect.")

meta = {
    "metadata": {
        "title": ("Unsupervised CPT mechanical classes for offshore ground models: code, derived tables "
                  "and audit"),
        "upload_type": "software",
        "publication_date": "2026-12-30",
        "description": abstract,
        "creators": [
            {"name": "Soranzo, Enrico",
             "affiliation": "Institute of Geotechnical Engineering, BOKU University, Vienna, Austria",
             "orcid": "0000-0001-5594-4509"},
            {"name": "Peña Olarte, Andrés Alfonso",
             "affiliation": "Department of Civil Engineering, Potsdam University of Applied Sciences, Germany"},
        ],
        "keywords": ["cone penetration test", "CPT", "unsupervised soil classification",
                     "Gaussian mixture model", "TabPFN", "hidden Markov model",
                     "offshore geotechnics", "open geodata", "reproducibility"],
        "license": "MIT",
        "access_right": "open",
        "language": "eng",
        "notes": ("Code MIT; derived tables and audit output CC BY 4.0. "
                  "Row-level third-party data are not redistributed."),
        "related_identifiers": [],
    }
}
json.dump(meta, open(os.path.join(DEP, "zenodo_metadata.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)

total = sum(os.path.getsize(os.path.join(r, f))
            for r, _, fs in os.walk(DEP) for f in fs)
print(f"staged {n} files, {total/1e6:.1f} MB")
for sub in sorted(DIRS):
    fs = os.listdir(os.path.join(DEP, sub))
    print(f"  {sub:11s} {len(fs):3d} files")
