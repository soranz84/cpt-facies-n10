# Unsupervised CPT mechanical classes for offshore ground models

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
