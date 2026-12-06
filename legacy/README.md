# Legacy & Quarantined Artifacts

This directory preserves superseded scripts, synthetic benchmarks, and legacy GEE dashboard drafts moved out of the canonical `src/mrv/` pipeline and `data/` layout during remediation of the audited findings (`F-01`–`F-25`). **None of the code or CSVs here should be executed or cited as production results.**

## Subdirectories

- `scripts/` (`44` files originally in `src/`): Superseded by the single canonical `src/mrv/` package (`python -m mrv.run`).
  - `01_ingest_*`, `01_extract_*`, `02_gee_*`, `03_gee_*`: Generated simulated predictors with `np.random` without Earth Engine data retrievals (`F-01`, `F-13`).
  - `01_fetch_adm3_and_benchmarks.py`, `01_fetch_open_boundaries.py`: Generated synthetic 4-vertex Voronoi/rectangular block polygons (`F-01`, `F-13`).
  - `02_agribound_ftw_cropharvest_field_shapefiles.py`, `02_delineate_agricultural_fields.py`: Generated synthetic jittered-grid field polygons (`F-06`).
  - `01_incorporate_agriculture_field_blockwise.py`, `02_essential_field_shapefiles.py`, `02_extract_ftw_real_tiles.py`: Depended on absent gitignored `.parquet` / `agriculture_field.shp` inputs or assigned crop classes randomly (`F-06`, `F-07`).
  - `02_biogeochemical_methane_engine.py`, `03_*`, `04_*`, `05_*`: Circular ML models trained on deterministic formula targets, fabricated `s5p_proxy` / `tropomi_sim` validation, and hard-coded `"PASSED"` verdicts (`F-02`, `F-03`, `F-12`).
  - `04_push_to_github.py`: Auto-committed and pushed to `origin main` (`F-15`).
  - `06_*`, `07_*`, `10_*`, `12_*`, `13_*`, `14_*`: Contained hard-coded numeric literals contradicting outputs, `np.random` soil maps, or unverified revenue/VM0042 claims (`F-05`, `F-10`, `F-11`).
- `synthetic_benchmarks/`: Synthetic UPAg/ICRISAT tables and unverified closed-chamber curves moved from `data/raw/benchmarks/` (`F-04`, `F-13`).
- `gee_app/`: Superseded Earth Engine JS apps containing hard-coded `DISTRICT_DB` figures, unverified carbon-revenue numbers, and `14.4 M` parcel claims (`F-05`, `F-10`). Replaced by `gee_app/chhattisgarh_mrv_explorer.js`.
