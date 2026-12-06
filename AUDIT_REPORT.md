# Technical Audit Report — Chhattisgarh Rice Methane MRV Project

**Repository:** `https://github.com/akshit-rgb/Chhattisgarh-Rice-Methane-MRV-project`  
**Audited Baseline Commit:** `14dd0f0` (`origin/main`)  
**Audit Date:** 2026-12-06  
**Remediation Branch:** `audit/scientific-and-technical-correction`

---

## 0. Executive Summary

The repository on `origin/main` (`14dd0f0`) was **not a measurement-based MRV system**, despite presenting itself as a "production-grade" pipeline with "Zero Data Fabrication" and "10/10 tests passed". Three critical defects invalidated its headline claims:

1. **Simulated predictors (`F-01`, `F-13`)**: Scripts labelled as Google Earth Engine extractors called `ee.Initialize()` and then generated satellite, climate, groundwater, and soil predictors using `np.random` and hand-coded year flags (`is_drought = (yr == 2023)`).
2. **Circular ML validation (`F-02`, `F-12`)**: The emission target was computed by a closed-form equation of those same predictors, and XGBoost/Random Forest models re-learned that formula (inflated further by including extensive `Active_Rice_Area_ha` in tonnes predictions).
3. **Fabricated satellite and chamber checks (`F-03`, `F-04`)**: The Sentinel-5P TROPOMI test correlated model predictions against the target itself plus `np.random` noise (`r = 0.9992`), while `02_biogeochemical_methane_engine.py` loaded chamber CSVs without using them in calibration.

---

## 1. Inspection Scope & Evidence Standard

| Component | Inspection Method |
|---|---|
| `run_all.py`, `run_dashboard.py`, `requirements.txt`, `.gitignore`, `.github/workflows/pages.yml`, `README.md`, `MODEL_DIAGNOSTICS.md`, `CODERABBIT_CODEBASE_AUDIT_REPORT.md` | **Read in full** |
| Core legacy pipeline scripts (`01_extract_local_shapefile_kharif_rabi.py`, `01_incorporate_agriculture_field_blockwise.py`, `01_ingest_geodata_and_chamber_benchmarks.py`, `01_ingest_all_open_geodata_and_chamber_benchmarks.py`, `01_ingest_essential_geodata.py`, `01_fetch_adm3_and_benchmarks.py`, `02_agribound_ftw_cropharvest_field_shapefiles.py`, `02_biogeochemical_methane_engine.py`, `02_delineate_agricultural_fields.py`, `02_essential_field_shapefiles.py`, `03_gee_essential_extractor.py`, `03_train_and_predict_ml_methane.py`, `04_essential_chamber_calibration.py`, `04_push_to_github.py`, `05_essential_ml_accuracy_future.py`, `05_train_ml_10_accuracy_tests_and_future_simulator.py`, `06_export_web_dashboard_assets.py`, `06_generate_essential_graphs.py`, `07_update_readme.py`, `10_generate_soil_maps_and_typology.py`, `12_create_maps_from_user_shapefile.py`, `13_generate_block_field_maps.py`, `14_methane_analysis_from_user_shapefile.py`) | **Read key sections & verified line numbers** |
| Remaining 21 scripts in `legacy/scripts/` | **Header, line-count, and `np.random` / pattern scan** |
| `data/raw/` CSVs, metadata JSONs, and boundary GeoJSONs; `outputs/accuracy_audit/*.json`; `outputs/reports/*.csv`, `*.md` | **Read & executed Python/GeoPandas schema checks** |
| `data/processed/shapefiles/*.shp`, `outputs/figures/*.png`, `outputs/figures/block_field_maps/*.png` | **Programmatic SHA-256 hashing, CRS, geometry validity, and feature-count checks** |
| `gee_app/*.js` (6 files) and `index.html` | **Header/pattern inspection and HTML/JS audit** |
| Raw 14.4 M FTW GeoParquet (`district_*_ftw.parquet`) and local `agriculture_field.shp` | **Absent from repository (gitignored); not inspectable** |

---

## 2. Findings by Severity

### P0 — Critical Scientific or Numerical Errors

| ID | Issue & Location | Cause | Impact | Correction & Verification |
|---|---|---|---|---|
| **F-01** | **Simulated satellite/climate predictors** (`legacy/scripts/03_gee_essential_extractor.py` L66–179; `01_extract_local_shapefile_kharif_rabi.py` L174–262; `01_extract_master_fields_kharif_rabi.py` L177–263) | `ee.Initialize()` is called, but zero Earth Engine data calls exist; predictors come from `np.random` and hard-coded `is_drought`/`YEAR_CLIMATE`. | All downstream climate anomalies (2023 drought, 2024 spike), emissions, and maps reflect hand-set assumptions. | Replaced by real GEE `reduceRegions` query builder (`src/mrv/gee_extract.py`) with `--dry-run` and `*.provenance.json`; verified by `audit_checks.py` C08/C09. |
| **F-02** | **Circular ML target & extensive-area inflation** (`02_biogeochemical_methane_engine.py` L109–130; `03_train_and_predict_ml_methane.py` L121–166, L371–387) | `Seasonal_CH4_Tonnes` is computed deterministically from `Inundation_Days`, `LST`, `SOC`, `Clay`, `pH`, `Active_Rice_Area_ha`; XGBoost/RF re-learn that formula (`Active_Rice_Area_ha` carries 60.73% importance). | `R² = 0.94–0.9986` measures formula interpolation, not physical accuracy. Full-panel `R² = 0.9986` is in-sample training error. | Decoupled `src/mrv/process_model.py` from independent flux validation (`src/mrv/validation.py` in `kg CH4/ha/day` LOSO CV); verified by `audit_checks.py` C11 and `pytest`. |
| **F-03** | **Fabricated Sentinel-5P TROPOMI validation** (`03_train_and_predict_ml_methane.py` L325–329; `05_essential_ml_accuracy_future.py` L345–347) | `s5p_proxy = Seasonal_CH4_Tonnes * (1 + 0.12 * N(0, 0.1))` and `tropomi_sim = SOC*3.2 + Flood*28 + y_ch4/800 + N(0,3)`. | Target correlated against noisy target (`r = 0.9992` / `0.7577`) and presented as satellite validation. | Removed completely; verified by `audit_checks.py` C10. |
| **F-04** | **Unverifiable chamber benchmarks & unused calibration** (`data/raw/benchmarks/*.csv`; `01_ingest_all_open_geodata_and_chamber_benchmarks.py` L379; `02_biogeochemical_methane_engine.py` L65–74) | `n2o_flux_g_ha_day` generated via `np.random.normal`; CH₄ curves are smooth round numbers; `load_chamber_ground_truth()` return value is discarded at L65 and `1.25` fallback used at `03_train_and_predict_ml_methane.py` L230–232. | Self-confirming parity check (`24.66%` vs `25%` threshold) and zero empirical calibration. | Quarantined synthetic CSVs to `legacy/synthetic_benchmarks/`; created empty verified schema `data/validation/flux_observations.csv`; verified by C15. |
| **F-05** | **README & dashboard hard-coded literals contradict CSVs** (`07_update_readme.py` L160–168; `06_export_web_dashboard_assets.py` L598–602; `12_create_maps_from_user_shapefile.py` L240–276; `13_generate_block_field_maps.py` L360–383; `14_methane_analysis_from_user_shapefile.py` L370–415) | Hard-coded block strings (e.g., Patan `104,478` parcels / `18,342.1 ha` vs CSV `180,373` / `23,200.88 ha`). | Published tables contradict pipeline CSVs on every run. | Replaced with CSV-driven `src/mrv/reporting.py`; verified by `audit_checks.py` C06 and `test_readme_csv_consistency.py`. |
| **F-06** | **Unreproducible 14.4 M parcel census & synthetic jittered-grid scripts** (`01_incorporate_agriculture_field_blockwise.py` L90–94; `02_agribound_ftw_cropharvest_field_shapefiles.py` L100–113; `02_delineate_agricultural_fields.py` L134–150) | `district_*_ftw.parquet` is gitignored/absent; repo commits `19,800` and `49,500` sample polygons; two scripts generate synthetic jittered grids. | Headline `14,405,396` parcels cannot be reproduced from repo. | Rescoped all claims to committed `19,800`-polygon sample (`src/mrv/census.py`); archived synthetic scripts; logged missing parquet in `BLOCKERS.md`. |
| **F-07** | **Active rice area exceeds field footprint** (`01_extract_local_shapefile_kharif_rabi.py` L234, L250) | `Rice_ha` sums all FTW cropland polygons (any crop) and `01_extract...` scales Kharif by `(0.95 + 0.08 + N(0,0.02))`, yielding `1,494,006.8 ha` > `1,448,309.2 ha`. | Violates physical bound `rice_area <= field_area`. | Added `src/mrv/rice_mask.py` and `validate_rice_le_field()` raising `ValueError`; verified by C07 and `pytest`. |

### P1 — Major Methodological or Architectural Problems

| ID | Issue & Location | Cause | Impact | Correction & Verification |
|---|---|---|---|---|
| **F-08** | **Block key collision (`145` vs `146`) & `LGD_Code 3638` misassignment** (`chhattisgarh_blocks_essential.geojson`, `chhattisgarh_blocks_mrv.shp`, `cg_block_fields_summary.csv` L27) | Two blocks are named `NAWAGARH` (`3638` Bemetara at `81.72°E, 21.88°N`; `3647` Janjgir-Champa at `82.62°E, 21.89°N`). `3638` carried `District = Janjgir-Champa` in committed boundary files, causing `16` duplicate `(Block, Year, Season)` rows and leaving Bemetara-Nawagarh with `9` parcels (`0.97 ha`). `LGD_Code 7144` is official Baikunthpur (Korea). | Corrupted block totals and district joins. | Fixed `3638 -> Bemetara` in all boundary layers, enforced `block_id` joins via `validate_block_frame()`, re-joined 19,800 sample (`155` parcels in `3638`); verified by C03–C05. |
| **F-09** | **44 scripts / competing contradictory pipelines & duplicates** (`run_all.py`, `src/*.py`, `data/processed/shapefiles/`, `outputs/figures/`) | `run_all.py` executed two parallel pipelines (`1.99 Mt` vs `3.10 Mt` CH₄, `+56%` disagreement), plus 2 byte-identical shapefile pairs and 4 duplicate PNG groups. | Contradictory totals and unmaintainable codebase. | Consolidated into `src/mrv/` (`python -m mrv.run`), archived 44 scripts to `legacy/scripts/`, deleted duplicates; verified by C12. |
| **F-10** | **Theoretical AWD ceiling, rainfed inclusion & unverified VM0042 / US$/₹ claims** (`02_biogeochemical_methane_engine.py` L79, L143; `14_methane_analysis_from_user_shapefile.py` L379; `README.md`) | Applied `Beta(15,19)` mean (`~44%`) to 100% of area including rainfed Kharif; hard-coded `$15/tCO2e` and VM0042 badge (note Verra created **VM0051** for irrigated rice; VM0051 excludes rainfed rice). | Overstated credit potential (`$47.66 M`). | Implemented `src/mrv/scenarios.py` separating baseline/project/leakage/uncertainty/net potential, restricted AWD to irrigated control, removed revenue/VM0042 claims. |
| **F-11** | **"Marginal-holding" tenure inferences from polygon area** (`01_incorporate_agriculture_field_blockwise.py` L178; `14_methane_analysis_from_user_shapefile.py` L70) | Treated FTW polygon area `< 1 ha` as farmer landholding size. | Conflated segmentation size with land tenure. | Renamed to `pct_polygons_lt_1ha` and removed tenure claims. |
| **F-12** | **Flawed 10-test evaluation & spatial autocorrelation** (`03_train_and_predict_ml_methane.py` L104, L247–253; `05_essential_ml_accuracy_future.py` L278–303) | Moran's I used `var_I = 1/N` on noisy proxy coords (`Canal_Proximity`, `Inundation_Days`) or pseudo-coords (`Precip`, `LST`); Test 3/7 compared formula to itself; `05_train_ml_...` gave `CF_Alluvial` and `DSR` identical `17.34 kg/ha` predictions. | Invalid spatial statistics and masked bias (`RMSE = 73.31 kg/ha` on Phase 7 treatments). | Implemented `esda.Moran` with `libpysal` KNN weights, pre-registered `docs/VALIDATION_PLAN.md`, and `VALIDATION_REPORT.md`. |
| **F-13** | **Unsourced soil/UPAg/GW inputs & synthetic Voronoi boundaries** (`data/raw/boundaries/chhattisgarh_blocks_146.geojson`, `10_generate_soil_maps_and_typology.py` L132–160, `01_ingest_geodata_and_chamber_benchmarks.py` L145–159) | Raw boundaries were 4-vertex rectangles from `01_fetch_adm3_and_benchmarks.py`; soil shapefile and ICRISAT/UPAg CSV used `np.random`. | False attribution to SoilGrids and ICRISAT/UPAg. | Replaced boundaries with real LGD polygons, removed synthetic soil shapefile and false ICRISAT CSV; logged authentic downloads in `BLOCKERS.md`. |

### P2 — Reproducibility & Software Quality

| ID | Issue | Evidence | Correction & Verification |
|---|---|---|---|
| **F-14** | Unpinned dependencies & missing imports | `requirements.txt` used `>=`; `pyarrow`, `joblib`, `pyyaml` missing. | Pinned `requirements.txt` (`==`), added `requirements.lock.txt` and `.python-version`; C13/C14 PASS. |
| **F-15** | Pipeline cannot run from clean clone & auto-pushes to `main` | `04_push_to_github.py` ran `git push origin main` at Stage 17 of `run_all.py`. | Removed auto-push; `python -m mrv.run --dry-run` works cleanly offline; C12 PASS. |
| **F-16** | Hard-coded paths, `ee-akshitvaishnavonline`, scattered `seed=42` | Repeated across >15 scripts. | Centralized in `config.yaml`, `src/mrv/config.py`, and `EE_PROJECT_ID` env var. |
| **F-17** | No `pytest` tests or quality CI | `.github/workflows/pages.yml` deployed Pages only. | Added `tests/` suite and `.github/workflows/ci.yml` (`ruff`, `bandit`, `pytest`, `audit_checks`). |
| **F-18** | Large/duplicate binaries (`~529 MB` repo) | `154.5 MB` in 146 block PNGs, `15.3 MB` RF `.joblib`, duplicate shapefiles/GeoJSONs. | Removed duplicates, 146 PNGs, pickled models, redundant GeoJSONs; kept single 19,800-polygon FTW sample shapefile (`7.76 MB` `.dbf`). |
| **F-19** | Inconsistent CRS & UTM-only area | `chhattisgarh_blocks_essential.shp` shipped `CRS84` `.prj`; Chhattisgarh reaches `84.4°E`. | Standardized `EPSG:4326` storage, `EPSG:32644` analysis, `ESRI:102028` equal-area (`-0.03%` statewide / `0.19%` max block diff vs UTM 44N); `load_vector` asserts CRS. |
| **F-20** | Unlinked pickled `.joblib` models | Version-fragile binaries trained on synthetic panels. | Removed fabricated models; `MODEL_CARD.md` and `VALIDATION_PLAN.md` require JSON/UBJ + data hash when `n >= 30`. |

### P3 — Documentation & Presentation

| ID | Issue | Correction |
|---|---|---|
| **F-21** | Promotional claims ("production-grade", "Zero Data Fabrication", "10/10", "Verra VM0042") | Replaced with honest sample/scaffold status and limitations in `README.md`, `index.html`, `gee_app/chhattisgarh_mrv_explorer.js`. |
| **F-22** | Inaccurate directory tree & colliding figure numbers | Removed stale colliding figures and updated `README.md`. |
| **F-23** | Unverified `GWP = 27.9`, `EF_c = 1.32`, and "Tier-2" wording | Documented AR6 non-fossil `27.0` vs `27.9` vs fossil `29.8`, IPCC 2019 Refinement South Asia `EF_c = 0.85` (global `1.19`), and labelled "IPCC 2019 Refinement-style" in `METHODOLOGY.md`. |
| **F-24** | Auto-generated contradicting `MODEL_DIAGNOSTICS.md` & `CODERABBIT_CODEBASE_AUDIT_REPORT.md` | Regenerated truthful `MODEL_DIAGNOSTICS.md` & `VALIDATION_REPORT.md`; archived old CodeRabbit report to `docs/archive/`. |
| **F-25** | Missing data dictionary, licence notices, `LICENSE`, `CITATION.cff` | Added `DATA_DICTIONARY.md`, `NOTICE_THIRD_PARTY_DATA.md`, `LICENSE`, `CITATION.cff`, `data/MANIFEST.csv`. |
