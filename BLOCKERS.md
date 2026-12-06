# Blockers — Missing Real Inputs & User Decisions

Per project policy, no missing observational or administrative input has been fabricated or substituted with placeholder numbers. The following items are blocked pending user-supplied inputs or decisions:

---

## 1. Google Earth Engine Project ID & Credentials (`F-01`, `F-13`)
- **What is needed**:
  - Environment variable `EE_PROJECT_ID` set to a valid GCP project with Earth Engine enabled, plus authenticated Earth Engine credentials (`earthengine authenticate` or service account key outside git).
- **Why**: Live multi-sensor extraction (`COPERNICUS/S1_GRD`, `COPERNICUS/S2_SR_HARMONIZED`, `UCSB-CHG/CHIRPS/DAILY`, `MODIS/061/MOD11A2`, `projects/soilgrids-isric/*`, `JRC/GSW1_4/GlobalSurfaceWater`) in `src/mrv/gee_extract.py` cannot execute without GEE auth.
- **Where to get it**: Google Earth Engine / Google Cloud Console (`ee.Initialize(project=os.environ["EE_PROJECT_ID"])`).
- **Expected output once unblocked**: `data/interim/gee_predictors_panel.csv` + `data/interim/gee_predictors.provenance.json`.
- **Current status**: `python -m mrv.run --stage features --dry-run` validates the 146-block geometry and writes the query/provenance schema without data.

## 2. Full 14.4 M FTW Parcel Census GeoParquet (`F-06`)
- **What is needed**:
  - The 33 district GeoParquet files (`data/processed/district_fields/district_*_ftw.parquet`) or source `agriculture_field.shp` + FTW release version/tile list/licence.
- **Why**: Only the `19,800`-polygon (`600`/district) sample shapefile (`data/processed/shapefiles/chhattisgarh_agribound_ftw_agriculture_field.shp`) is committed in the repository. Rebuilding a state-wide field census requires the full parcel geometries.
- **Expected format**: GeoParquet with WKB `geometry` (`EPSG:4326`), `confidence_mean`, and original tile/product metadata.
- **Current status**: Claims in `README.md` and `index.html` have been rescoped strictly to the committed `19,800`-polygon sample (`1,953.58 ha`).

## 3. Ground-Reference Rice / Non-Rice Points (`F-07`)
- **What is needed**:
  - `data/validation/rice_ground_reference.csv` with columns: `point_id, lat, lon, district_name, block_id, year, season, is_rice (0/1), crop_type, source, collection_date`.
- **Why**: Required to calibrate and validate the Sentinel-1 + Sentinel-2 rice mask (`src/mrv/rice_mask.py`) and report confusion matrix / area uncertainty.
- **Where to get it**: Field survey GPS points, state crop-cutting experiment (CCE) locations, or verified crop-type reference datasets.

## 4. Published Indian Rice CH₄ Flux Observations & Target Registry (`F-02`, `F-04`, `F-10`)
- **What is needed**:
  - Peer-reviewed Indian rice CH₄ flux studies (resolved DOIs/PDFs and table/page citations) to populate `data/validation/flux_observations.csv` (schema: `study_doi,site,lat,lon,year,season,cultivar,water_regime,organic_amendment,soil_class,soil_clay_pct,soil_soc_g_kg,soil_ph,method,n_replicates,flux_kg_ha_day,flux_sd,seasonal_kg_ha,notes`).
  - Confirmation of target crediting methodology (e.g., Verra **VM0051** *Improved Management in Rice Production Systems* vs. technical mitigation potential only) and verified irrigation water-control / adoption-scenario / deduction parameters.
- **Why**: Prior benchmark CSVs contained synthetic `np.random` N₂O draws and unverified smooth curves; evaluation in `src/mrv/validation.py` is currently `BLOCKED_NO_INDEPENDENT_OBSERVATIONS` (`n = 0`).

## 5. Official District Crop/Irrigation Statistics & CGWB Report (`F-07`, `F-13`)
- **What is needed**:
  - Raw downloaded CSV/XLSX tables from **ICRISAT-DLD** or **MoA&FW UPAg** (district-wise Kharif/Rabi rice area, yield, canal/tubewell irrigated area) and **CGWB Dynamic Ground Water Resources** block-wise extraction stage report (with exact URL, report year, and retrieval date) stored under `data/raw/benchmarks/`.
- **Why**: Needed to reconcile classified rice area (`F-07`), replace synthetic UPAg/GW tables (`F-13`), and restrict AWD abatement strictly to irrigated water-controlled blocks (`F-10`).

## 6. Unsimplified Official LGD / Survey of India Block Boundaries & GWP Standard (`F-01`, `F-23`)
- **What is needed**:
  - Official unsimplified Survey of India / India LGD ADM3 shapefile for Chhattisgarh (to replace the ~80 m simplified polygons in `data/raw/boundaries/chhattisgarh_blocks_146.geojson` if regulatory reporting requires survey-grade geometry).
  - User confirmation of intended `GWP100(CH4)` value: `config.yaml` currently uses **`27.0`** (IPCC AR6 WG1 Table 7.15 non-fossil CH₄) rather than `27.9` (intermediate WGI table value) or `28.0` (AR5).

## 7. Attached Audit Baseline Files (`Step 0`)
- **What was missing locally**: `audit_checks.py` and `audit-fixes.patch` referenced in the prompt were not present alongside `AUDIT_REPORT.md`. `audit_checks.py` was implemented directly from `AUDIT_REPORT.md` checks `C01`–`C15`.
