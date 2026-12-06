# Resolution Report — Chhattisgarh Rice Methane MRV Audit (`F-01`–`F-25`)

**Branch:** `resolve-all-issues` (branched from `origin/main` `14dd0f0`)  
**Date:** 2026-12-06  
**Baseline Note:** `audit_checks.py` and `audit-fixes.patch` referenced in the prompt were not present in the local workspace or `Downloads`; `audit_checks.py` was implemented directly from `AUDIT_REPORT.md` (`C01`–`C15`).

---

## 1. Headline Numbers: Withdrawn vs. Reproduced

### Withdrawn Claims (Unsupported / Simulated)
- `14,405,396 verified FTW parcels (1,448,309.2 ha)` — source `district_*_ftw.parquet` files are gitignored and absent.
- `1,494,007 ha` Kharif active rice (> `1,448,309 ha` total fields) — simulated via `np.random` without a rice classifier.
- `258,457.1 t CH4/yr` (`7.21 MtCO2e`), `1.99 Mt` vs `3.10 Mt` multi-year totals — derived from `np.random` predictors and closed-form formula targets.
- `113,879 t CH4` AWD abatement, `3,177,225 tCO2e`, `US$47.66 M` (`₹398 Cr`), `"Verra VM0042 compliant"` — applied `Beta(15,19)` mean across rainfed Kharif without VM0051 water-control eligibility, adoption scenarios, or registry deductions.
- `99.5% marginal holdings` / `94.2% of methane from marginal holdings` — conflated FTW polygon area with agricultural landholdings.
- `R² = 0.94–0.9986`, `"10/10 PASSED"`, `"Sentinel-5P TROPOMI r = 0.9992"` — circular ML fit to a formula target and target-plus-noise proxy.

### Reproduced from Real Committed Data
- **Administrative Boundaries (`data/raw/boundaries/chhattisgarh_blocks_146.geojson`)**: `146` unique blocks (`block_id` / `LGD_Code`), `33` districts, total polygon area `13,517,481.44 ha` in `ESRI:102028` (`13,513,456.51 ha` in `EPSG:32644`, `-0.0298%` statewide / `0.1911%` max block distortion). `LGD_Code 3638` (`NAWAGARH`) corrected to `Bemetara`; `LGD_Code 7144` verified as `Baikunthpur`, Korea.
- **Committed FTW Sample (`data/processed/shapefiles/chhattisgarh_agribound_ftw_agriculture_field.shp`)**: `19,800` polygons (`600`/district × `33` districts), `1,953.58 ha` total sample area in `ESRI:102028`, covering all `146` blocks (`155` sample polygons in `CG_LGD_3638` Bemetara-Nawagarh; `142` in `CG_LGD_3647` Janjgir-Champa-Nawagarh). Reported in `outputs/reports/block_field_sample_summary.csv` strictly as a sample (all crops).

---

## 2. Finding-by-Finding Status (`F-01`–`F-25`)

| ID | Finding | Status | Commits | Key Files Touched | Verification |
|---|---|---|---|---|---|
| **F-01** | Predictor panel simulated with `np.random` | **Partially Fixed (Code Ready / Blocked on GEE Auth)** | `1bacdd2`, `310e272`, `39bb74b` | `src/mrv/gee_extract.py`, `data/raw/boundaries/chhattisgarh_blocks_146.geojson`, `legacy/scripts/`, `BLOCKERS.md` | `audit_checks.py` C08/C09 PASS; `python -m mrv.run --dry-run` plans 16 windows; live GEE run blocked on `EE_PROJECT_ID` + credentials |
| **F-02** | Circular ML target & intensive vs extensive modeling | **Partially Fixed (Process Model + Pre-Registered CV Ready / Blocked on Observations)** | `310e272`, `39bb74b` | `src/mrv/process_model.py`, `src/mrv/uncertainty.py`, `src/mrv/validation.py`, `docs/VALIDATION_PLAN.md` | `pytest -q` (golden & smoke tests pass); `audit_checks.py` C11 PASS; real-data validation blocked on `flux_observations.csv` (`n=0`) |
| **F-03** | Fabricated Sentinel-5P TROPOMI proxy validation | **Fixed** | `310e272`, `39bb74b` | `legacy/scripts/`, `MODEL_DIAGNOSTICS.md`, `audit_checks.py` | `audit_checks.py` C10 PASS (`s5p_proxy` / `tropomi_sim` / `0.9992` absent) |
| **F-04** | Unverifiable chamber benchmarks & random N₂O | **Blocked (Quarantined / Schema Ready)** | `1bacdd2`, `310e272` | `data/validation/flux_observations.csv`, `data/validation/SOURCE.md`, `legacy/synthetic_benchmarks/`, `BLOCKERS.md` | `audit_checks.py` C15 PASS; `mrv.run --stage validate` reports `BLOCKED_NO_INDEPENDENT_OBSERVATIONS` |
| **F-05** | Hard-coded numbers in README/dashboard/maps contradicting CSVs | **Fixed** | `310e272`, `39bb74b` | `src/mrv/reporting.py`, `README.md`, `index.html`, `gee_app/chhattisgarh_mrv_explorer.js` | `audit_checks.py` C06 PASS; `tests/test_readme_csv_consistency.py` & `tests/test_no_nprandom_and_literals.py` PASS |
| **F-06** | Unreproducible 14.4 M parcel census & synthetic jittered-grid scripts | **Partially Fixed (Rescoped to Sample / Blocked on Parquet)** | `1bacdd2`, `310e272`, `39bb74b` | `src/mrv/census.py`, `data/raw/field_footprints/SOURCE.md`, `legacy/scripts/`, `BLOCKERS.md` | `audit_checks.py` C01/C02 PASS; `mrv.run --stage census` outputs `19,800` sample polygons (`1,953.58 ha`) |
| **F-07** | Active rice area > field area; no rice mask | **Partially Fixed (Classifier & Invariant Implemented / Blocked on Ground Points)** | `310e272`, `39bb74b` | `src/mrv/rice_mask.py`, `src/mrv/io.py`, `tests/test_rice_mask_and_units.py`, `BLOCKERS.md` | `audit_checks.py` C07 PASS; `validate_rice_le_field` & `apply_rice_mask` pass tests; live calibration blocked on ground points |
| **F-08** | Block key collision (Nawagarh 145 vs 146, LGD 3638 & 7144) | **Fixed** | `1bacdd2`, `310e272`, `39bb74b` | `data/raw/boundaries/chhattisgarh_blocks_146.geojson`, `data/processed/district_name_crosswalk.csv`, `src/mrv/io.py`, `docs/DATA_DICTIONARY.md` | `audit_checks.py` C03/C04/C05 PASS; `tests/test_block_keys.py` PASS; `3638` = Bemetara (155 sample parcels), `7144` verified Baikunthpur |
| **F-09** | 44 scripts / competing contradictory pipelines & duplicates | **Fixed** | `1bacdd2`, `310e272`, `39bb74b` | `src/mrv/`, `run_all.py`, `legacy/scripts/`, `legacy/README.md` | `audit_checks.py` C12 PASS; 44 scripts archived; duplicate shapefiles/PNGs deleted |
| **F-10** | Theoretical AWD ceiling & unverified VM0042 / US$/₹ claims | **Fixed (Code Scoped / Claims Removed)** | `310e272`, `39bb74b` | `src/mrv/process_model.py`, `README.md`, `index.html`, `gee_app/chhattisgarh_mrv_explorer.js` | `tests/test_rice_mask_and_units.py::test_awd_excludes_rainfed_fields` PASS; VM0042/USD/INR claims removed |
| **F-11** | "Marginal holdings" tenure claims from polygon size | **Fixed** | `310e272` | `src/mrv/census.py`, `outputs/reports/block_field_sample_summary.csv`, `README.md` | Relabelled `pct_polygons_lt_1ha`; tenure claims removed |
| **F-12** | Flawed 10-test suite (circularity, hard-coded PASSED, Moran's I `1/N`) | **Fixed** | `310e272`, `39bb74b` | `src/mrv/validation.py`, `docs/VALIDATION_PLAN.md`, `MODEL_DIAGNOSTICS.md` | `libpysal` + `esda.Moran` implemented; dynamic thresholds in `config.yaml` |
| **F-13** | Unsourced soil, groundwater, and UPAg tables; synthetic Voronoi blocks | **Partially Fixed (Quarantined & Replaced Boundaries / Blocked on Raw Downloads)** | `1bacdd2`, `310e272` | `data/raw/boundaries/`, `data/raw/benchmarks/SOURCE.md`, `legacy/synthetic_benchmarks/`, `BLOCKERS.md` | `audit_checks.py` C02/C15 PASS; raw ICRISAT/UPAg/CGWB tables logged in `BLOCKERS.md` |
| **F-14** | Unpinned dependencies & missing `pyarrow`/`joblib` | **Fixed** | `0098216` | `requirements.txt`, `requirements-dev.txt`, `requirements.lock.txt`, `.python-version` | `audit_checks.py` C13/C14 PASS |
| **F-15** | Pipeline fails on clean clone & stage 17 auto-pushes to `main` | **Fixed** | `310e272`, `39bb74b` | `src/mrv/run.py`, `run_all.py`, `legacy/scripts/04_push_to_github.py` | `python -m mrv.run --dry-run` exits 0; `audit_checks.py` C12 confirms zero `git push` in `src/` |
| **F-16** | Hard-coded paths, GEE project ID, scattered seeds | **Fixed** | `0098216`, `310e272` | `config.yaml`, `src/mrv/config.py`, `src/mrv/gee_extract.py` | `audit_checks.py` C09 PASS; `EE_PROJECT_ID` read from env |
| **F-17** | No `pytest` suite or CI beyond Pages | **Fixed** | `39bb74b` | `tests/*.py`, `tests/fixtures/*`, `.github/workflows/ci.yml` | `pytest -q`: 15 passed in 4.48s |
| **F-18** | Large/duplicate binaries in Git (146 PNGs, RF `.joblib`, duplicate shapefiles) | **Partially Fixed** | `1bacdd2`, `39bb74b` | Deleted 146 PNGs (`154.5 MB`), `rf_chhattisgarh_methane_v2.joblib` (`15.3 MB`), redundant GeoJSONs & duplicate shapefiles | Remaining `>5 MB` artifact: `chhattisgarh_agribound_ftw_agriculture_field.dbf` (`7.76 MB`, kept as sole committed FTW sample) |
| **F-19** | Inconsistent CRS (`CRS84` `.prj`) & equal-area vs UTM 44N distortion | **Fixed** | `1bacdd2`, `310e272`, `39bb74b` | `src/mrv/io.py`, `data/processed/shapefiles/chhattisgarh_blocks_essential.prj`, `docs/DATA_DICTIONARY.md`, `tests/test_crs_and_areas.py` | `tests/test_crs_and_areas.py` PASS (`<0.10%` statewide, `<0.25%` per-block distortion) |
| **F-20** | Pickled model artifacts not tied to data | **Fixed (Withdrawn)** | `1bacdd2`, `310e272` | `models/*` removed; `docs/VALIDATION_PLAN.md` requires JSON/UBJ + model card when `n >= 30` | Verified `models/` empty until real observations enable ML residual model |
| **F-21** | Promotional README claims & badges | **Fixed** | `310e272`, `39bb74b` | `README.md`, `src/mrv/reporting.py` | Honest sample/scaffold status and limitations section generated from CSVs |
| **F-22** | Inaccurate directory tree & colliding figure numbers | **Fixed** | `1bacdd2`, `310e272` | `README.md`, `outputs/figures/` cleaned | Stale colliding figures removed |
| **F-23** | Unverified GWP (`27.9`) & `EF_c` (`1.32`) and "Tier-2" label | **Fixed (With Pending User Confirmation of GWP)** | `0098216`, `310e272` | `config.yaml`, `src/mrv/process_model.py`, `BLOCKERS.md` | Uses IPCC 2019 Refinement South Asia `EF_c = 0.85` & AR6 non-fossil `GWP100 = 27.0`; labelled "IPCC 2019 Refinement-style" |
| **F-24** | Auto-generated contradicting `MODEL_DIAGNOSTICS.md` & CodeRabbit report | **Fixed** | `310e272`, `39bb74b` | `MODEL_DIAGNOSTICS.md`, `docs/archive/CODERABBIT_CODEBASE_AUDIT_REPORT.md` | Regenerated truthful `MODEL_DIAGNOSTICS.md`; old report archived |
| **F-25** | Missing data dictionary, third-party licences, `LICENSE`, `CITATION.cff` | **Fixed** | `1bacdd2`, `310e272` | `docs/DATA_DICTIONARY.md`, `NOTICE_THIRD_PARTY_DATA.md`, `LICENSE`, `CITATION.cff`, `data/MANIFEST.csv` | All files created and verified |

---

## 3. Verification Outputs (Verbatim)

```text
=== audit_checks.py ===
[PASS] C01: Census module & field footprint provenance documented without unsupported 14.4M claim
[PASS] C02: No synthetic generators in active src/; raw blocks verified (min vertices=96)
[PASS] C03: Nawagarh LGD 3638/3647 and Baikunthpur LGD 7144 documented in docs/DATA_DICTIONARY.md
[PASS] C04: 146 unique block keys, 33 districts, LGD 3638 mapped to Bemetara
[PASS] C05: Corrupted Bemetara-Nawagarh (9-parcel) artifact removed/quarantined
[PASS] C06: No stale hard-coded literals in README or src/
[PASS] C07: Rice mask module present; field area distinguished from rice area
[PASS] C08: Zero random generation in ingest/extraction/census/rice_mask modules
[PASS] C09: Real GEE extraction module with provenance sidecar & env-var project ID
[PASS] C10: No fabricated TROPOMI validation present
[PASS] C11: Process model decoupled; validation restricted to independent flux observations
[PASS] C12: Canonical src/mrv/ pipeline only, no duplicates, no auto-push
[PASS] C13: All third-party imports accounted for in requirements.txt
[PASS] C14: Dependencies pinned with ==, lockfile and .python-version present
[PASS] C15: Validation schema valid; no misattributed ICRISAT/UPAg source labels

Summary: 15/15 passed, 0 failed

=== ruff check ===
All checks passed!

=== ruff format ===
29 files already formatted

=== bandit ===
No issues identified. (1402 lines scanned; 0 High, 0 Medium, 2 Low)

=== pytest ===
15 passed in 4.48s
```
