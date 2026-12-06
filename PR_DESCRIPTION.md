# Pull Request: Resolve Audited Integrity, Scientific, and Engineering Issues (`resolve-all-issues`)

## Summary

This PR remediates the scientific, geospatial, data-integrity, and software-engineering findings (`F-01`–`F-25`) identified in `AUDIT_REPORT.md` without fabricating data or overwriting missing external inputs:

1. **Data & Key Integrity (`F-08`, `F-19`, `F-06`, `F-07`)**:
   - Fixed the `NAWAGARH` block-key collision (`LGD_Code = 3638` in `Bemetara` vs `3647` in `Janjgir-Champa`) and verified `LGD_Code = 7144` (`Baikunthpur`, Korea) against India LGD.
   - Replaced synthetic 4-vertex polygons in `data/raw/boundaries/` with real 146-block / 33-district LGD boundaries (`EPSG:4326`), fixed the CRS84 `.prj` on `chhattisgarh_blocks_essential.shp` (`EPSG:32644`), and computed all areas in equal-area `ESRI:102028` (documenting `-0.03%` statewide / `0.19%` max block distortion vs UTM 44N).
   - Rescoped parcel metrics strictly to the committed `19,800`-polygon FTW sample (`1,953.58 ha`), eliminating the unsupported `14.4 M` census claim and the corrupted 9-parcel Bemetara-Nawagarh row.
   - Separated `field_area_ha` from classified `rice_area_ha` with explicit `0 <= rice_area_ha <= field_area_ha` enforcement.
2. **Canonical Pipeline & Validation Redesign (`F-01`–`F-04`, `F-09`, `F-10`–`F-13`)**:
   - Consolidated 44 scripts into `src/mrv/` (`python -m mrv.run`) and archived legacy scripts, synthetic benchmarks, and legacy GEE apps under `legacy/`.
   - Removed automatic `git push`, byte-identical duplicate shapefiles/PNGs, and 146 oversized per-block PNGs (`154.5 MB`).
   - Built real GEE query extraction (`src/mrv/gee_extract.py` with `--dry-run` and `*.provenance.json` sidecar), an IPCC 2019 Refinement-style daily flux engine (`EF_c = 0.85 kg CH4/ha/day` South Asia default, `GWP100 = 27.0` AR6 non-fossil), seeded Monte Carlo uncertainty (`src/mrv/uncertainty.py`), and pre-registered LOSO validation (`src/mrv/validation.py` + `docs/VALIDATION_PLAN.md`) with `libpysal`/`esda` Moran's I.
   - Removed circular ML target validation, fabricated TROPOMI `s5p_proxy` tests, and unbacked Verra VM0042 / US$47.7M claims.
3. **Documentation, Tests & CI (`F-05`, `F-14`–`F-25`)**:
   - Added `config.yaml`, `ruff.toml`, pinned `requirements.txt` / `requirements.lock.txt` / `.python-version`, `docs/DATA_DICTIONARY.md`, `data/MANIFEST.csv`, `LICENSE`, `CITATION.cff`, `NOTICE_THIRD_PARTY_DATA.md`, `BLOCKERS.md`, `CHANGELOG.md`, `RESOLUTION_REPORT.md`, 15 `pytest` tests, and `.github/workflows/ci.yml`.
   - Regenerated `README.md`, `MODEL_DIAGNOSTICS.md`, `index.html`, and `gee_app/chhattisgarh_mrv_explorer.js` directly from committed CSVs/JSONs with explicit status/limitations banners.

## Verification

- `python audit_checks.py`: **15/15 passed**
- `ruff check .` & `ruff format --check .`: **passed**
- `bandit -r src -ll`: **0 issues**
- `pytest -q`: **15 passed**
- `python -m mrv.run --dry-run`: **passed**

## Pending Blockers

Live GEE extraction, full 14.4 M parcel census rebuild, rice classifier ground-reference calibration, official ICRISAT/UPAg/CGWB reconciliation, and independent chamber validation remain blocked pending real inputs documented in [`BLOCKERS.md`](BLOCKERS.md).
