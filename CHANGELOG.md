# Changelog

## [0.2.0] - 2026-12-06
### Added (`audit/scientific-and-technical-correction`)
- **Mitigation Scenarios (`src/mrv/scenarios.py`)**: Low/central/high AWD and DSR tiers separating baseline emissions, project emissions (including N₂O trade-offs), gross reductions, leakage deductions, uncertainty deductions, and net modelled mitigation potential with yield (`>= -5%`) and water-use (`>= 0%`) safeguards.
- **Complete Audit & Reconciliation Documentation**: Added `AUDIT_REPORT.md`, `VALIDATION_REPORT.md` (Phase 6 report reconciliation + Phase 7 chamber bias investigation), `METHODOLOGY.md`, `MODEL_CARD.md`, `LIMITATIONS.md`, and root `DATA_DICTIONARY.md`; expanded `README.md` to all 13 sections and updated `index.html` with explicit Observed/Modelled/Scenario/Validation/Uncertainty separation.
- **Expanded Test Suite**: Added `tests/test_scenarios.py` and `tests/test_geometry_and_errors.py`.

### Fixed
- **Block Key Integrity (`F-08`)**: Fixed `LGD_Code == 3638` (`NAWAGARH`) district misassignment (`Janjgir-Champa` -> `Bemetara`), separated the two Nawagarh blocks (`CG_LGD_3638` Bemetara vs `CG_LGD_3647` Janjgir-Champa), verified `LGD_Code == 7144` (Baikunthpur, Korea), enforced immutable `block_id` joins across all modules, and eliminated the corrupted 9-parcel Bemetara-Nawagarh summary row.
- **Boundary & CRS Integrity (`F-01`, `F-19`)**: Replaced synthetic 4-vertex polygons in `data/raw/boundaries/` with real 146-block / 33-district LGD polygons (`EPSG:4326`), standardized projected shapefile CRS (`EPSG:32644`) across `data/processed/shapefiles/` (fixing the CRS84 `.prj` on `chhattisgarh_blocks_essential.shp`), and computed all areas in equal-area `ESRI:102028` (documenting `-0.03%` statewide / `0.19%` max block distortion vs UTM 44N).
- **Rice Area vs Field Area (`F-07`)**: Separated `field_area_ha` from classified `rice_area_ha` in `src/mrv/rice_mask.py` with explicit `0 <= rice_area_ha <= field_area_ha` enforcement.
- **Canonical Pipeline & Deduplication (`F-09`, `F-15`)**: Replaced 44 competing scripts with a single canonical `src/mrv/` package (`python -m mrv.run`), removed automatic `git push` (`04_push_to_github.py`), deleted byte-identical duplicate shapefiles/figures and 146 oversized per-block PNGs (`154.5 MB`), and archived superseded code to `legacy/`.
- **Process Model, Uncertainty & Pre-Registered Validation (`F-02`, `F-03`, `F-04`, `F-10`, `F-12`, `F-23`)**: Implemented IPCC 2019 Refinement-style daily flux (`EF_c = 0.85 kg CH4 ha^-1 day^-1` South Asia default), seeded Monte Carlo uncertainty (`src/mrv/uncertainty.py`), `libpysal`/`esda` Moran's I and LOSO CV in intensive units (`src/mrv/validation.py`), and removed fabricated TROPOMI proxy tests and unbacked VM0042/USD/INR claims.
- **Engineering, Tests & Docs (`F-05`, `F-14`, `F-16`–`F-25`)**: Pinned dependencies (`requirements.txt`, `requirements.lock.txt`, `.python-version`), added `config.yaml`, `ruff.toml`, `audit_checks.py`, 15 `pytest` tests, GitHub Actions CI, `docs/DATA_DICTIONARY.md`, `docs/VALIDATION_PLAN.md`, `data/MANIFEST.csv`, `LICENSE`, `CITATION.cff`, `NOTICE_THIRD_PARTY_DATA.md`, `BLOCKERS.md`, and CSV-driven `README.md` / `index.html` / `MODEL_DIAGNOSTICS.md`.

### Withdrawn
- Withdrew all previously reported headline figures (`14,405,396` verified parcels, `258,457.1 t CH4/yr`, `3.18 MtCO2e`, `US$47.66M`, `R² = 0.94–0.9986`, `10/10 passed`, `TROPOMI r = 0.9992`) pending real external inputs in `BLOCKERS.md`.
