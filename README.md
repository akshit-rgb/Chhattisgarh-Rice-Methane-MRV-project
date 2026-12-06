# Chhattisgarh Rice Methane MRV Pipeline (`v0.2.0`)

> **Status: Scientifically Audited Canonical Scaffold — Sample Only (Unvalidated)**
>
> All previously reported headline figures (full parcel census, annual CH4 tonnage, carbon revenue, circular ML R2, and registry compliance badges) have been **withdrawn** because the prior scripts used pseudo-random predictor generation, trained ML on a closed-form equation of its own inputs, and lacked committed source parquets and verified field observations. See [`AUDIT_REPORT.md`](AUDIT_REPORT.md), [`VALIDATION_REPORT.md`](VALIDATION_REPORT.md), and [`BLOCKERS.md`](BLOCKERS.md).

---

## 1. Project Objectives

Provide a transparent, reproducible, config-driven Measurement, Reporting, and Verification (MRV) software architecture for block-level paddy rice methane (`CH4`) accounting, uncertainty propagation, and mitigation scenario screening across Chhattisgarh, India, strictly separating observed inputs, remote-sensing indicators, modelled estimates, and independent validation.

## 2. Study Area

- **Region**: Chhattisgarh, India (`33` districts, `146` Community Development blocks; total polygon area `13,517,481.63 ha` in equal-area `ESRI:102028`).
- **Block Key Resolution**: Corrected `LGD_Code = 3638` (`NAWAGARH`, Bemetara) vs `LGD_Code = 3647` (`NAWAGARH`, Janjgir-Champa), and verified `LGD_Code = 7144` (`BAIKUNTHPUR`, Korea).
- **Seasons**: Kharif monsoon (`06-15` to `11-15`) and Rabi summer *Garma Dhan* (`01-15` to `05-15`).

## 3. System Architecture

Canonical package [`src/mrv/`](src/mrv/) driven by [`config.yaml`](config.yaml) and [`python -m mrv.run`](src/mrv/run.py):

`ingest -> census -> features -> rice_mask -> emissions -> scenarios -> validate -> report`

Legacy scripts (44 superseded scripts), synthetic benchmark CSVs, and old GEE dashboard scripts have been removed from `main` (preserved in pre-remediation git history at commit `14dd0f0`).

## 4. Data Sources & Committed Sample Summary

| Dataset / Metric | Value / Scope | Source File |
|---|---|---|
| Administrative Blocks | **146** (`33` districts) | [`data/raw/boundaries/chhattisgarh_blocks_146.geojson`](data/raw/boundaries/chhattisgarh_blocks_146.geojson) |
| Committed FTW Sample Polygons | **19,800** (`1,953.58 ha`) | [`chhattisgarh_agribound_ftw_agriculture_field.shp`](data/processed/shapefiles/chhattisgarh_agribound_ftw_agriculture_field.shp) (`600`/district sample, all crops) |
| Independent Flux Observations | **0** (`BLOCKED_NO_INDEPENDENT_OBSERVATIONS`) | [`data/validation/flux_observations.csv`](data/validation/flux_observations.csv) |
| GEE Multi-Sensor Query Spec | S1, S2, CHIRPS, MODIS, SoilGrids, JRC | [`src/mrv/gee_extract.py`](src/mrv/gee_extract.py) (live run blocked on auth) |

### Top 8 Blocks in Committed FTW Sample (Generated from CSV)

| District | Block | `block_id` (LGD) | Sample Polygons | Sample Field Area (ha) | Mean Polygon (ha) | Polygons < 1 ha (%) |
|---|---|---|---:|---:|---:|---:|
| Bemetara | BERLA | `CG_LGD_3631` (3631) | 211 | 54.12 | 0.2565 | 98.6% |
| Balrampur | KUSMI | `CG_LGD_3721` (3721) | 128 | 52.54 | 0.4105 | 98.4% |
| Balod | GURUR | `CG_LGD_3637` (3637) | 91 | 45.50 | 0.5000 | 98.9% |
| Durg | DHAMDHA | `CG_LGD_3632` (3632) | 235 | 42.00 | 0.1787 | 98.3% |
| Mungeli | MUNGELI | `CG_LGD_3611` (3611) | 209 | 39.44 | 0.1887 | 99.0% |
| Surajpur | SURAJPUR | `CG_LGD_3733` (3733) | 153 | 37.20 | 0.2431 | 99.3% |
| Raipur | ARANG | `CG_LGD_3694` (3694) | 236 | 33.18 | 0.1406 | 97.9% |
| Durg | PATAN | `CG_LGD_3639` (3639) | 210 | 32.90 | 0.1567 | 97.6% |

### Nawagarh Key-Collision Verification (`block_id` Join)

| District | Block | `block_id` (LGD) | Sample Polygons | Sample Field Area (ha) | Mean Polygon (ha) | Polygons < 1 ha (%) |
|---|---|---|---:|---:|---:|---:|
| Bemetara | NAWAGARH | `CG_LGD_3638` (3638) | 155 | 28.25 | 0.1822 | 99.4% |
| Janjgir-Champa | NAWAGARH | `CG_LGD_3647` (3647) | 142 | 18.26 | 0.1286 | 98.6% |

## 5. Processing Workflow

1. **`ingest`**: Assert CRS (`EPSG:4326` storage) and 146-block / 33-district key uniqueness (`src/mrv/io.py`).
2. **`census`**: Spatially aggregate committed FTW sample polygons by immutable `block_id` in `ESRI:102028` (`src/mrv/census.py`).
3. **`features`**: Build/execute GEE `reduceRegions` queries with provenance sidecars (`src/mrv/gee_extract.py`).
4. **`rice_mask`**: Classify seasonal rice area from S1+S2 indicators, enforcing `0 <= rice_area_ha <= field_area_ha` (`src/mrv/rice_mask.py`).
5. **`emissions`**: Compute IPCC 2019 Refinement-style daily/seasonal flux and Monte Carlo parameter uncertainty (`src/mrv/process_model.py`, `src/mrv/uncertainty.py`).
6. **`scenarios`**: Evaluate Low/Central/High AWD & DSR scenarios with N2O trade-offs, safeguards, leakage, and uncertainty deductions (`src/mrv/scenarios.py`).
7. **`validate` & `report`**: Run pre-registered LOSO/LODO CV (`src/mrv/validation.py`) and regenerate reports, dashboard, and SHA-256 `data/MANIFEST.csv` (`src/mrv/reporting.py`).

## 6. Methane Accounting Method

IPCC 2019 Refinement-style process calculation (not Tier 2; see [`METHODOLOGY.md`](METHODOLOGY.md)):

$$E_{CH_4} = \frac{A_{\text{rice}} \cdot (EF_c \cdot SF_w \cdot SF_p \cdot SF_o \cdot SF_s \cdot Q_{10}^{(T-28)/10}) \cdot D}{1000}$$

with South Asia regional default $EF_c = 0.85\text{ kg CH}_4\text{ ha}^{-1}\text{ d}^{-1}$ (Vol. 4 Ch. 5 Table 5.11) and IPCC AR6 non-fossil $\text{GWP}_{100}(\text{CH}_4) = 27.0$ (Table 7.15).

## 7. Machine-Learning Methodology

Residual ML correction is **disabled** (`ml_residual_enabled = false`) until `n >= 30` independent flux observations across `>= 3` sites are available in `data/validation/flux_observations.csv` ([`MODEL_CARD.md`](MODEL_CARD.md)). Prior circular ML models predicting block tonnes on synthetic inputs have been withdrawn.

## 8. Validation Approach

Pre-registered Leave-One-Site-Out and Leave-One-District-Out CV in intensive units (`kg CH4 ha^-1 day^-1`) with 1,000-resample bootstrap 95% CIs and `libpysal`/`esda` Moran's I ([`docs/VALIDATION_PLAN.md`](docs/VALIDATION_PLAN.md), [`VALIDATION_REPORT.md`](VALIDATION_REPORT.md)).

## 9. Dashboard Instructions

```bash
python run_dashboard.py
# Opens http://localhost:8000/index.html displaying observed sample counts & validation status
```

## 10. Installation Instructions

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt -r requirements-dev.txt
pip install -e . --no-deps
```

## 11. Reproduction Instructions

```bash
python -m mrv.run --dry-run
python -m mrv.run --stage census
python -m mrv.run --stage validate
python -m mrv.run --stage report
python audit_checks.py
pytest -q
ruff check . && ruff format --check .
bandit -r src -ll
```

## 12. Limitations

See [`LIMITATIONS.md`](LIMITATIONS.md) and [`BLOCKERS.md`](BLOCKERS.md): live GEE extraction, full 14.4 M parcel parquets, rice ground-reference points, official ICRISAT/UPAg/CGWB tables, and independent chamber observations are not currently available.

## 13. Future Improvements

Supply `EE_PROJECT_ID` + Earth Engine credentials, ingest official UPAg/CGWB tables, collect multi-site Chhattisgarh chamber/flux measurements, calibrate the S1/S2 rice classifier on field points, and validate residual ML corrections under LOSO CV.

## Data Licences & Documentation

- [`DATA_DICTIONARY.md`](DATA_DICTIONARY.md) | [`METHODOLOGY.md`](METHODOLOGY.md) | [`MODEL_CARD.md`](MODEL_CARD.md) | [`VALIDATION_REPORT.md`](VALIDATION_REPORT.md) | [`LIMITATIONS.md`](LIMITATIONS.md) | [`AUDIT_REPORT.md`](AUDIT_REPORT.md) | [`CHANGELOG.md`](CHANGELOG.md) | [`NOTICE_THIRD_PARTY_DATA.md`](NOTICE_THIRD_PARTY_DATA.md) | [`LICENSE`](LICENSE) | [`CITATION.cff`](CITATION.cff)
