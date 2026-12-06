# Chhattisgarh Rice Methane MRV Pipeline

> **Project Status: Rebuilt Canonical Pipeline — Sample & Scaffold Only (Unvalidated)**
>
> All previously reported headline figures (full parcel census, annual CH4 tonnage, carbon revenue, circular ML R2, and registry compliance badges) have been **withdrawn** because the prior scripts used pseudo-random predictor generation, trained ML on a closed-form equation of its own inputs, and lacked committed source parquets and verified field observations. See [`RESOLUTION_REPORT.md`](RESOLUTION_REPORT.md) and [`BLOCKERS.md`](BLOCKERS.md).

---

## Summary of Committed Data (Computed from Outputs)

| Metric | Value | Scope / Source |
|---|---:|---|
| Administrative Blocks | **146** | [`data/raw/boundaries/chhattisgarh_blocks_146.geojson`](data/raw/boundaries/chhattisgarh_blocks_146.geojson) |
| Administrative Districts | **33** | [`data/raw/boundaries/chhattisgarh_districts_33.geojson`](data/raw/boundaries/chhattisgarh_districts_33.geojson) |
| Total State Polygon Area (`ESRI:102028`) | **13,517,481.63 ha** | Equal-area Albers (`EPSG:32644` differs by -0.03% statewide) |
| Committed FTW Sample Polygons | **19,800** | [`chhattisgarh_agribound_ftw_agriculture_field.shp`](data/processed/shapefiles/chhattisgarh_agribound_ftw_agriculture_field.shp) (`600`/district sample, all crops) |
| Committed FTW Sample Area | **1,953.58 ha** | Sample polygon footprint only — **not** rice-only area and **not** a full state census |
| Independent Flux Observations | **0** | [`data/validation/flux_observations.csv`](data/validation/flux_observations.csv) (Validation status: `BLOCKED_NO_INDEPENDENT_OBSERVATIONS`) |

---

## Committed FTW Sample Summary (Top 8 by Sample Area & Both Nawagarh Blocks)

Generated directly from [`outputs/reports/block_field_sample_summary.csv`](outputs/reports/block_field_sample_summary.csv) using immutable `block_id` joins:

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

---

## Method Summary & Equations

- **Coordinate Reference Systems**: Exchange files stored in `EPSG:4326`; spatial proximity/cartography in `EPSG:32644`; all areas computed in equal-area `ESRI:102028` (see [`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md)).
- **Rice Area Mask (`src/mrv/rice_mask.py`)**: Separates total field footprint (`field_area_ha`) from seasonal paddy rice area (`rice_area_ha`) using Sentinel-1 flood-pulse and Sentinel-2 SAVI/LSWI phenology, enforcing `0 <= rice_area_ha <= field_area_ha`.
- **Process Emissions Model (`src/mrv/process_model.py`)**: IPCC 2019 Refinement-style process calculation (not Tier 2):
  $$\text{EF}_i = \text{EF}_c \cdot SF_w \cdot SF_p \cdot SF_o \cdot SF_s \cdot Q_{10}^{(T - 28)/10}$$
  with South Asia regional default $\text{EF}_c = 0.85\text{ kg CH}_4\text{ ha}^{-1}\text{ d}^{-1}$ (2019 Refinement Vol. 4 Ch. 5 Table 5.11), seasonal $\text{CH}_4 = \text{EF}_i \cdot \text{inundation\_days} \cdot \text{rice\_area\_ha} / 1000$ (t $\text{CH}_4$), and $\text{CO}_2\text{e} = \text{CH}_4 \cdot 27.0$ (configured `gwp100_ch4` in [`config.yaml`](config.yaml)).
- **Uncertainty (`src/mrv/uncertainty.py`)**: Seeded Monte Carlo parameter uncertainty propagation (never presented as validation).
- **Validation (`src/mrv/validation.py`)**: Pre-registered LOSO/LODO evaluation in $\text{kg CH}_4\text{ ha}^{-1}\text{ d}^{-1}$ against independent studies ([`docs/VALIDATION_PLAN.md`](docs/VALIDATION_PLAN.md)).

---

## Known Limitations & Blockers

1. **No Live GEE Execution**: `EE_PROJECT_ID` and credentials were not provided (`src/mrv/gee_extract.py` supports `--dry-run`).
2. **Full 14.4 M Parcel Census Absent**: Source `district_*_ftw.parquet` files are not committed; only the 19,800-polygon sample is present.
3. **No Ground-Reference Rice Points**: Seasonal rice classifier accuracy cannot be measured until ground points are supplied.
4. **No Independent Flux Validation Rows**: `data/validation/flux_observations.csv` has 0 verified rows (`validation_summary.json` status: `BLOCKED_NO_INDEPENDENT_OBSERVATIONS`).
5. **No Official District/Groundwater Tables**: Synthetic ICRISAT/UPAg/chamber CSVs were quarantined to `legacy/synthetic_benchmarks/`.

See [`BLOCKERS.md`](BLOCKERS.md) for exact required inputs and file formats.

---

## Reproducing

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt -r requirements-dev.txt
python -m mrv.run --dry-run
python audit_checks.py
pytest -q
ruff check . && ruff format --check .
bandit -r src -ll
```

## Data Sources & Licences

See [`NOTICE_THIRD_PARTY_DATA.md`](NOTICE_THIRD_PARTY_DATA.md), [`LICENSE`](LICENSE), and [`CITATION.cff`](CITATION.cff).
