# Data Dictionary — Chhattisgarh Rice Methane MRV

This document defines the canonical schema, units, coordinate reference systems, administrative identifiers, and missing-value rules for the Chhattisgarh Rice Methane MRV pipeline (`src/mrv/`).

---

## 1. Administrative Hierarchy & Key Integrity (F-08)

- **State**: Chhattisgarh, India (`33` districts, `146` Community Development blocks).
- **Primary Join Key (`block_id` / `LGD_Code`)**:
  - `block_id` (`str`): Immutable string identifier `CG_LGD_<LGD_Code>` (e.g., `CG_LGD_3638`).
  - `LGD_Code` (`int`): Official Local Government Directory (LGD) block code.
  - **Never join or group by `block_name` or `Block`.**
- **Documented Block-Name Collision & Code Notes**:
  - **Nawagarh collision**: Two distinct blocks share the name `NAWAGARH`:
    - `LGD_Code = 3638` (`block_id = CG_LGD_3638`), **Bemetara** district (centroid `81.7173°E, 21.8785°N`). In upstream committed files, this polygon carried an erroneous `District = "Janjgir-Champa"` label; corrected to `"Bemetara"` in canonical layers.
    - `LGD_Code = 3647` (`block_id = CG_LGD_3647`), **Janjgir-Champa** district (centroid `82.6173°E, 21.8930°N`).
    - Historical corrupted output: prior census tables reported `LGD_Code = 3638` with only `9` parcels (`0.97 ha`) due to district-partition mismatch before fixing `3638 -> Bemetara`.
  - **LGD Code `7144` (`Baikunthpur`, Korea district)**: Verified official LGD block code for Baikunthpur (replacing legacy `3674` after district/block reorganization); codes `3590–3735` (excluding `3674`) plus `7144` total exactly `146` blocks.
- **Hierarchy Definitions**:
  - **District**: Administrative ADM2 unit (`33` districts, dissolved from the `146` ADM3 block polygons).
  - **Block**: Administrative ADM3 Community Development Block (`146` blocks).
  - **Village**: ADM4 / Census village level (not modelled in the current block-level pipeline; only block and parcel-sample geometries are used).
- **Mandatory Integrity Invariants** (enforced via `ValueError` in `src/mrv/io.py`, never `assert`):
  - Exactly `146` unique `block_id` / `LGD_Code` values.
  - Exactly `33` unique `district_name` / `District` values.
  - Unique `(block_id, season, year)` primary key on every panel table.

---

## 2. Coordinate Reference Systems & Area Distortion (F-19)

| Purpose | CRS | Notes |
|---|---|---|
| Exchange & Storage | `EPSG:4326` | GeoJSON / GeoPackage exchange layers (`data/raw/boundaries/`, web exports). |
| Spatial Analysis & Cartography | `EPSG:32644` | WGS 84 / UTM Zone 44N. Used for metric distance (e.g., canal proximity) and map plates. |
| Area Computation | `ESRI:102028` | Asia South Albers Equal Area Conic. Used for all parcel, block, and rice area totals (`ha`). |

**Distortion Bound**: Chhattisgarh spans approximately `80.2°E–84.4°E` (eastern Jashpur/Raigarh extend slightly east of the UTM Zone 44N `84°E` boundary). Measured across all 146 block polygons:
- Statewide total area in `EPSG:32644` (`13,513,456.51 ha`) vs `ESRI:102028` (`13,517,481.44 ha`): **-0.0298%** difference.
- Maximum single-block area difference: **0.1911%**.

---

## 3. Season & Phenology Definitions

- **Kharif** (Monsoon): `YYYY-06-15` to `YYYY-11-15` (153-day nominal window).
- **Rabi** (Winter/Summer *Garma Dhan*): `YYYY-01-15` to `YYYY-05-15` (120-day nominal window, 121 in leap years).
- **Missing-Value Rule**: Missing satellite/environmental values must remain `NaN` (`null`) and be flagged in provenance sidecars; never fill missing observations with random draws or silent fallback constants.

---

## 4. Core Variables

| Variable | Unit | Source / Method | Spatial Resolution / Aggregation | Missing-Value Rule |
|---|---|---|---|---|
| `block_id` | string | Derived `CG_LGD_<LGD_Code>` | Block (ADM3) | Required, non-null, unique per block |
| `LGD_Code` | integer | India LGD | Block (ADM3) | Required, non-null, 146 unique |
| `district_name` | string | India LGD / ADM2 | District (ADM2), 33 unique | Required, non-null |
| `block_name` | string | India LGD / ADM3 | Block (ADM3) | Required, non-null |
| `year` | integer | Calendar year (`2019–2026`) | Seasonal panel | Required |
| `season` | string | `Kharif` or `Rabi` | Seasonal panel | Required |
| `block_area_ha` | ha | `ESRI:102028` polygon area / 10,000 | Block polygon | Required, `> 0` |
| `field_sample_count` | count | Spatial join of committed FTW sample polygons | Block (sample only, not full census) | `0` if zero sample polygons in block |
| `field_sample_area_ha` | ha | Sum of `ESRI:102028` area of sample polygons | Block (sample only) | `0.0` if zero sample polygons |
| `field_area_ha` | ha | Total cropland/FTW polygon area (any crop) | Block | `NaN` if full census unavailable |
| `rice_area_ha` | ha | Classified paddy rice area (`S1` + `S2` mask) | Block; invariant `0 <= rice_area_ha <= field_area_ha` | `NaN` if classifier unvalidated/unrun |
| `inundation_days` | days | S1 SAR flooded-pass fraction (`VV < -15 dB`, JRC masked) × season days | Block mean | `NaN` if GEE unrun |
| `flood_frequency` | fraction `[0, 1]` | Fraction of S1 IW passes below threshold | Block mean | `NaN` if GEE unrun |
| `vv_dry_db` | dB | S1 VV pre-season dry baseline median | Block mean | `NaN` if GEE unrun |
| `msd_rebound_db` | dB | S1 VV mid-season drainage rebound amplitude | Block mean | `NaN` if GEE unrun |
| `savi_mean` | unitless | S2 `1.5 * (B8 - B4) / (B8 + B4 + 0.5)` | Block seasonal median | `NaN` if GEE unrun |
| `lswi_mean` | unitless | S2 `(B8 - B11) / (B8 + B11)` | Block seasonal median | `NaN` if GEE unrun |
| `lst_celsius` | °C | MODIS `MOD11A2` daytime LST (`* 0.02 - 273.15`) | Block seasonal mean | `NaN` if GEE unrun |
| `precip_season_mm` | mm | CHIRPS `DAILY` seasonal sum | Block seasonal mean | `NaN` if GEE unrun |
| `soc_g_kg` | g kg⁻¹ | ISRIC SoilGrids 250 m (`0–30 cm`) | Block mean | `NaN` if GEE unrun |
| `clay_pct` | % | ISRIC SoilGrids 250 m (`0–30 cm`) | Block mean | `NaN` if GEE unrun |
| `soil_ph` | pH (H₂O) | ISRIC SoilGrids 250 m (`0–30 cm`) | Block mean | `NaN` if GEE unrun |
| `canal_proximity_km` | km | Euclidean distance from block centroid/geometry to WRIS rivers/canals in `EPSG:32644` | Block | `NaN` if hydrology missing |
| `water_regime` | category | `continuously_flooded`, `single_drainage`, `multiple_drainage`, `rainfed_regular`, `rainfed_drought_prone` | Block-season | Required for process model |
| `rice_yield_t_ha` | t ha⁻¹ | Official ICRISAT-DLD / UPAg district statistics | District / Block | `NaN` until real tables supplied |
| `ef_daily_kg_ha_day` | kg CH₄ ha⁻¹ d⁻¹ | IPCC 2019 Refinement-style process calculation (`EF_c * SF_w * SF_p * SF_o * SF_s * f_T`) | Block-season | `NaN` if inputs missing |
| `seasonal_ch4_kg_ha` | kg CH₄ ha⁻¹ | `ef_daily_kg_ha_day * inundation_days` | Block-season | `NaN` if inputs missing |
| `seasonal_ch4_tonnes` | t CH₄ | `(seasonal_ch4_kg_ha * rice_area_ha) / 1000.0` | Block-season | `NaN` if inputs missing |
| `seasonal_co2e_tonnes` | t CO₂e | `seasonal_ch4_tonnes * GWP100_CH4` (`27.0` AR6 non-fossil default in `config.yaml`) | Block-season | `NaN` if inputs missing |
