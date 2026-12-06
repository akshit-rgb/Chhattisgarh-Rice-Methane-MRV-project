# Third-Party Data Notices & Licences (F-25)

This repository integrates or references the following third-party datasets. Users reproducing the full pipeline must comply with each upstream dataset's licence and attribution terms:

1. **Fields of the World (FTW)** — Agricultural field boundary instance segmentation dataset.
   - Licence: CC-BY-4.0 (verify exact release tile licence when supplying raw parquet files).
   - Scope in repo: Only a `19,800`-polygon sample (`600`/district) is committed; full tiles are not included.
2. **Copernicus Sentinel-1 GRD & Sentinel-2 MSI** (`COPERNICUS/S1_GRD`, `COPERNICUS/S2_SR_HARMONIZED`).
   - Licence: Copernicus Sentinel Data Terms & Conditions (free, full, and open access via ESA / Google Earth Engine).
3. **ISRIC SoilGrids 250m v2.0** (`projects/soilgrids-isric`).
   - Licence: CC-BY-4.0 (ISRIC World Soil Information).
4. **CHIRPS Daily Precipitation** (`UCSB-CHG/CHIRPS/DAILY`).
   - Licence: Public domain / CC0 (Climate Hazards Center, UC Santa Barbara).
5. **NASA MODIS Land Surface Temperature** (`MODIS/061/MOD11A2`).
   - Licence: NASA EOSDIS Data Policy (open access with citation).
6. **EC JRC Global Surface Water v1.4** (`JRC/GSW1_4/GlobalSurfaceWater`).
   - Licence: Copernicus / EC JRC Open Data (Pekel et al., 2016, *Nature*).
7. **Administrative Boundaries (LGD ADM3)** — Originally derived from `yashveeeeeeer/india-geodata` (simplified ~80 m); verify against official Survey of India / India LGD boundaries before formal reporting.
8. **ICRISAT District Level Data (DLD) & MoA&FW UPAg / CGWB Dynamic Ground Water Resources** — Referenced for district crop statistics and groundwater extraction stages; raw tables are not committed and must be downloaded directly under their respective Government of India / ICRISAT open-data terms.
