# Field Footprints Source & Scope Notice (F-06)

- **Committed Sample**: `data/processed/shapefiles/chhattisgarh_agribound_ftw_agriculture_field.shp`
  - **Polygon count**: `19,800` polygons (`600` sampled polygons per district × `33` districts).
  - **Product**: Fields of the World (FTW) 10 m field instance segmentation polygons (sampled subset).
  - **Licence**: Check upstream FTW release licence (`CC-BY-4.0` / model output terms; verify against original tile release).
  - **Scope Limitation**: These `19,800` polygons are a **sample** only, NOT a complete 14.4 M parcel census. They represent agricultural field boundaries (all crops), NOT verified rice-only area.
- **Missing Full Census Input (Blocker)**:
  - The full `14,405,396`-parcel census (`district_*_ftw.parquet` / `agriculture_field.shp`) is gitignored and absent from the repository. See `BLOCKERS.md`.
