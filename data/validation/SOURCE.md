# Validation Flux Observations Provenance (F-04)

`flux_observations.csv` holds independent closed-chamber or eddy-covariance CH₄ flux measurements from published, peer-reviewed Indian rice studies.

**Current Status**: Schema initialized with 0 verified rows. Previously committed benchmark CSVs contained synthetic `np.random` N₂O draws and unverified curves, so they were quarantined to `legacy/synthetic_benchmarks/`.

To populate `flux_observations.csv`, every row must include:
- A resolved, verified `study_doi`
- Exact coordinates (`lat`, `lon`), `year`, `season`, `cultivar`, `water_regime`, `organic_amendment`
- Soil properties as reported in the paper (`soil_class`, `soil_clay_pct`, `soil_soc_g_kg`, `soil_ph`)
- Measurement `method` and `n_replicates`
- Measured `flux_kg_ha_day`, `flux_sd`, `seasonal_kg_ha`
- `notes` recording the exact page/table/figure in the source paper.

See `BLOCKERS.md` for the pending user-supplied study list/PDFs.
