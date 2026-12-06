# Quarantined Synthetic Benchmarks

These CSVs were previously stored under `data/raw/benchmarks/` and are archived here because:
- `icrisat_upag_chhattisgarh_tables.csv` was generated with `np.random.uniform()` in `01_ingest_geodata_and_chamber_benchmarks.py` while carrying a false `"source": "ICRISAT DLD & UPAg Chhattisgarh Portal (2019-2024 Synthesis)"` label.
- `india_closed_chamber_ground_truth.csv` and `essential_chamber_benchmarks.csv` contain `np.random.normal()` N₂O draws and unverified smooth curves with unresolved DOIs.

They must NOT be used as validation or observational inputs. See `BLOCKERS.md` and `data/validation/SOURCE.md`.
