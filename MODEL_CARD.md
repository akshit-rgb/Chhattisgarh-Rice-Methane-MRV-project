# Model Card — Chhattisgarh Rice Methane MRV (`MODEL_CARD.md`)

- **Model / Estimator Name**: `chhattisgarh-rice-methane-mrv`
- **Version**: `0.2.0` (`audit/scientific-and-technical-correction`)
- **Primary Estimator**: Deterministic IPCC 2019 Refinement-style process model (`src/mrv/process_model.py`) + seeded Monte Carlo parameter uncertainty propagation (`src/mrv/uncertainty.py`).
- **ML Residual Model Status**: **DISABLED (`ml_residual_enabled = false`)** — requires `n >= 30` verified independent observations across `>= 3` sites in `data/validation/flux_observations.csv`. All legacy pickled `.joblib` models trained on synthetic formula targets were withdrawn.

## Intended Use & Out-of-Scope Uses
- **Intended Use**: Reproducible research scaffold, geometry/CRS integrity enforcement, GEE multi-sensor query planning (`--dry-run`), and relative scenario exploration once real satellite and field inputs are supplied.
- **Out-of-Scope / Prohibited Uses**: Absolute state inventory reporting, carbon-credit issuance, or financial revenue claims without live GEE inputs, ground-validated rice classification, and multi-site chamber validation.

## Evaluation Data & Metrics
- **Validation Dataset**: [`data/validation/flux_observations.csv`](data/validation/flux_observations.csv) (`n = 0` verified rows currently).
- **Pre-Registered Protocol**: Leave-One-Site-Out & Leave-One-District-Out CV in `kg CH4 ha^-1 day^-1` with bootstrap 95% CIs (`docs/VALIDATION_PLAN.md`).
- **Current Verdict**: `BLOCKED_NO_INDEPENDENT_OBSERVATIONS` (`outputs/reports/validation_summary.json`).

## Provenance & Artifacts
- Code & dependency pins: `requirements.txt`, `requirements.lock.txt`, `.python-version`, `config.yaml`
- Data checksums: [`data/MANIFEST.csv`](data/MANIFEST.csv)
