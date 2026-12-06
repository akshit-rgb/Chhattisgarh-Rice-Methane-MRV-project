# Model Diagnostics & Independent Validation Status

- **Generated (UTC)**: `2026-12-06T04:26:31.093562+00:00`
- **Validation Status**: `BLOCKED_NO_INDEPENDENT_OBSERVATIONS`
- **Independent Observations (`data/validation/flux_observations.csv`)**: `0`
- **ML Residual Correction Enabled**: `False`
- **Verdict**: `BLOCKED`

## Methodological Notes
- Prior synthetic diagnostics and circular ML claims were withdrawn because they evaluated models trained on a closed-form formula of pseudo-random predictors and correlated the target with itself plus noise. See [`VALIDATION_REPORT.md`](VALIDATION_REPORT.md) for full Phase 6/7 reconciliation.
- The baseline estimator is an **IPCC 2019 Refinement-style process calculation** (`EF_c = 0.85 kg CH4 ha^-1 day^-1` South Asia default, Vol. 4 Ch. 5 Table 5.11) with seeded Monte Carlo parameter uncertainty propagation (`src/mrv/uncertainty.py`).
- Pre-registered acceptance criteria are defined in [`docs/VALIDATION_PLAN.md`](docs/VALIDATION_PLAN.md). Evaluation remains blocked until verified peer-reviewed Indian rice flux observations are added to `data/validation/flux_observations.csv` (see [`BLOCKERS.md`](BLOCKERS.md)).
