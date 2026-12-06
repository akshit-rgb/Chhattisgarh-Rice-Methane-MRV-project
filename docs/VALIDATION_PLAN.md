# Pre-Registered Validation Plan — Chhattisgarh Rice Methane MRV (F-02 / F-12)

This validation plan is pre-registered **before** executing model evaluation on independent observations. All verdicts are computed programmatically by `src/mrv/validation.py` against `data/validation/flux_observations.csv`.

---

## 1. Core Principles

1. **No Circular Validation**: The ML residual model (if enabled) must never be trained or evaluated on outputs of `process_model`. Validation targets **daily flux per hectare (`kg CH4 ha^-1 day^-1`)** — an intensive quantity — never block-total tonnes (which inflates $R^2$ via area scaling).
2. **Independent Ground Observations Only**: Evaluation uses peer-reviewed closed-chamber or eddy-covariance flux observations compiled in `data/validation/flux_observations.csv` with verified DOIs, coordinates, season, water regime, organic amendment, and soil metadata.
3. **No Fabricated Satellite Cross-Checks**: Synthetic TROPOMI proxies are prohibited. Regional comparisons with real Sentinel-5P XCH₄ (if added later) must be top-down regional mass-balance plausibility checks with stated ~5.5 km resolution and background/wetland/livestock confounding limits.
4. **Honest Handling of Insufficient Data**:
   - If `n < 30` independent site-season observations are present in `data/validation/flux_observations.csv`, the optional ML residual correction is **disabled**, and the pipeline ships the IPCC 2019 Refinement-style `process_model` with Monte Carlo parameter uncertainty only.
   - If `n == 0` (no verified observations supplied yet), validation status is reported as `BLOCKED` (logged in `BLOCKERS.md`), never substituted with synthetic numbers.

---

## 2. Cross-Validation Design & Metrics

- **Cross-Validation Schemes**:
  - **Leave-One-Site-Out (LOSO)**: Hold out all observations from one experimental site at a time.
  - **Leave-One-District-Out (LODO)**: Hold out all observations from one district at a time (where district metadata is present).
- **Metrics** (in physical units `kg CH4 ha^-1 day^-1`, with `1,000`-resample bootstrap 95% confidence intervals):
  - Mean Bias (`mean(pred - obs)`)
  - Root Mean Squared Error (`RMSE`)
  - Mean Absolute Error (`MAE`)
  - Lin's Concordance Correlation Coefficient (`CCC`)
  - Sample size (`n`) and explicit site list

---

## 3. Pre-Registered Acceptance Thresholds (from `config.yaml`)

| Check | Metric | Threshold | Verdict Rule |
|---|---|---|---|
| Data sufficiency for ML residual model | `n_observations` | `>= 30` across `>= 3` sites | Computed dynamically; otherwise `ML_DISABLED` |
| Intensive daily flux accuracy (LOSO CV) | `RMSE (kg CH4 ha^-1 day^-1)` | `<= 0.50` | `PASS` if `<= 0.50` else `FAIL` |
| Agreement with observations (LOSO CV) | `Lin's CCC` | `>= 0.60` | `PASS` if `>= 0.60` else `FAIL` |
| Spatial residual autocorrelation | `Moran's I` (`esda.Moran` with `libpysal` weights) | `p >= 0.05` (999 permutations) | Computed only when `>= 10` spatially distinct sites exist |

Every verdict is computed in code; no `"PASSED"` literal or post-hoc threshold adjustment is permitted.
