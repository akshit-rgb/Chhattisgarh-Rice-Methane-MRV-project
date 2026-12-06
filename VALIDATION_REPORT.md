# Validation & Reconciliation Report (`VALIDATION_REPORT.md`)

**Branch:** `audit/scientific-and-technical-correction`  
**Current Independent Validation Status:** `BLOCKED_NO_INDEPENDENT_OBSERVATIONS` (`n = 0` verified rows in `data/validation/flux_observations.csv`)

---

## 1. Phase 6 — Reconciliation of Contradictory Legacy Reports

The original `origin/main` repository shipped three conflicting accuracy JSONs under `outputs/accuracy_audit/` (`accuracy_summary_v2.json`, `accuracy_summary.json`, and `full_10_test_accuracy_report.json`). Direct inspection of the generating scripts explains every discrepancy:

| Metric | Report A (`accuracy_summary_v2.json`) | Report B (`accuracy_summary.json`) | Root-Cause Differences (Verified in Code) |
|---|---|---|---|
| **Generating Script** | `legacy/scripts/03_train_and_predict_ml_methane.py` | `legacy/scripts/05_essential_ml_accuracy_future.py` | Two separate pipelines whose baseline emission totals disagreed by **+56%** (`1.99 Mt` vs `3.10 Mt` CH₄ across `2019–2026`). |
| **Input Dataset** | `cg_master_dual_season_biogeochemical_emissions.csv` (`2,336` rows; `145` block names) | `cg_essential_panel_2019_2026.csv` (`2,336` rows; `146` LGD codes) | Different `np.random` predictor formulas and different rice areas (`16.0 M` vs `21.0 M` ha-seasons). |
| **Feature Set & Target** | `13` features **including `Active_Rice_Area_ha`** predicting `Seasonal_CH4_Tonnes` | `12` features **excluding `Active_Rice_Area_ha`** predicting `Seasonal_CH4_Tonnes` | Report B dropped area from `X` while still predicting extensive block tonnes (`y_ch4`), forcing trees to infer area from unrelated features. |
| **Spatial CV $R^2$** | `0.9475` | `0.9407` | Different datasets, feature sets (`13` vs `12`), hyperparameters (`150` trees `lr=0.05` vs `160` trees `lr=0.06`), and fold-mean vs pooled OOF aggregation. |
| **MAPE** | `1,987.15%` | `48.62%` | Near-zero Rabi upland `Seasonal_CH4_Tonnes` denominators in `cg_master` blew up `abs(y_true - y_pred) / max(abs(y_true), 1e-5)`. |
| **2023 Drought $R^2$** | `0.9798` | `-0.1257` | **Data leakage in Report A:** `train_oot = df[~df["Year"].isin([2023, 2024])]` trained on **future years (`2025–2026`)** and included `Active_Rice_Area_ha` in `X`. Report B trained strictly on `Year <= 2022` without `Active_Rice_Area_ha`, so it could not predict the synthetic 2023 drought drop (`R² = -0.1257`). |
| **TROPOMI Correlation** | `r = 0.9992` | `r = 0.7577` | Both synthetic proxies: Report A constructed `s5p_proxy = y * (1 + 0.12 * N(0, 0.1))` (~1.2% noise on target); Report B constructed `tropomi_sim = SOC*3.2 + Flood*28 + y/800 + N(0, 3)`. |
| **RF Monotonicity Violation** | Not evaluated for RF (`0.00%` XGB only) | `57.79%` RF (`0.00%` XGB) | Report B perturbed `Flood_Frequency + 0.15` on an unconstrained 30-tree RF trained without `Active_Rice_Area_ha`; `05_train_ml_...` perturbed `active_rice_area_ha * 1.10`. |
| **Full-Panel $R^2$ `0.9986`** | `0.9986` (`RMSE = 40.33 t`) | Not reported | In-sample training score (`xgb_model.predict(X)` vs training target `y_tonnes` at `03_train_and_predict_ml_methane.py` L165, L371) on a closed-form formula. |

**Conclusion:** None of the above metrics represent real-world accuracy. All have been withdrawn from headline claims.

---

## 2. Phase 7 — Investigation of Legacy Chamber Validation & Model Bias

The third legacy report (`full_10_test_accuracy_report.json`, produced by `05_train_ml_10_accuracy_tests_and_future_simulator.py`) reported the following comparison against `india_closed_chamber_ground_truth.csv` (`kg CH4 ha^-1 season^-1`):

| Treatment | Observed | Modelled | Error (`Mod - Obs`) | Abs Error | Relative Error |
|---|---:|---:|---:|---:|---:|
| Continuous flooded alluvial | 128.40 | 17.34 | -111.06 | 111.06 | -86.50% |
| Continuous flooded Kanhar | 156.50 | 69.75 | -86.75 | 86.75 | -55.43% |
| AWD Pani-Pipe | 58.20 | 20.04 | -38.16 | 38.16 | -65.57% |
| Dry-seeded rice | 3.85 | 17.34 | +13.49 | 13.49 | +350.39% |

**Summary Error Metrics Across These 4 Treatments:**
- **Mean Bias (`Modelled - Observed`):** `-55.62 kg CH4 ha^-1 season^-1`
- **Mean Absolute Error (MAE):** `62.37 kg CH4 ha^-1 season^-1`
- **Root Mean Squared Error (RMSE):** `73.31 kg CH4 ha^-1 season^-1`

### Root Causes Found in Code
1. **The model was never run on the chamber inputs (`05_train_ml_10_accuracy_tests_and_future_simulator.py` L347–363):** Instead of evaluating the biogeochemical or ML model at each experiment's soil, water regime, and amendment values, Test 3 looked up the **statewide Kharif average** (`df[df["season"] == "Kharif"]["tier2_ch4_flux_kg_ha"].mean() ≈ 38.53 kg/ha`) and multiplied by `0.52` for any treatment containing `"AWD"` (`20.04`) or `0.45` for all other treatments (`17.34`). That is why both *Continuous flooded alluvial* (`128.40`) and *Dry-seeded rice* (`3.85`) received the identical `17.34 kg/ha` prediction.
2. **Statewide Kharif mean conflated water regimes:** The Kanhar Kharif statewide mean (`69.75 kg/ha`) blended non-continuously flooded regimes and lower scaling factors (`SF_w < 1.0`), systematically underpredicting continuously flooded Kanhar (`156.50 kg/ha`).
3. **Chamber data ignored in calibration (`02_biogeochemical_methane_engine.py` L65):** `load_chamber_ground_truth()` printed summary lines and discarded its return value; `ef_kharif_dist` remained hard-coded (`lognormal(log(1.32), 0.20)`).

### Evidence-Level Suitability Assessment

| Use Case | Current Suitability | Rationale |
|---|---|---|
| **Carbon-credit quantification / issuance** | **Not suitable** | No verified field observations, no water-control/additionality/leakage monitoring, and uncalibrated predictors. |
| **Absolute emission estimation (t CH₄/yr)** | **Not suitable** | Missing live GEE predictors, rice-area ground validation, and independent flux calibration (`n = 0` verified obs). |
| **Exploratory hotspot screening / relative ranking** | **Conditionally suitable once GEE & rice mask run** | Physical monotonicity and IPCC 2019 Refinement relative scaling (`SF_w`, `SF_s`, `Q10`) preserve relative ordering across regimes, provided real inputs are supplied. |

---

## 3. Canonical Validation Pipeline Status (`src/mrv/validation.py`)

Pre-registered evaluation in [`docs/VALIDATION_PLAN.md`](docs/VALIDATION_PLAN.md) computes LOSO/LODO CV metrics in intensive units (`kg CH4 ha^-1 day^-1`) with 1,000-resample bootstrap 95% CIs and `libpysal`/`esda` Moran's I. Because [`data/validation/flux_observations.csv`](data/validation/flux_observations.csv) currently holds `0` verified observations, [`outputs/reports/validation_summary.json`](outputs/reports/validation_summary.json) reports:

- `status`: `"BLOCKED_NO_INDEPENDENT_OBSERVATIONS"`
- `ml_residual_enabled`: `false` (requires `n >= 30` across `>= 3` sites)
- `verdict`: `"BLOCKED"`
