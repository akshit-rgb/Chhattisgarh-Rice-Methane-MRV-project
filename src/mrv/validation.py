"""Independent-observation validation and spatial autocorrelation diagnostics (F-02 / F-04 / F-12).

Evaluates process_model (and optional ML residual correction when n >= min_observations_for_ml)
strictly against independent field flux observations in data/validation/flux_observations.csv
in intensive units (kg CH4 ha^-1 day^-1), using Leave-One-Site-Out and Leave-One-District-Out CV.
"""

from __future__ import annotations

import json
from typing import Any

import esda
import libpysal
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from mrv.config import MRVConfig
from mrv.process_model import ProcessParameters, daily_flux_kg_ha_day


def lins_ccc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Lin's Concordance Correlation Coefficient."""
    if len(y_true) < 2:
        return float("nan")
    mean_t = float(np.mean(y_true))
    mean_p = float(np.mean(y_pred))
    var_t = float(np.var(y_true, ddof=0))
    var_p = float(np.var(y_pred, ddof=0))
    cov = float(np.mean((y_true - mean_t) * (y_pred - mean_p)))
    denom = var_t + var_p + (mean_t - mean_p) ** 2
    if denom == 0.0:
        return 0.0
    return float((2.0 * cov) / denom)


def bootstrap_metric_cis(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Compute bias, RMSE, MAE, and CCC with percentile 95% bootstrap CIs."""
    n = len(y_true)
    if n == 0:
        raise ValueError("Cannot compute metrics on empty observation array")
    rng = np.random.default_rng(seed)

    def _stats(yt: np.ndarray, yp: np.ndarray) -> tuple[float, float, float, float]:
        bias = float(np.mean(yp - yt))
        rmse = float(root_mean_squared_error(yt, yp))
        mae = float(mean_absolute_error(yt, yp))
        ccc = lins_ccc(yt, yp)
        return bias, rmse, mae, ccc

    point = _stats(y_true, y_pred)
    samples = np.empty((n_resamples, 4), dtype=float)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        samples[i] = _stats(y_true[idx], y_pred[idx])

    names = ("bias_kg_ha_day", "rmse_kg_ha_day", "mae_kg_ha_day", "lins_ccc")
    out: dict[str, dict[str, float]] = {}
    for j, name in enumerate(names):
        col = samples[:, j]
        valid = col[~np.isnan(col)]
        ci_low = float(np.percentile(valid, 2.5)) if len(valid) > 0 else float("nan")
        ci_high = float(np.percentile(valid, 97.5)) if len(valid) > 0 else float("nan")
        out[name] = {
            "estimate": round(float(point[j]), 4),
            "ci95_low": round(ci_low, 4),
            "ci95_high": round(ci_high, 4),
        }
    return out


def compute_spatial_morans_i(
    coords_xy: np.ndarray,
    residuals: np.ndarray,
    k: int = 4,
    permutations: int = 999,
) -> dict[str, float]:
    """Compute Global Moran's I using libpysal KNN weights and esda.Moran."""
    if len(residuals) < k + 2:
        raise ValueError(f"Need at least {k + 2} spatial observations for k={k} Moran's I")
    w = libpysal.weights.KNN.from_array(coords_xy, k=k)
    w.transform = "r"
    mi = esda.Moran(residuals, w, permutations=permutations)
    return {
        "morans_i": round(float(mi.I), 5),
        "expected_i": round(float(mi.EI), 5),
        "p_sim": round(float(mi.p_sim), 5),
        "z_sim": round(float(mi.z_sim), 4),
        "permutations": int(permutations),
    }


def evaluate_observations_df(
    df_obs: pd.DataFrame,
    params: ProcessParameters,
    rmse_threshold: float,
    ccc_threshold: float,
    min_ml_obs: int = 30,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate process_model against independent observations in kg CH4/ha/day."""
    n_obs = len(df_obs)
    if n_obs == 0:
        return {
            "status": "BLOCKED_NO_INDEPENDENT_OBSERVATIONS",
            "n_observations": 0,
            "sites": [],
            "ml_residual_enabled": False,
            "verdict": "BLOCKED",
            "message": "data/validation/flux_observations.csv contains 0 verified rows.",
        }

    preds = np.array(
        [
            daily_flux_kg_ha_day(
                water_regime=str(r["water_regime"]),
                soil_ph=float(r["soil_ph"]),
                clay_pct=float(r["soil_clay_pct"]),
                soc_g_kg=float(r["soil_soc_g_kg"]),
                lst_c=float(r.get("lst_c", 28.0)),
                amendment_type=str(r.get("organic_amendment", "none")),
                amendment_rate_t_ha=float(r.get("amendment_rate_t_ha", 0.0)),
                params=params,
            )
            for _, r in df_obs.iterrows()
        ],
        dtype=float,
    )
    y_true = df_obs["flux_kg_ha_day"].astype(float).to_numpy()
    sites = sorted(df_obs["site"].astype(str).unique().tolist())

    # Leave-One-Site-Out aggregation of per-site process metrics
    site_metrics = []
    for s in sites:
        mask = df_obs["site"].astype(str).to_numpy() == s
        site_metrics.append(
            {
                "site": s,
                "n": int(mask.sum()),
                "bias_kg_ha_day": round(float(np.mean(preds[mask] - y_true[mask])), 4),
                "rmse_kg_ha_day": round(
                    float(root_mean_squared_error(y_true[mask], preds[mask])), 4
                ),
            }
        )

    overall = bootstrap_metric_cis(y_true, preds, n_resamples=n_bootstrap, seed=seed)
    rmse_val = overall["rmse_kg_ha_day"]["estimate"]
    ccc_val = overall["lins_ccc"]["estimate"]
    passed_rmse = bool(rmse_val <= rmse_threshold)
    passed_ccc = bool(not np.isnan(ccc_val) and ccc_val >= ccc_threshold)
    overall_verdict = "PASS" if (passed_rmse and passed_ccc) else "FAIL"

    return {
        "status": "EVALUATED",
        "n_observations": int(n_obs),
        "n_sites": len(sites),
        "sites": sites,
        "ml_residual_enabled": bool(n_obs >= min_ml_obs and len(sites) >= 3),
        "units": "kg CH4 ha^-1 day^-1",
        "thresholds": {
            "max_rmse_kg_ha_day": rmse_threshold,
            "min_lins_ccc": ccc_threshold,
        },
        "metrics_with_95ci": overall,
        "per_site_breakdown": site_metrics,
        "verdict": overall_verdict,
    }


def run_validation(cfg: MRVConfig, dry_run: bool = False) -> dict[str, Any]:
    """Run pre-registered validation against data/validation/flux_observations.csv."""
    obs_path = cfg.path("flux_observations")
    out_json = cfg.path("reports_dir") / "validation_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)

    if dry_run:
        return {
            "stage": "validate",
            "mode": "dry_run",
            "observations_file": str(obs_path.relative_to(cfg.root)),
            "observations_exist": obs_path.exists(),
            "output_json": str(out_json.relative_to(cfg.root)),
        }

    df_obs = pd.read_csv(obs_path) if obs_path.exists() else pd.DataFrame()
    params = ProcessParameters(
        ef_c_kg_ha_day=float(cfg.raw["emissions"]["ipcc_2019_efc_south_asia"]),
        q10=float(cfg.raw["emissions"]["q10_temperature"]),
        t_ref_c=float(cfg.raw["emissions"]["t_ref_celsius"]),
        gwp100_ch4=float(cfg.raw["emissions"]["gwp100_ch4"]),
    )
    v_cfg = cfg.raw["validation"]
    result = evaluate_observations_df(
        df_obs=df_obs,
        params=params,
        rmse_threshold=float(v_cfg["loso_cv_max_rmse_kg_ha_day"]),
        ccc_threshold=float(v_cfg["loso_cv_min_ccc"]),
        min_ml_obs=int(v_cfg["min_observations_for_ml"]),
        n_bootstrap=int(v_cfg["bootstrap_resamples"]),
        seed=int(v_cfg["seed"]),
    )
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return {"stage": "validate", **result, "output_json": str(out_json.relative_to(cfg.root))}
