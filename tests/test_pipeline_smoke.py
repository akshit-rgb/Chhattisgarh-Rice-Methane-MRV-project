"""End-to-end smoke test on committed demo fixtures under tests/fixtures/."""

from pathlib import Path

import pandas as pd

from mrv.config import load_config
from mrv.io import validate_block_frame, validate_rice_le_field
from mrv.process_model import ProcessParameters, apply_process_model
from mrv.rice_mask import apply_rice_mask
from mrv.uncertainty import propagate_seasonal_uncertainty
from mrv.validation import evaluate_observations_df


def test_end_to_end_demo_fixture_smoke() -> None:
    cfg = load_config()
    fix_dir = Path(__file__).resolve().parent / "fixtures"
    df_panel = pd.read_csv(fix_dir / "demo_block_panel.csv")
    df_obs = pd.read_csv(fix_dir / "demo_flux_observations.csv")

    validate_block_frame(df_panel, require_full_coverage=False)
    df_masked = apply_rice_mask(df_panel)
    validate_rice_le_field(df_masked)

    params = ProcessParameters(
        ef_c_kg_ha_day=float(cfg.raw["emissions"]["ipcc_2019_efc_south_asia"]),
        q10=float(cfg.raw["emissions"]["q10_temperature"]),
        t_ref_c=float(cfg.raw["emissions"]["t_ref_celsius"]),
        gwp100_ch4=float(cfg.raw["emissions"]["gwp100_ch4"]),
    )
    df_em = apply_process_model(df_masked, params)
    assert (df_em["seasonal_co2e_tonnes"] > 0).all()

    first = df_em.iloc[0]
    unc = propagate_seasonal_uncertainty(
        ef_daily_mean=float(first["ef_daily_kg_ha_day"]),
        inundation_days=float(first["inundation_days"]),
        rice_area_ha=float(first["rice_area_ha"]),
        n_draws=500,
        seed=42,
    )
    assert unc["ci95_low_tonnes"] < unc["mean_tonnes"] < unc["ci95_high_tonnes"]

    val = evaluate_observations_df(
        df_obs=df_obs,
        params=params,
        rmse_threshold=float(cfg.raw["validation"]["loso_cv_max_rmse_kg_ha_day"]),
        ccc_threshold=float(cfg.raw["validation"]["loso_cv_min_ccc"]),
        n_bootstrap=100,
        seed=42,
    )
    assert val["status"] == "EVALUATED"
    assert val["n_observations"] == 3
    assert val["verdict"] in {"PASS", "FAIL"}
