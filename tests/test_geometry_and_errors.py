"""Tests for geometry validity, negative/missing data rejections, and validation gating."""

import geopandas as gpd
import pandas as pd
import pytest

from mrv.config import load_config
from mrv.process_model import (
    ProcessParameters,
    daily_flux_kg_ha_day,
    daily_to_seasonal_kg_ha,
    seasonal_kg_ha_to_tonnes,
)
from mrv.rice_mask import classify_rice_fraction
from mrv.validation import evaluate_observations_df


def test_boundaries_geometry_valid() -> None:
    cfg = load_config()
    for key in ("boundaries_raw", "districts_raw"):
        gdf = gpd.read_file(cfg.path(key))
        assert gdf.is_valid.all(), f"Invalid geometry found in {key}"
        assert not gdf.is_empty.any(), f"Empty geometry found in {key}"


def test_negative_and_missing_inputs_rejected() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        daily_to_seasonal_kg_ha(-0.5, 90.0)
    with pytest.raises(ValueError, match="non-negative"):
        seasonal_kg_ha_to_tonnes(50.0, -10.0)
    with pytest.raises(ValueError, match="Unknown water_regime"):
        daily_flux_kg_ha_day("invalid_regime", 7.0, 32.0, 9.5, 28.0)
    with pytest.raises(ValueError, match="missing columns"):
        classify_rice_fraction(pd.DataFrame([{"flood_frequency": 0.5}]))


def test_ml_residual_disabled_when_observations_insufficient() -> None:
    df_small = pd.DataFrame(
        [
            {
                "site": "S1",
                "water_regime": "continuously_flooded",
                "soil_ph": 7.0,
                "soil_clay_pct": 32.0,
                "soil_soc_g_kg": 9.5,
                "flux_kg_ha_day": 0.9,
            }
        ]
    )
    res = evaluate_observations_df(
        df_obs=df_small,
        params=ProcessParameters(),
        rmse_threshold=0.5,
        ccc_threshold=0.6,
        min_ml_obs=30,
        n_bootstrap=50,
    )
    assert res["ml_residual_enabled"] is False
    assert res["n_observations"] == 1
