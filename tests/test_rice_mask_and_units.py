"""Tests for rice_area <= field_area, unit conversions, GWP constants, and AWD scope."""

import pandas as pd
import pytest

from mrv.config import load_config
from mrv.io import validate_rice_le_field
from mrv.process_model import (
    compute_awd_technical_potential,
    daily_to_seasonal_kg_ha,
    seasonal_kg_ha_to_tonnes,
    tonnes_ch4_to_tco2e,
)
from mrv.rice_mask import apply_rice_mask


def test_rice_area_le_field_area_enforced() -> None:
    bad = pd.DataFrame([{"field_area_ha": 100.0, "rice_area_ha": 105.0}])
    with pytest.raises(ValueError, match="rice_area_ha > field_area_ha"):
        validate_rice_le_field(bad)


def test_apply_rice_mask_bounds() -> None:
    df = pd.DataFrame(
        [
            {"field_area_ha": 200.0, "flood_frequency": 0.9, "lswi_mean": 0.5, "savi_mean": 0.8},
            {"field_area_ha": 150.0, "flood_frequency": 0.0, "lswi_mean": 0.0, "savi_mean": 0.1},
        ]
    )
    out = apply_rice_mask(df)
    assert (out["rice_area_ha"] <= out["field_area_ha"]).all()
    assert (out["rice_area_ha"] >= 0.0).all()


def test_unit_conversions_and_gwp() -> None:
    cfg = load_config()
    gwp = float(cfg.raw["emissions"]["gwp100_ch4"])
    assert gwp == pytest.approx(27.0)

    seasonal = daily_to_seasonal_kg_ha(1.5, 100.0)
    assert seasonal == pytest.approx(150.0)
    tonnes = seasonal_kg_ha_to_tonnes(seasonal, 2000.0)
    assert tonnes == pytest.approx(300.0)
    co2e = tonnes_ch4_to_tco2e(tonnes, gwp100_ch4=gwp)
    assert co2e == pytest.approx(8100.0)


def test_awd_excludes_rainfed_fields() -> None:
    rainfed = compute_awd_technical_potential(
        seasonal_ch4_tonnes=100.0,
        is_irrigated_water_controlled=False,
        adoption_fraction=0.5,
        reduction_fraction=0.4,
    )
    assert rainfed["awd_ch4_saved_tonnes"] == 0.0
    assert rainfed["awd_technical_tco2e"] == 0.0

    irrigated = compute_awd_technical_potential(
        seasonal_ch4_tonnes=100.0,
        is_irrigated_water_controlled=True,
        adoption_fraction=0.5,
        reduction_fraction=0.4,
        gwp100_ch4=27.0,
    )
    assert irrigated["awd_ch4_saved_tonnes"] == pytest.approx(20.0)
    assert irrigated["awd_technical_tco2e"] == pytest.approx(540.0)
