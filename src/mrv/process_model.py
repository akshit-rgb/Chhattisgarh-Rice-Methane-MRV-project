"""IPCC 2019 Refinement-style process model for paddy rice CH4 emissions (F-02 / F-10 / F-23).

Labelled explicitly as an IPCC 2019 Refinement-style process calculation using
South Asia regional default EF_c = 0.85 kg CH4 ha^-1 day^-1 (Vol. 4, Ch. 5, Table 5.11),
NOT Tier 2 (which requires country-specific empirical emission factors).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mrv.config import MRVConfig
from mrv.io import validate_rice_le_field

# IPCC 2019 Refinement Vol. 4 Ch. 5 Table 5.12 water regime scaling factors (SF_w)
IPCC_2019_SF_W: dict[str, float] = {
    "continuously_flooded": 1.00,
    "single_drainage": 0.71,
    "multiple_drainage": 0.55,
    "rainfed_regular": 0.54,
    "rainfed_drought_prone": 0.16,
    "upland": 0.00,
}

# Organic amendment conversion factors (CFOA) from IPCC 2019 Refinement Table 5.14
IPCC_2019_CFOA: dict[str, float] = {
    "none": 0.00,
    "straw_lt_30d": 1.00,
    "straw_gt_30d": 0.19,
    "compost": 0.17,
    "farmyard_manure": 0.21,
    "green_manure": 0.45,
}


@dataclass(frozen=True)
class ProcessParameters:
    """Documented parameters for IPCC 2019 Refinement-style daily flux."""

    ef_c_kg_ha_day: float = 0.85  # IPCC 2019 Refinement Table 5.11 South Asia default
    q10: float = 2.2
    t_ref_c: float = 28.0
    gwp100_ch4: float = 27.0  # IPCC AR6 Table 7.15 non-fossil CH4


def compute_sf_o(amendment_type: str = "none", rate_t_ha: float = 0.0) -> float:
    """Compute organic amendment scaling factor SF_o = (1 + ROA * CFOA)^0.59."""
    if rate_t_ha < 0:
        raise ValueError(f"Organic amendment rate cannot be negative: {rate_t_ha}")
    cfoa = IPCC_2019_CFOA.get(amendment_type)
    if cfoa is None:
        raise ValueError(f"Unknown organic amendment type '{amendment_type}'")
    return float((1.0 + rate_t_ha * cfoa) ** 0.59)


def compute_sf_s(soil_ph: float, clay_pct: float, soc_g_kg: float) -> float:
    """Smooth edaphic modifier normalized near 1.0 for Dorsa reference soil."""
    ph_term = float(np.exp(-0.5 * ((soil_ph - 7.0) / 1.5) ** 2))
    clay_term = 0.85 + 0.15 * float(np.clip(clay_pct / 32.0, 0.3, 1.6))
    soc_term = 0.85 + 0.15 * float(np.clip(soc_g_kg / 9.5, 0.3, 1.6))
    return float(ph_term * clay_term * soc_term)


def compute_temp_factor(lst_c: float, q10: float = 2.2, t_ref_c: float = 28.0) -> float:
    """Arrhenius Q10 temperature multiplier bounded to physical rice-growing range."""
    clamped_lst = float(np.clip(lst_c, 15.0, 45.0))
    return float(q10 ** ((clamped_lst - t_ref_c) / 10.0))


def daily_flux_kg_ha_day(
    water_regime: str,
    soil_ph: float,
    clay_pct: float,
    soc_g_kg: float,
    lst_c: float,
    amendment_type: str = "none",
    amendment_rate_t_ha: float = 0.0,
    sf_p: float = 1.0,
    params: ProcessParameters | None = None,
) -> float:
    """Compute daily CH4 emission rate in kg CH4 ha^-1 day^-1."""
    p = params or ProcessParameters()
    if water_regime not in IPCC_2019_SF_W:
        raise ValueError(f"Unknown water_regime '{water_regime}'")
    sf_w = IPCC_2019_SF_W[water_regime]
    sf_o = compute_sf_o(amendment_type, amendment_rate_t_ha)
    sf_s = compute_sf_s(soil_ph, clay_pct, soc_g_kg)
    f_t = compute_temp_factor(lst_c, q10=p.q10, t_ref_c=p.t_ref_c)
    return float(p.ef_c_kg_ha_day * sf_w * sf_p * sf_o * sf_s * f_t)


def daily_to_seasonal_kg_ha(ef_daily_kg_ha_day: float, inundation_days: float) -> float:
    """Convert daily CH4 flux (kg/ha/day) to seasonal flux (kg/ha)."""
    if ef_daily_kg_ha_day < 0 or inundation_days < 0:
        raise ValueError("Daily flux and inundation days must be non-negative")
    return float(ef_daily_kg_ha_day * inundation_days)


def seasonal_kg_ha_to_tonnes(seasonal_kg_ha: float, rice_area_ha: float) -> float:
    """Convert seasonal CH4 intensity (kg/ha) * area (ha) to metric tonnes CH4."""
    if seasonal_kg_ha < 0 or rice_area_ha < 0:
        raise ValueError("Seasonal flux and rice area must be non-negative")
    return float((seasonal_kg_ha * rice_area_ha) / 1000.0)


def tonnes_ch4_to_tco2e(tonnes_ch4: float, gwp100_ch4: float = 27.0) -> float:
    """Convert metric tonnes CH4 to tCO2e using declared GWP100."""
    if tonnes_ch4 < 0 or gwp100_ch4 <= 0:
        raise ValueError("tonnes_ch4 must be >= 0 and gwp100_ch4 > 0")
    return float(tonnes_ch4 * gwp100_ch4)


def compute_awd_technical_potential(
    seasonal_ch4_tonnes: float,
    is_irrigated_water_controlled: bool,
    adoption_fraction: float,
    reduction_fraction: float,
    gwp100_ch4: float = 27.0,
) -> dict[str, float]:
    """Compute technical AWD abatement potential strictly for irrigated water-controlled rice.

    Rainfed fields without canal/tubewell water control receive 0.0 eligible abatement.
    Does not claim carbon credits or USD/INR revenue without registry methodology deductions.
    """
    if not (0.0 <= adoption_fraction <= 1.0):
        raise ValueError("adoption_fraction must be in [0, 1]")
    if not (0.0 <= reduction_fraction <= 1.0):
        raise ValueError("reduction_fraction must be in [0, 1]")
    if not is_irrigated_water_controlled:
        return {"awd_ch4_saved_tonnes": 0.0, "awd_technical_tco2e": 0.0}
    saved_t = seasonal_ch4_tonnes * adoption_fraction * reduction_fraction
    return {
        "awd_ch4_saved_tonnes": float(saved_t),
        "awd_technical_tco2e": tonnes_ch4_to_tco2e(saved_t, gwp100_ch4),
    }


def apply_process_model(df: pd.DataFrame, params: ProcessParameters) -> pd.DataFrame:
    """Apply process model row-wise to a verified rice-masked panel DataFrame."""
    validate_rice_le_field(df)
    out = df.copy()
    daily = [
        daily_flux_kg_ha_day(
            water_regime=str(r["water_regime"]),
            soil_ph=float(r["soil_ph"]),
            clay_pct=float(r["clay_pct"]),
            soc_g_kg=float(r["soc_g_kg"]),
            lst_c=float(r["lst_celsius"]),
            params=params,
        )
        for _, r in out.iterrows()
    ]
    out["ef_daily_kg_ha_day"] = daily
    out["seasonal_ch4_kg_ha"] = [
        daily_to_seasonal_kg_ha(d, float(r["inundation_days"]))
        for d, (_, r) in zip(daily, out.iterrows(), strict=True)
    ]
    out["seasonal_ch4_tonnes"] = [
        seasonal_kg_ha_to_tonnes(s, float(r["rice_area_ha"]))
        for s, (_, r) in zip(out["seasonal_ch4_kg_ha"], out.iterrows(), strict=True)
    ]
    out["seasonal_co2e_tonnes"] = [
        tonnes_ch4_to_tco2e(t, params.gwp100_ch4) for t in out["seasonal_ch4_tonnes"]
    ]
    return out


def run_emissions(cfg: MRVConfig, dry_run: bool = False) -> dict:
    """Execute emissions process model if rice-masked panel exists."""
    masked_csv = cfg.path("interim_dir") / "rice_masked_panel.csv"
    params = ProcessParameters(
        ef_c_kg_ha_day=float(cfg.raw["emissions"]["ipcc_2019_efc_south_asia"]),
        q10=float(cfg.raw["emissions"]["q10_temperature"]),
        t_ref_c=float(cfg.raw["emissions"]["t_ref_celsius"]),
        gwp100_ch4=float(cfg.raw["emissions"]["gwp100_ch4"]),
    )
    if dry_run or not masked_csv.exists():
        return {
            "stage": "emissions",
            "mode": "dry_run" if dry_run else "blocked_missing_inputs",
            "method": "IPCC 2019 Refinement-style (South Asia EF_c=0.85 kg/ha/day)",
            "gwp100_ch4": params.gwp100_ch4,
            "missing_inputs": []
            if masked_csv.exists()
            else [str(masked_csv.relative_to(cfg.root))],
        }
    df_in = pd.read_csv(masked_csv)
    df_out = apply_process_model(df_in, params)
    out_csv = cfg.path("processed_dir") / "mrv_emissions_panel.csv"
    df_out.to_csv(out_csv, index=False)
    return {
        "stage": "emissions",
        "mode": "executed",
        "rows": len(df_out),
        "output_csv": str(out_csv.relative_to(cfg.root)),
    }
