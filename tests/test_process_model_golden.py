"""Golden-value tests hand-checked against the IPCC 2019 Refinement equation."""

import pytest

from mrv.process_model import ProcessParameters, daily_flux_kg_ha_day


def test_process_model_golden_reference_dorsa() -> None:
    """At reference Dorsa soil (pH=7.0, clay=32%, SOC=9.5 g/kg), T=28 C, CF, no amendment:

    ph_term = exp(0) = 1.0
    clay_term = 0.85 + 0.15 * 1.0 = 1.0
    soc_term = 0.85 + 0.15 * 1.0 = 1.0
    sf_s = 1.0, sf_w = 1.0, sf_o = 1.0, f_T = 2.2^0 = 1.0
    => daily flux == EF_c == 0.85 kg CH4 ha^-1 day^-1
    """
    params = ProcessParameters(ef_c_kg_ha_day=0.85, q10=2.2, t_ref_c=28.0, gwp100_ch4=27.0)
    flux = daily_flux_kg_ha_day(
        water_regime="continuously_flooded",
        soil_ph=7.0,
        clay_pct=32.0,
        soc_g_kg=9.5,
        lst_c=28.0,
        amendment_type="none",
        amendment_rate_t_ha=0.0,
        params=params,
    )
    assert flux == pytest.approx(0.85, rel=1e-9)


def test_process_model_golden_single_drainage_warm_straw() -> None:
    """Hand-checked at T=38 C (+10 C -> 2.2x), single_drainage (SF_w=0.71), 1 t/ha straw_lt_30d:

    SF_o = (1 + 1.0 * 1.0)^0.59 = 2^0.59 = 1.505246747...
    daily = 0.85 * 0.71 * 1.505246747 * 1.0 * 2.2
    """
    params = ProcessParameters(ef_c_kg_ha_day=0.85, q10=2.2, t_ref_c=28.0, gwp100_ch4=27.0)
    expected = 0.85 * 0.71 * (2.0**0.59) * 2.2
    flux = daily_flux_kg_ha_day(
        water_regime="single_drainage",
        soil_ph=7.0,
        clay_pct=32.0,
        soc_g_kg=9.5,
        lst_c=38.0,
        amendment_type="straw_lt_30d",
        amendment_rate_t_ha=1.0,
        params=params,
    )
    assert flux == pytest.approx(expected, rel=1e-9)
