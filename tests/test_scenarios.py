"""Tests for mitigation scenarios, N2O trade-offs, safeguards, and deductions."""

import pytest

from mrv.config import load_config
from mrv.scenarios import ScenarioSpec, evaluate_all_tiers, evaluate_mitigation_scenario


def test_scenarios_low_central_high_tiers() -> None:
    cfg = load_config()
    df = evaluate_all_tiers(
        baseline_ch4_tonnes=1000.0,
        irrigated_area_ha=5000.0,
        is_irrigated_water_controlled=True,
        cfg=cfg,
    )
    assert len(df) == 6
    assert (df["claim_status"] == "MODELLED_MITIGATION_POTENTIAL_NOT_CERTIFIED_CREDITS").all()
    assert (df["n2o_tradeoff_tco2e"] > 0).all()
    assert (df["net_mitigation_potential_tco2e"] < df["gross_reduction_tco2e"]).all()
    awd = df[df["practice"] == "awd"].set_index("tier")["net_mitigation_potential_tco2e"]
    assert awd["low"] < awd["central"] < awd["high"]


def test_scenarios_rainfed_excluded() -> None:
    cfg = load_config()
    df = evaluate_all_tiers(
        baseline_ch4_tonnes=1000.0,
        irrigated_area_ha=5000.0,
        is_irrigated_water_controlled=False,
        cfg=cfg,
    )
    assert (df["net_mitigation_potential_tco2e"] == 0.0).all()
    assert not df["eligible"].any()


def test_scenario_safeguards_raise_on_violation() -> None:
    bad_yield = ScenarioSpec(
        practice="dsr",
        tier="low",
        adoption_fraction=0.2,
        ch4_reduction_fraction=0.5,
        n2o_penalty_fraction_of_ch4_saved=0.1,
        water_savings_pct=20.0,
        yield_change_pct=-8.0,
        cost_usd_per_ha=50.0,
    )
    with pytest.raises(ValueError, match="Yield safeguard violated"):
        evaluate_mitigation_scenario(100.0, 100.0, True, bad_yield)

    bad_water = ScenarioSpec(
        practice="awd",
        tier="low",
        adoption_fraction=0.2,
        ch4_reduction_fraction=0.5,
        n2o_penalty_fraction_of_ch4_saved=0.1,
        water_savings_pct=-2.0,
        yield_change_pct=0.0,
        cost_usd_per_ha=50.0,
    )
    with pytest.raises(ValueError, match="Water safeguard violated"):
        evaluate_mitigation_scenario(100.0, 100.0, True, bad_water)
