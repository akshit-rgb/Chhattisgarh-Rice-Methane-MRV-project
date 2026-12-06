"""Mitigation scenario accounting with N2O trade-offs, safeguards, and deductions (Phase 8 & 9).

Separates baseline emissions, project emissions (CH4 + N2O trade-off), gross reductions,
leakage, uncertainty deductions, and net modelled mitigation potential.
Never labels modelled mitigation potential as verified or issued carbon credits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from mrv.config import MRVConfig
from mrv.process_model import tonnes_ch4_to_tco2e


@dataclass(frozen=True)
class ScenarioSpec:
    """Parameters for a single mitigation scenario tier (low/central/high)."""

    practice: str  # "awd" or "dsr"
    tier: str  # "low", "central", or "high"
    adoption_fraction: float
    ch4_reduction_fraction: float
    n2o_penalty_fraction_of_ch4_saved: float
    water_savings_pct: float
    yield_change_pct: float
    cost_usd_per_ha: float
    leakage_fraction: float = 0.05
    uncertainty_deduction_fraction: float = 0.15


def evaluate_mitigation_scenario(
    baseline_ch4_tonnes: float,
    irrigated_area_ha: float,
    is_irrigated_water_controlled: bool,
    spec: ScenarioSpec,
    gwp100_ch4: float = 27.0,
) -> dict[str, Any]:
    """Evaluate baseline vs project emissions and net modelled mitigation potential.

    Enforces yield safeguard (yield_change_pct >= -5.0%) and water-use safeguard
    (water_savings_pct >= 0.0%). Rainfed rice without water control receives zero
    eligible mitigation.
    """
    if baseline_ch4_tonnes < 0 or irrigated_area_ha < 0:
        raise ValueError("baseline_ch4_tonnes and irrigated_area_ha must be non-negative")
    if not (0.0 <= spec.adoption_fraction <= 1.0):
        raise ValueError("adoption_fraction must be in [0, 1]")
    if not (0.0 <= spec.ch4_reduction_fraction <= 1.0):
        raise ValueError("ch4_reduction_fraction must be in [0, 1]")
    if spec.yield_change_pct < -5.0:
        raise ValueError(
            f"Yield safeguard violated ({spec.yield_change_pct:.2f}% < -5.0% threshold)"
        )
    if spec.water_savings_pct < 0.0:
        raise ValueError(
            f"Water safeguard violated (water_savings_pct={spec.water_savings_pct:.2f}% < 0%)"
        )

    baseline_tco2e = tonnes_ch4_to_tco2e(baseline_ch4_tonnes, gwp100_ch4=gwp100_ch4)
    if not is_irrigated_water_controlled:
        return {
            "practice": spec.practice,
            "tier": spec.tier,
            "claim_status": "MODELLED_MITIGATION_POTENTIAL_NOT_CERTIFIED_CREDITS",
            "eligible": False,
            "baseline_tco2e": round(baseline_tco2e, 3),
            "project_ch4_tco2e": round(baseline_tco2e, 3),
            "n2o_tradeoff_tco2e": 0.0,
            "project_total_tco2e": round(baseline_tco2e, 3),
            "gross_reduction_tco2e": 0.0,
            "leakage_deduction_tco2e": 0.0,
            "uncertainty_deduction_tco2e": 0.0,
            "net_mitigation_potential_tco2e": 0.0,
            "implementation_cost_usd": 0.0,
            "safeguards_passed": True,
        }

    adopted_area_ha = irrigated_area_ha * spec.adoption_fraction
    ch4_saved_tonnes = baseline_ch4_tonnes * spec.adoption_fraction * spec.ch4_reduction_fraction
    ch4_saved_tco2e = tonnes_ch4_to_tco2e(ch4_saved_tonnes, gwp100_ch4=gwp100_ch4)

    project_ch4_tco2e = baseline_tco2e - ch4_saved_tco2e
    # Aerobic/intermittent drainage can increase N2O emissions, offsetting part of CH4 gains
    n2o_tradeoff_tco2e = ch4_saved_tco2e * spec.n2o_penalty_fraction_of_ch4_saved
    project_total_tco2e = project_ch4_tco2e + n2o_tradeoff_tco2e

    gross_reduction = max(0.0, baseline_tco2e - project_total_tco2e)
    leakage_deduction = gross_reduction * spec.leakage_fraction
    after_leakage = max(0.0, gross_reduction - leakage_deduction)
    uncertainty_deduction = after_leakage * spec.uncertainty_deduction_fraction
    net_mitigation = max(0.0, after_leakage - uncertainty_deduction)

    return {
        "practice": spec.practice,
        "tier": spec.tier,
        "claim_status": "MODELLED_MITIGATION_POTENTIAL_NOT_CERTIFIED_CREDITS",
        "eligible": True,
        "baseline_tco2e": round(baseline_tco2e, 3),
        "project_ch4_tco2e": round(project_ch4_tco2e, 3),
        "n2o_tradeoff_tco2e": round(n2o_tradeoff_tco2e, 3),
        "project_total_tco2e": round(project_total_tco2e, 3),
        "gross_reduction_tco2e": round(gross_reduction, 3),
        "leakage_deduction_tco2e": round(leakage_deduction, 3),
        "uncertainty_deduction_tco2e": round(uncertainty_deduction, 3),
        "net_mitigation_potential_tco2e": round(net_mitigation, 3),
        "implementation_cost_usd": round(adopted_area_ha * spec.cost_usd_per_ha, 2),
        "safeguards_passed": True,
    }


def evaluate_all_tiers(
    baseline_ch4_tonnes: float,
    irrigated_area_ha: float,
    is_irrigated_water_controlled: bool,
    cfg: MRVConfig,
) -> pd.DataFrame:
    """Evaluate low, central, and high scenarios for both AWD and DSR."""
    sc_cfg = cfg.raw["scenarios"]
    gwp = float(cfg.raw["emissions"]["gwp100_ch4"])
    leak = float(sc_cfg["leakage_fraction"])
    unc = float(sc_cfg["uncertainty_deduction_fraction"])

    rows = []
    for practice in ("awd", "dsr"):
        for tier in ("low", "central", "high"):
            t_cfg = sc_cfg[practice][tier]
            spec = ScenarioSpec(
                practice=practice,
                tier=tier,
                adoption_fraction=float(t_cfg["adoption_fraction"]),
                ch4_reduction_fraction=float(t_cfg["ch4_reduction_fraction"]),
                n2o_penalty_fraction_of_ch4_saved=float(t_cfg["n2o_penalty_fraction_of_ch4_saved"]),
                water_savings_pct=float(t_cfg["water_savings_pct"]),
                yield_change_pct=float(t_cfg["yield_change_pct"]),
                cost_usd_per_ha=float(t_cfg["cost_usd_per_ha"]),
                leakage_fraction=leak,
                uncertainty_deduction_fraction=unc,
            )
            rows.append(
                evaluate_mitigation_scenario(
                    baseline_ch4_tonnes=baseline_ch4_tonnes,
                    irrigated_area_ha=irrigated_area_ha,
                    is_irrigated_water_controlled=is_irrigated_water_controlled,
                    spec=spec,
                    gwp100_ch4=gwp,
                )
            )
    return pd.DataFrame(rows)


def run_scenarios(cfg: MRVConfig, dry_run: bool = False) -> dict[str, Any]:
    """Run mitigation scenario stage if emissions panel exists."""
    em_csv = cfg.path("processed_dir") / "mrv_emissions_panel.csv"
    if dry_run or not em_csv.exists():
        return {
            "stage": "scenarios",
            "mode": "dry_run" if dry_run else "blocked_missing_inputs",
            "practices": ["awd", "dsr"],
            "tiers": ["low", "central", "high"],
            "missing_inputs": [] if em_csv.exists() else [str(em_csv.relative_to(cfg.root))],
        }

    df_em = pd.read_csv(em_csv)
    irr_mask = df_em["water_regime"].isin(["continuously_flooded", "single_drainage"])
    irr_ch4 = float(df_em.loc[irr_mask, "seasonal_ch4_tonnes"].sum())
    irr_area = float(df_em.loc[irr_mask, "rice_area_ha"].sum())
    df_sc = evaluate_all_tiers(
        baseline_ch4_tonnes=irr_ch4,
        irrigated_area_ha=irr_area,
        is_irrigated_water_controlled=irr_area > 0.0,
        cfg=cfg,
    )
    out_csv = cfg.path("reports_dir") / "mitigation_scenarios.csv"
    df_sc.to_csv(out_csv, index=False)
    return {
        "stage": "scenarios",
        "mode": "executed",
        "output_csv": str(out_csv.relative_to(cfg.root)),
        "scenarios_evaluated": len(df_sc),
    }
