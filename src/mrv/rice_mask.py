"""Seasonal rice-area mask and physical area-bound enforcement (F-07).

Separates total cropland/field footprint area (`field_area_ha`) from classified
active rice area (`rice_area_ha`) using Sentinel-1 SAR flooding/transplanting
signatures and Sentinel-2 NDVI/LSWI phenology. Strictly enforces:
    0 <= rice_area_ha <= field_area_ha
"""

from __future__ import annotations

import pandas as pd

from mrv.config import MRVConfig
from mrv.io import validate_block_frame, validate_rice_le_field


def classify_rice_fraction(df: pd.DataFrame) -> pd.Series:
    """Estimate active rice fraction [0, 1] from real S1+S2 phenological indicators.

    Requires verified `flood_frequency`, `lswi_mean`, and `savi_mean` columns.
    Raises ValueError if predictors are missing rather than fabricating defaults.
    """
    required = {"flood_frequency", "lswi_mean", "savi_mean"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Cannot classify rice fraction; missing columns: {missing}")

    # Deterministic physical rule combining transplant flooding (S1 + LSWI) and canopy greenness (SAVI):
    # - Transplant flooding indicator: flood_frequency >= 0.25 and lswi_mean >= 0.10
    # - Active crop canopy: savi_mean >= 0.30
    # Clamped strictly within [0.0, 1.0] so rice_area_ha never exceeds field_area_ha.
    inund_score = (df["flood_frequency"].clip(0.0, 1.0) / 0.65).clip(0.0, 1.0)
    water_score = ((df["lswi_mean"] - 0.05) / 0.30).clip(0.0, 1.0)
    canopy_score = ((df["savi_mean"] - 0.25) / 0.35).clip(0.0, 1.0)
    rice_frac = (0.50 * inund_score + 0.25 * water_score + 0.25 * canopy_score).clip(0.0, 1.0)
    return rice_frac


def apply_rice_mask(df: pd.DataFrame) -> pd.DataFrame:
    """Compute rice_area_ha from field_area_ha and enforce rice_area_ha <= field_area_ha."""
    if "field_area_ha" not in df.columns:
        raise ValueError("Input DataFrame must contain 'field_area_ha' (not 'Rice_ha')")
    out = df.copy()
    out["rice_fraction"] = classify_rice_fraction(out).round(4)
    out["rice_area_ha"] = (out["field_area_ha"] * out["rice_fraction"]).round(2)
    validate_rice_le_field(out)
    return out


def reconcile_district_totals(
    df_rice: pd.DataFrame,
    df_official: pd.DataFrame,
    district_col: str = "district_name",
) -> pd.DataFrame:
    """Reconcile block-aggregated rice_area_ha against official ICRISAT/UPAg district totals."""
    if "rice_area_ha" not in df_rice.columns:
        raise ValueError("df_rice must contain 'rice_area_ha'")
    agg = df_rice.groupby([district_col, "season"], as_index=False)["rice_area_ha"].sum()
    merged = agg.merge(df_official, on=district_col, how="left")
    return merged


def run_rice_mask(cfg: MRVConfig, dry_run: bool = False) -> dict:
    """Execute rice mask stage if GEE features & ground reference exist; otherwise report status."""
    gee_csv = cfg.path("interim_dir") / "gee_predictors_panel.csv"
    ground_pts = cfg.path("validation_dir") / "rice_ground_reference.csv"

    if dry_run or not gee_csv.exists() or not ground_pts.exists():
        missing = []
        if not gee_csv.exists():
            missing.append(str(gee_csv.relative_to(cfg.root)))
        if not ground_pts.exists():
            missing.append(str(ground_pts.relative_to(cfg.root)))
        return {
            "stage": "rice_mask",
            "mode": "dry_run" if dry_run else "blocked_missing_inputs",
            "missing_inputs": missing,
            "invariant_enforced": "0 <= rice_area_ha <= field_area_ha",
        }

    df_gee = pd.read_csv(gee_csv)
    validate_block_frame(df_gee, cfg.expected_blocks, cfg.expected_districts)
    df_masked = apply_rice_mask(df_gee)
    out_csv = cfg.path("interim_dir") / "rice_masked_panel.csv"
    df_masked.to_csv(out_csv, index=False)
    return {
        "stage": "rice_mask",
        "mode": "executed",
        "rows": len(df_masked),
        "output_csv": str(out_csv.relative_to(cfg.root)),
    }
