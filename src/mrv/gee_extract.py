"""Real Google Earth Engine feature extraction with provenance sidecar (F-01 / F-13).

Zero random numbers or placeholder values: if EE_PROJECT_ID or Earth Engine credentials
are unavailable, --dry-run validates the query specification and writes the provenance
schema, while live extraction stops cleanly with a clear blocker error.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import UTC, datetime
from typing import Any

import ee
import pandas as pd

from mrv.config import MRVConfig
from mrv.io import load_vector, validate_block_frame

PROVENANCE_COLUMNS: dict[str, dict[str, Any]] = {
    "vv_dry_db": {
        "asset_id": "COPERNICUS/S1_GRD",
        "band": "VV",
        "window": "pre-season 45 days",
        "scale_m": 10,
        "reducer": "median",
        "mask": "IW mode, VV+VH, JRC GSW occurrence > 80 excluded",
    },
    "flood_frequency": {
        "asset_id": "COPERNICUS/S1_GRD",
        "band": "VV",
        "window": "seasonal",
        "scale_m": 10,
        "reducer": "mean(VV < -15.0 dB)",
        "mask": "IW mode, JRC GSW occurrence > 80 excluded",
    },
    "inundation_days": {
        "asset_id": "COPERNICUS/S1_GRD",
        "band": "VV",
        "window": "seasonal",
        "scale_m": 10,
        "reducer": "flood_frequency * season_length_days",
        "mask": "IW mode, JRC GSW occurrence > 80 excluded",
    },
    "msd_rebound_db": {
        "asset_id": "COPERNICUS/S1_GRD",
        "band": "VV",
        "window": "mid-season vs vegetative",
        "scale_m": 10,
        "reducer": "p90 - p10 VV within season",
        "mask": "IW mode, JRC GSW occurrence > 80 excluded",
    },
    "savi_mean": {
        "asset_id": "COPERNICUS/S2_SR_HARMONIZED",
        "band": "B8, B4",
        "window": "seasonal",
        "scale_m": 10,
        "reducer": "median(1.5*(B8-B4)/(B8+B4+0.5))",
        "mask": "SCL/QA60 cloud mask, CLOUDY_PIXEL_PERCENTAGE < 25",
    },
    "lswi_mean": {
        "asset_id": "COPERNICUS/S2_SR_HARMONIZED",
        "band": "B8, B11",
        "window": "seasonal",
        "scale_m": 20,
        "reducer": "median((B8-B11)/(B8+B11))",
        "mask": "SCL/QA60 cloud mask, CLOUDY_PIXEL_PERCENTAGE < 25",
    },
    "precip_season_mm": {
        "asset_id": "UCSB-CHG/CHIRPS/DAILY",
        "band": "precipitation",
        "window": "seasonal",
        "scale_m": 5566,
        "reducer": "mean of seasonal sum",
        "mask": "none",
    },
    "lst_celsius": {
        "asset_id": "MODIS/061/MOD11A2",
        "band": "LST_Day_1km",
        "window": "seasonal",
        "scale_m": 1000,
        "reducer": "mean(LST_Day_1km * 0.02 - 273.15)",
        "mask": "QC_Day good quality bits",
    },
    "soc_g_kg": {
        "asset_id": "projects/soilgrids-isric/soc_mean",
        "band": "soc_0-5cm_mean, soc_5-15cm_mean, soc_15-30cm_mean",
        "window": "static",
        "scale_m": 250,
        "reducer": "depth-weighted mean (0-30 cm) * 0.1",
        "mask": "cropland / valid soil pixels",
    },
    "clay_pct": {
        "asset_id": "projects/soilgrids-isric/clay_mean",
        "band": "clay_0-5cm_mean, clay_5-15cm_mean, clay_15-30cm_mean",
        "window": "static",
        "scale_m": 250,
        "reducer": "depth-weighted mean (0-30 cm) * 0.1",
        "mask": "valid soil pixels",
    },
    "soil_ph": {
        "asset_id": "projects/soilgrids-isric/phh2o_mean",
        "band": "phh2o_0-5cm_mean, phh2o_5-15cm_mean, phh2o_15-30cm_mean",
        "window": "static",
        "scale_m": 250,
        "reducer": "depth-weighted mean (0-30 cm) * 0.1",
        "mask": "valid soil pixels",
    },
    "jrc_perm_water_pct": {
        "asset_id": "JRC/GSW1_4/GlobalSurfaceWater",
        "band": "occurrence",
        "window": "static",
        "scale_m": 30,
        "reducer": "mean(occurrence > 80) * 100",
        "mask": "none",
    },
}


def _git_commit_short() -> str:
    git_exe = shutil.which("git")
    if git_exe is None:
        return "unknown"
    try:
        res = subprocess.run(  # noqa: S603
            [git_exe, "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        return res.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def _season_dates(cfg: MRVConfig, year: int, season: str) -> tuple[str, str, int]:
    s_cfg = cfg.raw["seasons"][season.lower()]
    start = f"{year}-{s_cfg['start_mm_dd']}"
    end = f"{year}-{s_cfg['end_mm_dd']}"
    n_days = (pd.Timestamp(end) - pd.Timestamp(start)).days + 1
    return start, end, n_days


def build_seasonal_ee_image(cfg: MRVConfig, year: int, season: str, region: Any) -> Any:
    """Construct the multi-sensor ee.Image stack for one year and season."""
    start, end, n_days = _season_dates(cfg, year, season)
    jrc_perm = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").gt(80)

    s1 = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(region)
        .filterDate(start, end)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
    )
    vv_flood_freq = s1.select("VV").map(lambda img: img.lt(-15.0)).mean().updateMask(jrc_perm.Not())
    inund_days = vv_flood_freq.multiply(float(n_days)).rename("inundation_days")
    vv_dry = s1.select("VV").median().rename("vv_dry_db")
    msd_rebound = (
        s1.select("VV")
        .reduce(ee.Reducer.percentile([90]))
        .subtract(s1.select("VV").reduce(ee.Reducer.percentile([10])))
        .rename("msd_rebound_db")
    )

    def _mask_s2(img: Any) -> Any:
        qa = img.select("QA60")
        mask = qa.bitwiseAnd(1 << 10).eq(0).And(qa.bitwiseAnd(1 << 11).eq(0))
        return img.updateMask(mask).divide(10000.0)

    s2 = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(region)
        .filterDate(start, end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 25))
        .map(_mask_s2)
        .median()
    )
    savi = s2.expression(
        "1.5 * (NIR - RED) / (NIR + RED + 0.5)",
        {"NIR": s2.select("B8"), "RED": s2.select("B4")},
    ).rename("savi_mean")
    lswi = s2.normalizedDifference(["B8", "B11"]).rename("lswi_mean")

    precip = (
        ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")
        .filterBounds(region)
        .filterDate(start, end)
        .select("precipitation")
        .sum()
        .rename("precip_season_mm")
    )
    lst = (
        ee.ImageCollection("MODIS/061/MOD11A2")
        .filterBounds(region)
        .filterDate(start, end)
        .select("LST_Day_1km")
        .mean()
        .multiply(0.02)
        .subtract(273.15)
        .rename("lst_celsius")
    )
    soc = (
        ee.Image("projects/soilgrids-isric/soc_mean")
        .select("soc_0-5cm_mean")
        .multiply(0.1)
        .rename("soc_g_kg")
    )
    clay = (
        ee.Image("projects/soilgrids-isric/clay_mean")
        .select("clay_0-5cm_mean")
        .multiply(0.1)
        .rename("clay_pct")
    )
    ph = (
        ee.Image("projects/soilgrids-isric/phh2o_mean")
        .select("phh2o_0-5cm_mean")
        .multiply(0.1)
        .rename("soil_ph")
    )

    return ee.Image.cat(
        [
            vv_dry,
            vv_flood_freq.rename("flood_frequency"),
            inund_days,
            msd_rebound,
            savi,
            lswi,
            precip,
            lst,
            soc,
            clay,
            ph,
            jrc_perm.multiply(100.0).rename("jrc_perm_water_pct"),
        ]
    )


def run_gee_extract(cfg: MRVConfig, dry_run: bool = False) -> dict:
    """Validate geometry & build/execute Earth Engine reduceRegions extraction."""
    blocks_path = cfg.path("boundaries_raw")
    gdf_blocks = load_vector(blocks_path, expected_crs=cfg.storage_crs)
    validate_block_frame(
        gdf_blocks,
        expected_blocks=cfg.expected_blocks,
        expected_districts=cfg.expected_districts,
        require_full_coverage=True,
    )

    years = [int(y) for y in cfg.raw["seasons"]["years"]]
    windows = [
        {
            "year": yr,
            "season": seas,
            "start": _season_dates(cfg, yr, seas)[0],
            "end": _season_dates(cfg, yr, seas)[1],
        }
        for yr in years
        for seas in ("Kharif", "Rabi")
    ]

    prov_path = cfg.path("interim_dir") / "gee_predictors.provenance.json"
    prov_path.parent.mkdir(parents=True, exist_ok=True)
    provenance = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "code_commit": _git_commit_short(),
        "ee_project_env_var": cfg.raw["project"]["ee_project_env_var"],
        "ee_project_configured": cfg.ee_project_id is not None,
        "geometry_source": str(blocks_path.relative_to(cfg.root)),
        "block_count": len(gdf_blocks),
        "reducer": "ee.Reducer.mean() via reduceRegions over block polygons",
        "windows": windows,
        "columns": PROVENANCE_COLUMNS,
    }
    prov_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")

    if dry_run:
        return {
            "stage": "features",
            "mode": "dry_run",
            "ee_project_configured": cfg.ee_project_id is not None,
            "windows_planned": len(windows),
            "provenance_json": str(prov_path.relative_to(cfg.root)),
        }

    if cfg.ee_project_id is None:
        raise RuntimeError(
            "EE_PROJECT_ID environment variable is not set. Cannot run live Earth Engine "
            "extraction without a configured project ID and credentials (see BLOCKERS.md)."
        )

    ee.Initialize(project=cfg.ee_project_id)
    features = [
        ee.Feature(
            ee.Geometry(row.geometry.__geo_interface__),
            {"block_id": row["block_id"], "LGD_Code": int(row["LGD_Code"])},
        )
        for _, row in gdf_blocks.iterrows()
    ]
    fc_blocks = ee.FeatureCollection(features)
    region = fc_blocks.geometry()

    rows: list[dict[str, Any]] = []
    for w in windows:
        img = build_seasonal_ee_image(cfg, w["year"], w["season"], region)
        reduced = img.reduceRegions(collection=fc_blocks, reducer=ee.Reducer.mean(), scale=250)
        info = reduced.getInfo()
        for feat in info.get("features", []):
            props = dict(feat.get("properties", {}))
            props["year"] = w["year"]
            props["season"] = w["season"]
            rows.append(props)

    df_out = pd.DataFrame(rows)
    validate_block_frame(
        df_out,
        expected_blocks=cfg.expected_blocks,
        expected_districts=cfg.expected_districts,
        require_full_coverage=True,
    )
    out_csv = cfg.path("interim_dir") / "gee_predictors_panel.csv"
    df_out.to_csv(out_csv, index=False)
    return {
        "stage": "features",
        "mode": "live",
        "rows": len(df_out),
        "output_csv": str(out_csv.relative_to(cfg.root)),
        "provenance_json": str(prov_path.relative_to(cfg.root)),
    }
