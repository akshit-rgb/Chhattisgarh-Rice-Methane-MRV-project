"""Deterministic block-wise field-polygon census & sample aggregation (F-06 / F-08)."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import geopandas as gpd

from mrv.config import MRVConfig
from mrv.io import compute_area_ha, load_vector, sha256_file, validate_block_frame


def run_census(cfg: MRVConfig, dry_run: bool = False) -> dict:
    """Aggregate committed FTW field sample polygons by immutable block_id.

    If full district FTW GeoParquet files are absent, operates strictly on the
    committed 19,800-polygon sample shapefile and labels every column/output as a sample.
    """
    blocks_path = cfg.path("boundaries_raw")
    sample_shp = cfg.path("field_sample_shp")
    out_csv = cfg.path("reports_dir") / "block_field_sample_summary.csv"
    prov_path = cfg.path("reports_dir") / "block_field_sample_summary.provenance.json"

    gdf_blocks = load_vector(blocks_path, expected_crs=cfg.storage_crs)
    validate_block_frame(
        gdf_blocks,
        expected_blocks=cfg.expected_blocks,
        expected_districts=cfg.expected_districts,
        require_full_coverage=True,
    )

    if dry_run:
        return {
            "stage": "census",
            "mode": "dry_run",
            "blocks_file": str(blocks_path.relative_to(cfg.root)),
            "sample_file": str(sample_shp.relative_to(cfg.root)),
            "sample_exists": sample_shp.exists(),
            "output_csv": str(out_csv.relative_to(cfg.root)),
        }

    gdf_parcels = load_vector(sample_shp, expected_crs=cfg.analysis_crs)
    gdf_parcels["parcel_area_ha"] = compute_area_ha(gdf_parcels, cfg.equal_area_crs)

    gdf_blocks_utm = gdf_blocks.to_crs(cfg.analysis_crs)
    gdf_blocks_utm["block_area_ha"] = compute_area_ha(gdf_blocks_utm, cfg.equal_area_crs)

    # Spatial join using parcel centroids in projected analysis CRS, keyed strictly by block_id
    pts = gpd.GeoDataFrame(
        {
            "parcel_area_ha": gdf_parcels["parcel_area_ha"].values,
            "ftw_conf": gdf_parcels["FTW_Conf"].values,
        },
        geometry=gdf_parcels.geometry.centroid,
        crs=cfg.analysis_crs,
    )
    joined = gpd.sjoin(
        pts,
        gdf_blocks_utm[["block_id", "LGD_Code", "geometry"]],
        how="left",
        predicate="within",
    )
    joined = joined[~joined.index.duplicated(keep="first")]

    unmatched_mask = joined["block_id"].isna()
    if unmatched_mask.any():
        miss = pts.loc[unmatched_mask]
        nearest = gpd.sjoin_nearest(
            miss,
            gdf_blocks_utm[["block_id", "LGD_Code", "geometry"]],
            how="left",
        )
        nearest = nearest[~nearest.index.duplicated(keep="first")]
        joined.loc[unmatched_mask, "block_id"] = nearest["block_id"].values
        joined.loc[unmatched_mask, "LGD_Code"] = nearest["LGD_Code"].values

    agg = joined.groupby("block_id", as_index=False).agg(
        field_sample_count=("parcel_area_ha", "count"),
        field_sample_area_ha=("parcel_area_ha", "sum"),
        mean_parcel_ha=("parcel_area_ha", "mean"),
        median_parcel_ha=("parcel_area_ha", "median"),
        pct_polygons_lt_1ha=("parcel_area_ha", lambda s: float((s < 1.0).mean() * 100.0)),
        mean_ftw_confidence=("ftw_conf", "mean"),
    )

    base = gdf_blocks_utm[["block_id", "LGD_Code", "Block", "District", "block_area_ha"]].rename(
        columns={"Block": "block_name", "District": "district_name"}
    )
    merged = base.merge(agg, on="block_id", how="left")
    merged["field_sample_count"] = merged["field_sample_count"].fillna(0).astype(int)
    for col in (
        "field_sample_area_ha",
        "mean_parcel_ha",
        "median_parcel_ha",
        "pct_polygons_lt_1ha",
        "mean_ftw_confidence",
    ):
        merged[col] = merged[col].fillna(0.0)

    merged["block_area_ha"] = merged["block_area_ha"].round(2)
    merged["field_sample_area_ha"] = merged["field_sample_area_ha"].round(2)
    merged["mean_parcel_ha"] = merged["mean_parcel_ha"].round(4)
    merged["median_parcel_ha"] = merged["median_parcel_ha"].round(4)
    merged["pct_polygons_lt_1ha"] = merged["pct_polygons_lt_1ha"].round(1)
    merged["mean_ftw_confidence"] = merged["mean_ftw_confidence"].round(4)
    merged["data_scope"] = "FTW_SAMPLE_19800_ONLY_NOT_FULL_CENSUS"

    merged = merged.sort_values(["district_name", "block_name", "LGD_Code"]).reset_index(drop=True)
    validate_block_frame(
        merged,
        expected_blocks=cfg.expected_blocks,
        expected_districts=cfg.expected_districts,
        require_full_coverage=True,
    )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_csv, index=False)

    provenance = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "scope": "FTW committed sample only (19,800 polygons, 600/district); full 14.4M parcel parquet not committed",
        "join_key": "block_id (immutable CG_LGD_<LGD_Code>)",
        "area_crs": cfg.equal_area_crs,
        "inputs": {
            str(blocks_path.relative_to(cfg.root)): {"sha256": sha256_file(blocks_path)},
            str(sample_shp.relative_to(cfg.root)): {"sha256": sha256_file(sample_shp)},
        },
        "summary": {
            "blocks_count": len(merged),
            "districts_count": int(merged["district_name"].nunique()),
            "total_sample_polygons": int(merged["field_sample_count"].sum()),
            "total_sample_area_ha": round(float(merged["field_sample_area_ha"].sum()), 2),
        },
    }
    prov_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")

    return {
        "stage": "census",
        "mode": "sample_only",
        "output_csv": str(out_csv.relative_to(cfg.root)),
        "provenance_json": str(prov_path.relative_to(cfg.root)),
        **provenance["summary"],
    }
