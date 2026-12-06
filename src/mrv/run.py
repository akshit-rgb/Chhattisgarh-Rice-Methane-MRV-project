"""Canonical CLI entrypoint for the Chhattisgarh Rice Methane MRV pipeline (F-09 / F-15)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mrv.census import run_census
from mrv.config import MRVConfig, load_config
from mrv.gee_extract import run_gee_extract
from mrv.io import load_vector, validate_block_frame
from mrv.process_model import run_emissions
from mrv.reporting import run_reporting
from mrv.rice_mask import run_rice_mask
from mrv.scenarios import run_scenarios
from mrv.validation import run_validation

STAGES = (
    "ingest",
    "census",
    "features",
    "rice_mask",
    "emissions",
    "scenarios",
    "validate",
    "report",
)


def run_ingest(cfg: MRVConfig, dry_run: bool = False) -> dict:
    """Validate raw administrative boundaries and data layout."""
    blocks_path = cfg.path("boundaries_raw")
    districts_path = cfg.path("districts_raw")
    gdf_b = load_vector(blocks_path, expected_crs=cfg.storage_crs)
    validate_block_frame(gdf_b, cfg.expected_blocks, cfg.expected_districts)
    gdf_d = load_vector(districts_path, expected_crs=cfg.storage_crs)
    if len(gdf_d) != cfg.expected_districts:
        raise ValueError(f"Expected {cfg.expected_districts} districts, found {len(gdf_d)}")
    return {
        "stage": "ingest",
        "mode": "dry_run" if dry_run else "verified",
        "blocks": len(gdf_b),
        "districts": len(gdf_d),
        "storage_crs": cfg.storage_crs,
    }


def run_pipeline(
    stage: str = "all", dry_run: bool = False, config_path: Path | None = None
) -> list[dict]:
    """Execute one or all pipeline stages in canonical order."""
    cfg = load_config(config_path=config_path)
    selected = STAGES if stage == "all" else (stage,)
    handlers = {
        "ingest": run_ingest,
        "census": run_census,
        "features": run_gee_extract,
        "rice_mask": run_rice_mask,
        "emissions": run_emissions,
        "scenarios": run_scenarios,
        "validate": run_validation,
        "report": run_reporting,
    }
    results = []
    for s in selected:
        if s not in handlers:
            raise ValueError(f"Unknown stage '{s}'. Expected one of {STAGES} or 'all'.")
        res = handlers[s](cfg, dry_run=dry_run)
        results.append(res)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chhattisgarh Rice Methane MRV canonical pipeline")
    parser.add_argument(
        "--stage",
        default="all",
        choices=["all", *STAGES],
        help="Pipeline stage to execute (default: all)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs, schemas, and query plans without external credentials or data writes",
    )
    parser.add_argument("--config", type=Path, default=None, help="Optional path to config.yaml")
    args = parser.parse_args(argv)

    results = run_pipeline(stage=args.stage, dry_run=args.dry_run, config_path=args.config)
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
