"""Tests for CRS enforcement and equal-area distortion checks."""

import pytest

from mrv.config import load_config
from mrv.io import compute_area_ha, load_vector


def test_load_vector_crs_assertion() -> None:
    cfg = load_config()
    raw_path = cfg.path("boundaries_raw")
    gdf = load_vector(raw_path, expected_crs=cfg.storage_crs)
    assert len(gdf) == 146

    with pytest.raises(ValueError, match="CRS mismatch"):
        load_vector(raw_path, expected_crs=cfg.analysis_crs)


def test_equal_area_vs_utm44n_distortion_bound() -> None:
    cfg = load_config()
    gdf = load_vector(cfg.path("boundaries_raw"), expected_crs=cfg.storage_crs)
    area_aea = compute_area_ha(gdf, cfg.equal_area_crs)
    area_utm = compute_area_ha(gdf, cfg.analysis_crs)
    rel_diff_pct = abs(area_utm.sum() - area_aea.sum()) / area_aea.sum() * 100.0
    max_blk_diff_pct = ((area_utm - area_aea).abs() / area_aea * 100.0).max()
    assert rel_diff_pct < 0.10
    assert max_blk_diff_pct < 0.25
