"""I/O, CRS enforcement, data-integrity invariants, and SHA-256 manifest helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyproj


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_vector(path: Path, expected_crs: str | None = None) -> gpd.GeoDataFrame:
    """Load a vector dataset and strictly assert CRS presence (and equality if specified)."""
    if not path.exists():
        raise FileNotFoundError(f"Vector file not found: {path}")
    gdf = gpd.read_file(path)
    if gdf.crs is None:
        raise ValueError(f"Vector layer {path} has no CRS defined")
    if expected_crs is not None:
        expected = pyproj.CRS.from_user_input(expected_crs)
        if not gdf.crs.equals(expected):
            raise ValueError(
                f"CRS mismatch for {path}: got '{gdf.crs.to_string()}', expected '{expected.to_string()}'"
            )
    return gdf


def compute_area_ha(gdf: gpd.GeoDataFrame, equal_area_crs: str = "ESRI:102028") -> pd.Series:
    """Compute polygon areas in hectares strictly in an equal-area CRS."""
    if gdf.crs is None:
        raise ValueError("Cannot compute area on a GeoDataFrame with undefined CRS")
    gdf_ea = gdf.to_crs(equal_area_crs)
    return (gdf_ea.geometry.area / 10000.0).astype(float)


def validate_block_frame(
    df: pd.DataFrame,
    expected_blocks: int = 146,
    expected_districts: int = 33,
    require_full_coverage: bool = True,
) -> None:
    """Validate immutable block_id/LGD_Code keys and administrative counts via ValueError."""
    key_col = "block_id" if "block_id" in df.columns else "LGD_Code"
    if key_col not in df.columns:
        raise ValueError("DataFrame must contain immutable block key 'block_id' or 'LGD_Code'")
    if df[key_col].isna().any():
        raise ValueError(f"Column '{key_col}' contains null values")

    dist_col = next(
        (c for c in ("district_name", "District") if c in df.columns),
        None,
    )
    if dist_col is None:
        raise ValueError("DataFrame missing district column ('district_name' or 'District')")

    if "LGD_Code" in df.columns:
        naw_3638 = df[df["LGD_Code"].astype(int) == 3638]
        if not naw_3638.empty:
            bad = naw_3638[naw_3638[dist_col].astype(str).str.strip().str.lower() != "bemetara"]
            if not bad.empty:
                raise ValueError(
                    f"Nawagarh LGD_Code 3638 misassigned to {bad[dist_col].tolist()} instead of Bemetara"
                )

    has_panel_keys = "season" in df.columns and "year" in df.columns
    if has_panel_keys:
        dup_mask = df.duplicated(subset=[key_col, "season", "year"])
        if dup_mask.any():
            raise ValueError(
                f"Found {int(dup_mask.sum())} duplicate ({key_col}, season, year) rows"
            )
    else:
        dup_mask = df.duplicated(subset=[key_col])
        if dup_mask.any():
            raise ValueError(f"Found {int(dup_mask.sum())} duplicate {key_col} rows")

    if require_full_coverage:
        n_blk = int(df[key_col].nunique())
        n_dist = int(df[dist_col].nunique())
        if n_blk != expected_blocks:
            raise ValueError(f"Expected {expected_blocks} unique blocks, found {n_blk}")
        if n_dist != expected_districts:
            raise ValueError(f"Expected {expected_districts} unique districts, found {n_dist}")


def validate_rice_le_field(df: pd.DataFrame) -> None:
    """Enforce physical invariant: 0 <= rice_area_ha <= field_area_ha."""
    if "rice_area_ha" not in df.columns or "field_area_ha" not in df.columns:
        raise ValueError("Expected both 'rice_area_ha' and 'field_area_ha' columns")
    valid = df["rice_area_ha"].notna() & df["field_area_ha"].notna()
    sub = df[valid]
    if (sub["rice_area_ha"] < 0).any() or (sub["field_area_ha"] < 0).any():
        raise ValueError("Negative rice_area_ha or field_area_ha detected")
    viol = sub[sub["rice_area_ha"] > sub["field_area_ha"] + 1e-6]
    if not viol.empty:
        raise ValueError(
            f"Physical invariant violated in {len(viol)} rows: rice_area_ha > field_area_ha"
        )


def build_data_manifest(data_dir: Path, manifest_path: Path) -> pd.DataFrame:
    """Generate SHA-256 manifest (data/MANIFEST.csv) for all committed files under data/."""
    rows = []
    for fp in sorted(data_dir.rglob("*")):
        if not fp.is_file() or fp.resolve() == manifest_path.resolve():
            continue
        rel = fp.relative_to(data_dir).as_posix()
        stage = rel.split("/", 1)[0]
        rows.append(
            {
                "relative_path": rel,
                "stage": stage,
                "size_bytes": fp.stat().st_size,
                "sha256": sha256_file(fp),
            }
        )
    df = pd.DataFrame(rows)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(manifest_path, index=False)
    return df
