"""CSV-driven documentation, web GeoJSON, dashboard, and manifest generation (F-05 / F-21)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from mrv.config import MRVConfig
from mrv.io import build_data_manifest, load_vector, validate_block_frame


def _build_web_geojson(cfg: MRVConfig, df_sample: pd.DataFrame) -> Path:
    """Export simplified 146-block GeoJSON in EPSG:4326 with verified sample columns only."""
    gdf_blocks = load_vector(cfg.path("boundaries_raw"), expected_crs=cfg.storage_crs)
    validate_block_frame(gdf_blocks, cfg.expected_blocks, cfg.expected_districts)

    cols = [
        "block_id",
        "field_sample_count",
        "field_sample_area_ha",
        "mean_parcel_ha",
        "pct_polygons_lt_1ha",
        "mean_ftw_confidence",
    ]
    merged = gdf_blocks.merge(df_sample[cols], on="block_id", how="left")
    merged["geometry"] = merged.geometry.simplify(0.002, preserve_topology=True)

    out_geo = cfg.path("processed_dir") / "cg_blocks_mrv_web.geojson"
    merged.to_file(out_geo, driver="GeoJSON")
    return out_geo


def _write_dashboard_html(cfg: MRVConfig, df_sample: pd.DataFrame, geojson_path: Path) -> Path:
    """Generate honest, data-driven Web GIS dashboard (index.html) with limitations banner."""
    geojson_str = geojson_path.read_text(encoding="utf-8")
    tot_parcels = int(df_sample["field_sample_count"].sum())
    tot_area = float(df_sample["field_sample_area_ha"].sum())
    n_blocks = int(df_sample["block_id"].nunique())
    n_dist = int(df_sample["district_name"].nunique())

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Chhattisgarh 146-Block Rice MRV — Sample &amp; Geometry Explorer</title>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: system-ui, -apple-system, sans-serif; }}
    body {{ display: flex; flex-direction: column; height: 100vh; background: #0b1120; color: #f8fafc; }}
    #banner {{
      background: #7c2d12; color: #ffedd5; padding: 8px 16px; font-size: 12.5px;
      border-bottom: 1px solid #ea580c; line-height: 1.4;
    }}
    #navbar {{
      background: #0f172a; border-bottom: 1px solid #1e293b; padding: 10px 18px;
      display: flex; justify-content: space-between; align-items: center;
    }}
    #navbar h1 {{ font-size: 15px; color: #38bdf8; }}
    #main {{ flex: 1; display: flex; overflow: hidden; }}
    #sidebar {{
      width: 360px; background: #111827; border-right: 1px solid #1f2937;
      padding: 14px 16px; overflow-y: auto;
    }}
    #map {{ flex: 1; height: 100%; }}
    .card {{ background: #1f2937; border: 1px solid #374151; border-radius: 8px; padding: 10px 12px; margin-bottom: 10px; }}
    .label {{ font-size: 11px; color: #9ca3af; text-transform: uppercase; }}
    .val {{ font-size: 18px; font-weight: 700; color: #38bdf8; margin-top: 2px; }}
    .row {{ display: flex; justify-content: space-between; font-size: 12px; padding: 4px 0; border-bottom: 1px solid #374151; }}
    .row:last-child {{ border-bottom: none; }}
    footer {{ background: #0f172a; border-top: 1px solid #1e293b; padding: 6px 16px; font-size: 11px; color: #94a3b8; }}
  </style>
</head>
<body>
  <div id="banner">
    <strong>STATUS: SAMPLE &amp; PIPELINE SCAFFOLD ONLY (UNVALIDATED).</strong>
    Full 14.4M FTW census, live Google Earth Engine retrievals, rice classification ground points, and independent chamber observations are pending (see <code>BLOCKERS.md</code>).
    Metrics below reflect only the committed {tot_parcels:,}-polygon FTW sample ({tot_area:,.2f} ha) across {n_blocks} blocks / {n_dist} districts. No CH4 tonnage or carbon revenue is claimed here.
  </div>
  <div id="navbar">
    <h1>Chhattisgarh 146-Block Rice MRV — Geometry &amp; FTW Sample Explorer</h1>
    <span style="font-size:12px;color:#94a3b8;">Storage: EPSG:4326 | Areas: ESRI:102028</span>
  </div>
  <div id="main">
    <div id="sidebar">
      <div class="card">
        <div class="label">Committed Blocks / Districts</div>
        <div class="val">{n_blocks} Blocks / {n_dist} Districts</div>
      </div>
      <div class="card">
        <div class="label">FTW Sample Polygons (All Crops, Not Rice-Only)</div>
        <div class="val">{tot_parcels:,} ({tot_area:,.2f} ha)</div>
      </div>
      <div class="card" id="inspector">
        <div class="label">Selected Block (Click Map)</div>
        <div id="blk-details" style="margin-top:6px;font-size:12px;color:#cbd5e1;">Click any block polygon to inspect LGD code, area (ESRI:102028), and FTW sample counts.</div>
      </div>
    </div>
    <div id="map"></div>
  </div>
  <footer>
    Data sources: LGD ADM3 boundaries (simplified; LGD 3638 corrected to Bemetara); Fields of the World (FTW) 19,800-polygon sample (600/district). See docs/DATA_DICTIONARY.md and BLOCKERS.md.
  </footer>
  <script>
    const blocksGeo = {geojson_str};
    const map = L.map('map').setView([21.25, 81.9], 7);
    L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{
      attribution: '&copy; OpenStreetMap contributors'
    }}).addTo(map);
    function colorForCount(c) {{
      return c > 200 ? '#0284c7' : c > 120 ? '#0ea5e9' : c > 60 ? '#38bdf8' : '#7dd3fc';
    }}
    L.geoJSON(blocksGeo, {{
      style: (f) => ({{
        color: '#1e293b', weight: 1, fillOpacity: 0.55,
        fillColor: colorForCount(f.properties.field_sample_count || 0)
      }}),
      onEachFeature: (f, layer) => {{
        layer.on('click', () => {{
          const p = f.properties;
          document.getElementById('blk-details').innerHTML = `
            <div class="row"><span>Block</span><strong>${{p.Block}}</strong></div>
            <div class="row"><span>District</span><strong>${{p.District}}</strong></div>
            <div class="row"><span>block_id / LGD</span><strong>${{p.block_id}} (${{p.LGD_Code}})</strong></div>
            <div class="row"><span>Block Area (Albers)</span><strong>${{Number(p.area_ha_aea).toLocaleString()}} ha</strong></div>
            <div class="row"><span>FTW Sample Polygons</span><strong>${{p.field_sample_count}}</strong></div>
            <div class="row"><span>FTW Sample Area</span><strong>${{p.field_sample_area_ha}} ha</strong></div>
          `;
        }});
      }}
    }}).addTo(map);
  </script>
</body>
</html>
"""
    out_html = cfg.root / "index.html"
    out_html.write_text(html, encoding="utf-8")
    return out_html


def _write_diagnostics_md(cfg: MRVConfig, val_report: dict[str, Any]) -> Path:
    """Write truthful MODEL_DIAGNOSTICS.md from validation_summary.json."""
    status = val_report.get("status", "UNKNOWN")
    n_obs = val_report.get("n_observations", 0)
    verdict = val_report.get("verdict", "BLOCKED")
    lines = [
        "# Model Diagnostics & Independent Validation Status",
        "",
        f"- **Generated (UTC)**: `{datetime.now(UTC).isoformat()}`",
        f"- **Validation Status**: `{status}`",
        f"- **Independent Observations (`data/validation/flux_observations.csv`)**: `{n_obs}`",
        f"- **ML Residual Correction Enabled**: `{val_report.get('ml_residual_enabled', False)}`",
        f"- **Verdict**: `{verdict}`",
        "",
        "## Methodological Notes",
        "- Prior synthetic diagnostics and circular ML claims were withdrawn because they evaluated models trained on a closed-form formula of simulated `np.random` predictors and correlated the target with itself plus noise.",
        "- The baseline estimator is an **IPCC 2019 Refinement-style process calculation** (`EF_c = 0.85 kg CH4 ha^-1 day^-1` South Asia default, Vol. 4 Ch. 5 Table 5.11) with seeded Monte Carlo parameter uncertainty propagation (`src/mrv/uncertainty.py`).",
        "- Pre-registered acceptance criteria are defined in [`docs/VALIDATION_PLAN.md`](docs/VALIDATION_PLAN.md). Evaluation remains blocked until verified peer-reviewed Indian rice flux observations are added to `data/validation/flux_observations.csv` (see [`BLOCKERS.md`](BLOCKERS.md)).",
    ]
    out_md = cfg.root / "MODEL_DIAGNOSTICS.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_md


def _write_readme(cfg: MRVConfig, df_sample: pd.DataFrame, val_report: dict[str, Any]) -> Path:
    """Regenerate README.md strictly from verified CSV/JSON outputs with honest limitations."""
    n_blocks = int(df_sample["block_id"].nunique())
    n_dist = int(df_sample["district_name"].nunique())
    tot_parcels = int(df_sample["field_sample_count"].sum())
    tot_sample_ha = float(df_sample["field_sample_area_ha"].sum())
    total_block_area_ha = (
        float(df_sample["area_ha_aea"].sum())
        if "area_ha_aea" in df_sample.columns
        else float(df_sample["block_area_ha"].sum())
    )

    top_sample = df_sample.sort_values("field_sample_area_ha", ascending=False).head(8)
    naw_rows = df_sample[df_sample["LGD_Code"].isin([3638, 3647])].sort_values("LGD_Code")

    table_rows = []
    for _, r in top_sample.iterrows():
        table_rows.append(
            f"| {r['district_name']} | {r['block_name']} | `{r['block_id']}` ({int(r['LGD_Code'])}) | "
            f"{int(r['field_sample_count']):,} | {float(r['field_sample_area_ha']):,.2f} | "
            f"{float(r['mean_parcel_ha']):.4f} | {float(r['pct_polygons_lt_1ha']):.1f}% |"
        )
    naw_lines = [
        f"| {r['district_name']} | {r['block_name']} | `{r['block_id']}` ({int(r['LGD_Code'])}) | "
        f"{int(r['field_sample_count']):,} | {float(r['field_sample_area_ha']):,.2f} | "
        f"{float(r['mean_parcel_ha']):.4f} | {float(r['pct_polygons_lt_1ha']):.1f}% |"
        for _, r in naw_rows.iterrows()
    ]

    val_status = val_report.get("status", "BLOCKED")
    gwp = cfg.raw["emissions"]["gwp100_ch4"]
    efc = cfg.raw["emissions"]["ipcc_2019_efc_south_asia"]

    readme = f"""# Chhattisgarh Rice Methane MRV Pipeline

> **Project Status: Rebuilt Canonical Pipeline — Sample & Scaffold Only (Unvalidated)**
>
> All previously reported headline figures (full parcel census, annual CH4 tonnage, carbon revenue, circular ML R2, and registry compliance badges) have been **withdrawn** because the prior scripts simulated predictors with `np.random`, trained ML on a closed-form equation of its own inputs, and lacked committed source parquets and verified field observations. See [`RESOLUTION_REPORT.md`](RESOLUTION_REPORT.md) and [`BLOCKERS.md`](BLOCKERS.md).

---

## Summary of Committed Data (Computed from Outputs)

| Metric | Value | Scope / Source |
|---|---:|---|
| Administrative Blocks | **{n_blocks}** | [`data/raw/boundaries/chhattisgarh_blocks_146.geojson`](data/raw/boundaries/chhattisgarh_blocks_146.geojson) |
| Administrative Districts | **{n_dist}** | [`data/raw/boundaries/chhattisgarh_districts_33.geojson`](data/raw/boundaries/chhattisgarh_districts_33.geojson) |
| Total State Polygon Area (`ESRI:102028`) | **{total_block_area_ha:,.2f} ha** | Equal-area Albers (`EPSG:32644` differs by -0.03% statewide) |
| Committed FTW Sample Polygons | **{tot_parcels:,}** | [`chhattisgarh_agribound_ftw_agriculture_field.shp`](data/processed/shapefiles/chhattisgarh_agribound_ftw_agriculture_field.shp) (`600`/district sample, all crops) |
| Committed FTW Sample Area | **{tot_sample_ha:,.2f} ha** | Sample polygon footprint only — **not** rice-only area and **not** a full state census |
| Independent Flux Observations | **{val_report.get("n_observations", 0)}** | [`data/validation/flux_observations.csv`](data/validation/flux_observations.csv) (Validation status: `{val_status}`) |

---

## Committed FTW Sample Summary (Top 8 by Sample Area & Both Nawagarh Blocks)

Generated directly from [`outputs/reports/block_field_sample_summary.csv`](outputs/reports/block_field_sample_summary.csv) using immutable `block_id` joins:

| District | Block | `block_id` (LGD) | Sample Polygons | Sample Field Area (ha) | Mean Polygon (ha) | Polygons < 1 ha (%) |
|---|---|---|---:|---:|---:|---:|
{chr(10).join(table_rows)}

### Nawagarh Key-Collision Verification (`block_id` Join)

| District | Block | `block_id` (LGD) | Sample Polygons | Sample Field Area (ha) | Mean Polygon (ha) | Polygons < 1 ha (%) |
|---|---|---|---:|---:|---:|---:|
{chr(10).join(naw_lines)}

---

## Method Summary & Equations

- **Coordinate Reference Systems**: Exchange files stored in `EPSG:4326`; spatial proximity/cartography in `EPSG:32644`; all areas computed in equal-area `ESRI:102028` (see [`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md)).
- **Rice Area Mask (`src/mrv/rice_mask.py`)**: Separates total field footprint (`field_area_ha`) from seasonal paddy rice area (`rice_area_ha`) using Sentinel-1 flood-pulse and Sentinel-2 SAVI/LSWI phenology, enforcing `0 <= rice_area_ha <= field_area_ha`.
- **Process Emissions Model (`src/mrv/process_model.py`)**: IPCC 2019 Refinement-style process calculation (not Tier 2):
  $$\\text{{EF}}_i = \\text{{EF}}_c \\cdot SF_w \\cdot SF_p \\cdot SF_o \\cdot SF_s \\cdot Q_{{10}}^{{(T - 28)/10}}$$
  with South Asia regional default $\\text{{EF}}_c = {efc}\\text{{ kg CH}}_4\\text{{ ha}}^{{-1}}\\text{{ d}}^{{-1}}$ (2019 Refinement Vol. 4 Ch. 5 Table 5.11), seasonal $\\text{{CH}}_4 = \\text{{EF}}_i \\cdot \\text{{inundation\\_days}} \\cdot \\text{{rice\\_area\\_ha}} / 1000$ (t $\\text{{CH}}_4$), and $\\text{{CO}}_2\\text{{e}} = \\text{{CH}}_4 \\cdot {gwp}$ (configured `gwp100_ch4` in [`config.yaml`](config.yaml)).
- **Uncertainty (`src/mrv/uncertainty.py`)**: Seeded Monte Carlo parameter uncertainty propagation (never presented as validation).
- **Validation (`src/mrv/validation.py`)**: Pre-registered LOSO/LODO evaluation in $\\text{{kg CH}}_4\\text{{ ha}}^{{-1}}\\text{{ d}}^{{-1}}$ against independent studies ([`docs/VALIDATION_PLAN.md`](docs/VALIDATION_PLAN.md)).

---

## Known Limitations & Blockers

1. **No Live GEE Execution**: `EE_PROJECT_ID` and credentials were not provided (`src/mrv/gee_extract.py` supports `--dry-run`).
2. **Full 14.4 M Parcel Census Absent**: Source `district_*_ftw.parquet` files are not committed; only the 19,800-polygon sample is present.
3. **No Ground-Reference Rice Points**: Seasonal rice classifier accuracy cannot be measured until ground points are supplied.
4. **No Independent Flux Validation Rows**: `data/validation/flux_observations.csv` has 0 verified rows (`validation_summary.json` status: `{val_status}`).
5. **No Official District/Groundwater Tables**: Synthetic ICRISAT/UPAg/chamber CSVs were quarantined to `legacy/synthetic_benchmarks/`.

See [`BLOCKERS.md`](BLOCKERS.md) for exact required inputs and file formats.

---

## Reproducing

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt -r requirements-dev.txt
python -m mrv.run --dry-run
python audit_checks.py
pytest -q
ruff check . && ruff format --check .
bandit -r src -ll
```

## Data Sources & Licences

See [`NOTICE_THIRD_PARTY_DATA.md`](NOTICE_THIRD_PARTY_DATA.md), [`LICENSE`](LICENSE), and [`CITATION.cff`](CITATION.cff).
"""
    out_readme = cfg.root / "README.md"
    out_readme.write_text(readme, encoding="utf-8")
    return out_readme


def run_reporting(cfg: MRVConfig, dry_run: bool = False) -> dict[str, Any]:
    """Generate CSV-driven reports, web GeoJSON, index.html, MODEL_DIAGNOSTICS.md, README.md, MANIFEST.csv."""
    sample_csv = cfg.path("reports_dir") / "block_field_sample_summary.csv"
    val_json = cfg.path("reports_dir") / "validation_summary.json"

    if dry_run:
        return {
            "stage": "report",
            "mode": "dry_run",
            "sample_csv_exists": sample_csv.exists(),
            "validation_json_exists": val_json.exists(),
        }

    if not sample_csv.exists():
        raise FileNotFoundError(
            f"Missing sample census summary: {sample_csv}. Run census stage first."
        )
    df_sample = pd.read_csv(sample_csv)
    validate_block_frame(df_sample, cfg.expected_blocks, cfg.expected_districts)

    val_report: dict[str, Any] = {
        "status": "NOT_RUN",
        "n_observations": 0,
        "ml_residual_enabled": False,
    }
    if val_json.exists():
        val_report = json.loads(val_json.read_text(encoding="utf-8"))

    geojson_path = _build_web_geojson(cfg, df_sample)
    html_path = _write_dashboard_html(cfg, df_sample, geojson_path)
    diag_path = _write_diagnostics_md(cfg, val_report)
    readme_path = _write_readme(cfg, df_sample, val_report)
    manifest_df = build_data_manifest(cfg.root / "data", cfg.path("manifest_csv"))

    return {
        "stage": "report",
        "mode": "executed",
        "outputs": [
            str(geojson_path.relative_to(cfg.root)),
            str(html_path.relative_to(cfg.root)),
            str(diag_path.relative_to(cfg.root)),
            str(readme_path.relative_to(cfg.root)),
            str(cfg.path("manifest_csv").relative_to(cfg.root)),
        ],
        "manifest_files": len(manifest_df),
    }
