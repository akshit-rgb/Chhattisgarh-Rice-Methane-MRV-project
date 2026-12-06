"""CSV-driven documentation, web GeoJSON, dashboard, and manifest generation (Phase 12 / 13)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from mrv import __version__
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


def _write_dashboard_html(
    cfg: MRVConfig,
    df_sample: pd.DataFrame,
    geojson_path: Path,
    val_report: dict[str, Any],
) -> Path:
    """Generate honest, data-driven Web GIS dashboard (index.html) per Phase 12."""
    geojson_str = geojson_path.read_text(encoding="utf-8")
    tot_parcels = int(df_sample["field_sample_count"].sum())
    tot_area = float(df_sample["field_sample_area_ha"].sum())
    n_blocks = int(df_sample["block_id"].nunique())
    n_dist = int(df_sample["district_name"].nunique())
    val_status = val_report.get("status", "BLOCKED_NO_INDEPENDENT_OBSERVATIONS")
    n_obs = int(val_report.get("n_observations", 0))
    gwp = float(cfg.raw["emissions"]["gwp100_ch4"])
    efc = float(cfg.raw["emissions"]["ipcc_2019_efc_south_asia"])

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Chhattisgarh 146-Block Rice MRV — Observed Sample &amp; Status Dashboard</title>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: system-ui, -apple-system, sans-serif; }}
    body {{ display: flex; flex-direction: column; height: 100vh; background: #0b1120; color: #f8fafc; }}
    #banner {{
      background: #7c2d12; color: #ffedd5; padding: 8px 16px; font-size: 12px;
      border-bottom: 1px solid #ea580c; line-height: 1.4;
    }}
    #navbar {{
      background: #0f172a; border-bottom: 1px solid #1e293b; padding: 10px 18px;
      display: flex; justify-content: space-between; align-items: center;
    }}
    #navbar h1 {{ font-size: 15px; color: #38bdf8; }}
    #main {{ flex: 1; display: flex; overflow: hidden; }}
    #sidebar {{
      width: 400px; background: #111827; border-right: 1px solid #1f2937;
      padding: 12px 14px; overflow-y: auto;
    }}
    #map {{ flex: 1; height: 100%; }}
    .card {{ background: #1f2937; border: 1px solid #374151; border-radius: 8px; padding: 10px 12px; margin-bottom: 9px; }}
    .tag {{ display: inline-block; padding: 2px 6px; border-radius: 4px; font-size: 10px; font-weight: 700; text-transform: uppercase; margin-bottom: 4px; }}
    .tag-obs {{ background: rgba(56, 189, 248, 0.2); color: #38bdf8; }}
    .tag-mod {{ background: rgba(251, 191, 36, 0.2); color: #fbbf24; }}
    .tag-val {{ background: rgba(248, 113, 113, 0.2); color: #f87171; }}
    .label {{ font-size: 10.5px; color: #9ca3af; text-transform: uppercase; }}
    .val {{ font-size: 16px; font-weight: 700; color: #f8fafc; margin-top: 2px; }}
    .row {{ display: flex; justify-content: space-between; font-size: 11.5px; padding: 3.5px 0; border-bottom: 1px solid #374151; }}
    .row:last-child {{ border-bottom: none; }}
    footer {{ background: #0f172a; border-top: 1px solid #1e293b; padding: 6px 16px; font-size: 11px; color: #94a3b8; }}
  </style>
</head>
<body>
  <div id="banner">
    <strong>STATUS: SAMPLE &amp; PIPELINE SCAFFOLD ONLY (UNVALIDATED).</strong>
    Full 14.4M FTW census, live GEE retrievals, rice classification ground points, and independent chamber observations are pending (see <code>BLOCKERS.md</code>).
    No CH4 tonnage, verified emission reductions, or carbon-credit revenue is claimed.
  </div>
  <div id="navbar">
    <h1>Chhattisgarh 146-Block Rice MRV — Audit &amp; Sample Explorer (v{__version__})</h1>
    <span style="font-size:11.5px;color:#94a3b8;">Storage: EPSG:4326 | Area CRS: ESRI:102028 | GWP100(CH4): {gwp}</span>
  </div>
  <div id="main">
    <div id="sidebar">
      <div class="card">
        <span class="tag tag-obs">Observed / Committed Sample Data</span>
        <div class="row"><span>Spatial Coverage</span><strong>{n_blocks} Blocks / {n_dist} Districts</strong></div>
        <div class="row"><span>Temporal Coverage (Planned)</span><strong>2019-2026 (GEE pending)</strong></div>
        <div class="row"><span>FTW Sample Polygons (All Crops)</span><strong>{tot_parcels:,} ({tot_area:,.2f} ha)</strong></div>
      </div>
      <div class="card">
        <span class="tag tag-mod">Modelled Estimates, Scenarios &amp; Uncertainty</span>
        <div class="row"><span>Methodology</span><strong>IPCC 2019-style (EFc={efc})</strong></div>
        <div class="row"><span>Modelled CH4 / Rice Area</span><strong>Blocked (no live GEE)</strong></div>
        <div class="row"><span>AWD / DSR Scenarios</span><strong>Blocked (no baseline)</strong></div>
        <div class="row"><span>Uncertainty Method</span><strong>Monte Carlo (parameter budget)</strong></div>
      </div>
      <div class="card">
        <span class="tag tag-val">Independent Validation Results</span>
        <div class="row"><span>Method</span><strong>LOSO / LODO CV (kg/ha/day)</strong></div>
        <div class="row"><span>Verified Flux Observations</span><strong>n = {n_obs}</strong></div>
        <div class="row"><span>Validation Status</span><strong>{val_status}</strong></div>
      </div>
      <div class="card" id="inspector">
        <div class="label">Selected Block Inspector (Click Polygon)</div>
        <div id="blk-details" style="margin-top:6px;font-size:11.5px;color:#cbd5e1;">Click any block polygon to inspect LGD code, area (ESRI:102028), and FTW sample counts.</div>
      </div>
    </div>
    <div id="map"></div>
  </div>
  <footer>
    Data sources: Simplified LGD ADM3 boundaries (LGD 3638 corrected to Bemetara; 7144 = Baikunthpur); FTW 19,800-polygon sample (600/district). Limitations: see LIMITATIONS.md &amp; BLOCKERS.md.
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
        "- Prior synthetic diagnostics and circular ML claims were withdrawn because they evaluated models trained on a closed-form formula of pseudo-random predictors and correlated the target with itself plus noise. See [`VALIDATION_REPORT.md`](VALIDATION_REPORT.md) for full Phase 6/7 reconciliation.",
        "- The baseline estimator is an **IPCC 2019 Refinement-style process calculation** (`EF_c = 0.85 kg CH4 ha^-1 day^-1` South Asia default, Vol. 4 Ch. 5 Table 5.11) with seeded Monte Carlo parameter uncertainty propagation (`src/mrv/uncertainty.py`).",
        "- Pre-registered acceptance criteria are defined in [`docs/VALIDATION_PLAN.md`](docs/VALIDATION_PLAN.md). Evaluation remains blocked until verified peer-reviewed Indian rice flux observations are added to `data/validation/flux_observations.csv` (see [`BLOCKERS.md`](BLOCKERS.md)).",
    ]
    out_md = cfg.root / "MODEL_DIAGNOSTICS.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_md


def _write_readme(cfg: MRVConfig, df_sample: pd.DataFrame, val_report: dict[str, Any]) -> Path:
    """Regenerate README.md with all 13 Phase-13 sections strictly from verified outputs."""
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

    table_rows = [
        f"| {r['district_name']} | {r['block_name']} | `{r['block_id']}` ({int(r['LGD_Code'])}) | "
        f"{int(r['field_sample_count']):,} | {float(r['field_sample_area_ha']):,.2f} | "
        f"{float(r['mean_parcel_ha']):.4f} | {float(r['pct_polygons_lt_1ha']):.1f}% |"
        for _, r in top_sample.iterrows()
    ]
    naw_lines = [
        f"| {r['district_name']} | {r['block_name']} | `{r['block_id']}` ({int(r['LGD_Code'])}) | "
        f"{int(r['field_sample_count']):,} | {float(r['field_sample_area_ha']):,.2f} | "
        f"{float(r['mean_parcel_ha']):.4f} | {float(r['pct_polygons_lt_1ha']):.1f}% |"
        for _, r in naw_rows.iterrows()
    ]

    val_status = val_report.get("status", "BLOCKED")
    gwp = cfg.raw["emissions"]["gwp100_ch4"]
    efc = cfg.raw["emissions"]["ipcc_2019_efc_south_asia"]

    readme = f"""# Chhattisgarh Rice Methane MRV Pipeline (`v{__version__}`)

> **Status: Scientifically Audited Canonical Scaffold — Sample Only (Unvalidated)**
>
> All previously reported headline figures (full parcel census, annual CH4 tonnage, carbon revenue, circular ML R2, and registry compliance badges) have been **withdrawn** because the prior scripts used pseudo-random predictor generation, trained ML on a closed-form equation of its own inputs, and lacked committed source parquets and verified field observations. See [`AUDIT_REPORT.md`](AUDIT_REPORT.md), [`VALIDATION_REPORT.md`](VALIDATION_REPORT.md), and [`BLOCKERS.md`](BLOCKERS.md).

---

## 1. Project Objectives

Provide a transparent, reproducible, config-driven Measurement, Reporting, and Verification (MRV) software architecture for block-level paddy rice methane (`CH4`) accounting, uncertainty propagation, and mitigation scenario screening across Chhattisgarh, India, strictly separating observed inputs, remote-sensing indicators, modelled estimates, and independent validation.

## 2. Study Area

- **Region**: Chhattisgarh, India (`{n_dist}` districts, `{n_blocks}` Community Development blocks; total polygon area `{total_block_area_ha:,.2f} ha` in equal-area `ESRI:102028`).
- **Block Key Resolution**: Corrected `LGD_Code = 3638` (`NAWAGARH`, Bemetara) vs `LGD_Code = 3647` (`NAWAGARH`, Janjgir-Champa), and verified `LGD_Code = 7144` (`BAIKUNTHPUR`, Korea).
- **Seasons**: Kharif monsoon (`06-15` to `11-15`) and Rabi summer *Garma Dhan* (`01-15` to `05-15`).

## 3. System Architecture

Canonical package [`src/mrv/`](src/mrv/) driven by [`config.yaml`](config.yaml) and [`python -m mrv.run`](src/mrv/run.py):

`ingest -> census -> features -> rice_mask -> emissions -> scenarios -> validate -> report`

Legacy scripts (44 superseded scripts), synthetic benchmark CSVs, and old GEE dashboard scripts have been removed from `main` (preserved in pre-remediation git history at commit `14dd0f0`).

## 4. Data Sources & Committed Sample Summary

| Dataset / Metric | Value / Scope | Source File |
|---|---|---|
| Administrative Blocks | **{n_blocks}** (`{n_dist}` districts) | [`data/raw/boundaries/chhattisgarh_blocks_146.geojson`](data/raw/boundaries/chhattisgarh_blocks_146.geojson) |
| Committed FTW Sample Polygons | **{tot_parcels:,}** (`{tot_sample_ha:,.2f} ha`) | [`chhattisgarh_agribound_ftw_agriculture_field.shp`](data/processed/shapefiles/chhattisgarh_agribound_ftw_agriculture_field.shp) (`600`/district sample, all crops) |
| Independent Flux Observations | **{val_report.get("n_observations", 0)}** (`{val_status}`) | [`data/validation/flux_observations.csv`](data/validation/flux_observations.csv) |
| GEE Multi-Sensor Query Spec | S1, S2, CHIRPS, MODIS, SoilGrids, JRC | [`src/mrv/gee_extract.py`](src/mrv/gee_extract.py) (live run blocked on auth) |

### Top 8 Blocks in Committed FTW Sample (Generated from CSV)

| District | Block | `block_id` (LGD) | Sample Polygons | Sample Field Area (ha) | Mean Polygon (ha) | Polygons < 1 ha (%) |
|---|---|---|---:|---:|---:|---:|
{chr(10).join(table_rows)}

### Nawagarh Key-Collision Verification (`block_id` Join)

| District | Block | `block_id` (LGD) | Sample Polygons | Sample Field Area (ha) | Mean Polygon (ha) | Polygons < 1 ha (%) |
|---|---|---|---:|---:|---:|---:|
{chr(10).join(naw_lines)}

## 5. Processing Workflow

1. **`ingest`**: Assert CRS (`EPSG:4326` storage) and 146-block / 33-district key uniqueness (`src/mrv/io.py`).
2. **`census`**: Spatially aggregate committed FTW sample polygons by immutable `block_id` in `ESRI:102028` (`src/mrv/census.py`).
3. **`features`**: Build/execute GEE `reduceRegions` queries with provenance sidecars (`src/mrv/gee_extract.py`).
4. **`rice_mask`**: Classify seasonal rice area from S1+S2 indicators, enforcing `0 <= rice_area_ha <= field_area_ha` (`src/mrv/rice_mask.py`).
5. **`emissions`**: Compute IPCC 2019 Refinement-style daily/seasonal flux and Monte Carlo parameter uncertainty (`src/mrv/process_model.py`, `src/mrv/uncertainty.py`).
6. **`scenarios`**: Evaluate Low/Central/High AWD & DSR scenarios with N2O trade-offs, safeguards, leakage, and uncertainty deductions (`src/mrv/scenarios.py`).
7. **`validate` & `report`**: Run pre-registered LOSO/LODO CV (`src/mrv/validation.py`) and regenerate reports, dashboard, and SHA-256 `data/MANIFEST.csv` (`src/mrv/reporting.py`).

## 6. Methane Accounting Method

IPCC 2019 Refinement-style process calculation (not Tier 2; see [`METHODOLOGY.md`](METHODOLOGY.md)):

$$E_{{CH_4}} = \\frac{{A_{{\\text{{rice}}}} \\cdot (EF_c \\cdot SF_w \\cdot SF_p \\cdot SF_o \\cdot SF_s \\cdot Q_{{10}}^{{(T-28)/10}}) \\cdot D}}{{1000}}$$

with South Asia regional default $EF_c = {efc}\\text{{ kg CH}}_4\\text{{ ha}}^{{-1}}\\text{{ d}}^{{-1}}$ (Vol. 4 Ch. 5 Table 5.11) and IPCC AR6 non-fossil $\\text{{GWP}}_{{100}}(\\text{{CH}}_4) = {gwp}$ (Table 7.15).

## 7. Machine-Learning Methodology

Residual ML correction is **disabled** (`ml_residual_enabled = false`) until `n >= 30` independent flux observations across `>= 3` sites are available in `data/validation/flux_observations.csv` ([`MODEL_CARD.md`](MODEL_CARD.md)). Prior circular ML models predicting block tonnes on synthetic inputs have been withdrawn.

## 8. Validation Approach

Pre-registered Leave-One-Site-Out and Leave-One-District-Out CV in intensive units (`kg CH4 ha^-1 day^-1`) with 1,000-resample bootstrap 95% CIs and `libpysal`/`esda` Moran's I ([`docs/VALIDATION_PLAN.md`](docs/VALIDATION_PLAN.md), [`VALIDATION_REPORT.md`](VALIDATION_REPORT.md)).

## 9. Dashboard Instructions

```bash
python run_dashboard.py
# Opens http://localhost:8000/index.html displaying observed sample counts & validation status
```

## 10. Installation Instructions

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt -r requirements-dev.txt
pip install -e . --no-deps
```

## 11. Reproduction Instructions

```bash
python -m mrv.run --dry-run
python -m mrv.run --stage census
python -m mrv.run --stage validate
python -m mrv.run --stage report
python audit_checks.py
pytest -q
ruff check . && ruff format --check .
bandit -r src -ll
```

## 12. Limitations

See [`LIMITATIONS.md`](LIMITATIONS.md) and [`BLOCKERS.md`](BLOCKERS.md): live GEE extraction, full 14.4 M parcel parquets, rice ground-reference points, official ICRISAT/UPAg/CGWB tables, and independent chamber observations are not currently available.

## 13. Future Improvements

Supply `EE_PROJECT_ID` + Earth Engine credentials, ingest official UPAg/CGWB tables, collect multi-site Chhattisgarh chamber/flux measurements, calibrate the S1/S2 rice classifier on field points, and validate residual ML corrections under LOSO CV.

## Data Licences & Documentation

- [`DATA_DICTIONARY.md`](DATA_DICTIONARY.md) | [`METHODOLOGY.md`](METHODOLOGY.md) | [`MODEL_CARD.md`](MODEL_CARD.md) | [`VALIDATION_REPORT.md`](VALIDATION_REPORT.md) | [`LIMITATIONS.md`](LIMITATIONS.md) | [`AUDIT_REPORT.md`](AUDIT_REPORT.md) | [`CHANGELOG.md`](CHANGELOG.md) | [`NOTICE_THIRD_PARTY_DATA.md`](NOTICE_THIRD_PARTY_DATA.md) | [`LICENSE`](LICENSE) | [`CITATION.cff`](CITATION.cff)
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
        "status": "BLOCKED_NO_INDEPENDENT_OBSERVATIONS",
        "n_observations": 0,
        "ml_residual_enabled": False,
    }
    if val_json.exists():
        val_report = json.loads(val_json.read_text(encoding="utf-8"))

    geojson_path = _build_web_geojson(cfg, df_sample)
    html_path = _write_dashboard_html(cfg, df_sample, geojson_path, val_report)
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
