"""Tests that README.md statistics match committed CSV reports."""

import pandas as pd

from mrv.config import load_config


def test_readme_matches_sample_summary_csv() -> None:
    cfg = load_config()
    csv_path = cfg.path("reports_dir") / "block_field_sample_summary.csv"
    df = pd.read_csv(csv_path)
    readme = (cfg.root / "README.md").read_text(encoding="utf-8")

    total_parcels = f"{int(df['field_sample_count'].sum()):,}"
    total_area = f"{float(df['field_sample_area_ha'].sum()):,.2f} ha"
    assert total_parcels in readme
    assert total_area in readme
    assert "CG_LGD_3638" in readme
    assert "CG_LGD_3647" in readme
