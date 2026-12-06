"""Tests for immutable block_id / LGD_Code uniqueness and Nawagarh collision fix."""

import geopandas as gpd
import pandas as pd
import pytest

from mrv.config import load_config
from mrv.io import validate_block_frame


def test_raw_boundaries_146_blocks_33_districts() -> None:
    cfg = load_config()
    gdf = gpd.read_file(cfg.path("boundaries_raw"))
    validate_block_frame(gdf, expected_blocks=146, expected_districts=33)

    naw = gdf[gdf["Block"].str.upper() == "NAWAGARH"].sort_values("LGD_Code")
    assert len(naw) == 2
    assert list(naw["LGD_Code"]) == [3638, 3647]
    assert list(naw["District"]) == ["Bemetara", "Janjgir-Champa"]

    baikunthpur = gdf[gdf["LGD_Code"] == 7144]
    assert len(baikunthpur) == 1
    assert baikunthpur.iloc[0]["Block"].upper() == "BAIKUNTHPUR"


def test_duplicate_block_season_year_raises() -> None:
    df = pd.DataFrame(
        [
            {
                "block_id": "CG_LGD_3638",
                "LGD_Code": 3638,
                "district_name": "Bemetara",
                "year": 2024,
                "season": "Kharif",
            },
            {
                "block_id": "CG_LGD_3638",
                "LGD_Code": 3638,
                "district_name": "Bemetara",
                "year": 2024,
                "season": "Kharif",
            },
        ]
    )
    with pytest.raises(ValueError, match="duplicate"):
        validate_block_frame(df, require_full_coverage=False)


def test_misassigned_3638_raises() -> None:
    df = pd.DataFrame(
        [{"block_id": "CG_LGD_3638", "LGD_Code": 3638, "district_name": "Janjgir-Champa"}]
    )
    with pytest.raises(ValueError, match="Bemetara"):
        validate_block_frame(df, require_full_coverage=False)
