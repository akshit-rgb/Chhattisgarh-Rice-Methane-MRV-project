"""Configuration loading and path resolution for the MRV pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config.yaml"


@dataclass(frozen=True)
class MRVConfig:
    """Typed wrapper around config.yaml and environment variables."""

    root: Path
    raw: dict[str, Any]

    @property
    def storage_crs(self) -> str:
        return str(self.raw["crs"]["storage"])

    @property
    def analysis_crs(self) -> str:
        return str(self.raw["crs"]["analysis"])

    @property
    def equal_area_crs(self) -> str:
        return str(self.raw["crs"]["equal_area"])

    @property
    def expected_blocks(self) -> int:
        return int(self.raw["project"]["expected_blocks"])

    @property
    def expected_districts(self) -> int:
        return int(self.raw["project"]["expected_districts"])

    @property
    def ee_project_id(self) -> str | None:
        env_key = str(self.raw["project"]["ee_project_env_var"])
        val = os.getenv(env_key, "").strip()
        return val or None

    def path(self, key: str) -> Path:
        rel = Path(self.raw["paths"][key])
        return rel if rel.is_absolute() else (self.root / rel)


def load_config(config_path: Path | None = None, root: Path | None = None) -> MRVConfig:
    """Load YAML configuration from disk and validate required sections."""
    cfg_path = config_path or DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid configuration structure in {cfg_path}")
    for section in ("project", "crs", "paths", "seasons", "emissions", "validation"):
        if section not in data:
            raise ValueError(f"Missing required config section '{section}' in {cfg_path}")
    return MRVConfig(root=root or REPO_ROOT, raw=data)
