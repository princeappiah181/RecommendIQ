"""Configuration utilities for RecommendIQ."""

from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "data.yaml"


def load_config(
    config_path: str | Path = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Load a YAML configuration file."""

    path = Path(config_path)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Configuration must contain a YAML mapping.")

    required_sections = {
        "project",
        "dataset",
        "paths",
        "files",
        "processing",
        "validation",
        "targets",
    }

    missing_sections = required_sections - config.keys()

    if missing_sections:
        raise ValueError(f"Missing configuration sections: {sorted(missing_sections)}")

    return config


def resolve_path(path: str | Path) -> Path:
    """Resolve a path relative to the project root."""

    path = Path(path)

    if path.is_absolute():
        return path

    return PROJECT_ROOT / path
