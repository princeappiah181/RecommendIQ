"""Unit tests for configuration utilities."""

import pytest

from src.utils.config import (
    PROJECT_ROOT,
    load_config,
    resolve_path,
)


def test_load_default_config():
    config = load_config()

    assert config["project"]["name"] == "RecommendIQ"
    assert config["dataset"]["name"] == "MovieLens 32M"


def test_processing_configuration():
    config = load_config()

    assert config["processing"]["threads"] == 2
    assert config["processing"]["memory_limit"] == "3GB"


def test_missing_config_file(tmp_path):
    missing_file = tmp_path / "missing.yaml"

    with pytest.raises(FileNotFoundError):
        load_config(missing_file)


def test_invalid_config(tmp_path):
    config_file = tmp_path / "invalid.yaml"
    config_file.write_text("invalid_configuration")

    with pytest.raises(ValueError):
        load_config(config_file)


def test_missing_sections(tmp_path):
    config_file = tmp_path / "incomplete.yaml"
    config_file.write_text("project:\n  name: Test")

    with pytest.raises(ValueError):
        load_config(config_file)


def test_resolve_relative_path():
    path = resolve_path("data/raw")

    assert path == PROJECT_ROOT / "data" / "raw"


def test_resolve_absolute_path(tmp_path):
    assert resolve_path(tmp_path) == tmp_path
