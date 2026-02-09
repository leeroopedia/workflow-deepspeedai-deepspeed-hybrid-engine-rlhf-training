"""Tests for configuration loading and merging."""

import tempfile
from pathlib import Path

import pytest
import yaml

from src.utils.config import load_config


@pytest.fixture
def base_config_file(tmp_path: Path) -> str:
    config = {
        "model": {"name_or_path": "facebook/opt-350m", "max_length": 512},
        "sft": {"num_epochs": 3, "learning_rate": 5e-5},
        "seed": 42,
    }
    path = tmp_path / "base.yaml"
    path.write_text(yaml.dump(config))
    return str(path)


@pytest.fixture
def experiment_config_file(tmp_path: Path) -> str:
    config = {
        "model": {"name_or_path": "facebook/opt-125m"},
        "sft": {"num_epochs": 1},
    }
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.dump(config))
    return str(path)


def test_load_base_config(base_config_file: str) -> None:
    config = load_config(base_config_file)
    assert config["model"]["name_or_path"] == "facebook/opt-350m"
    assert config["model"]["max_length"] == 512
    assert config["seed"] == 42


def test_experiment_overrides(base_config_file: str, experiment_config_file: str) -> None:
    config = load_config(base_config_file, experiment_path=experiment_config_file)
    assert config["model"]["name_or_path"] == "facebook/opt-125m"
    assert config["model"]["max_length"] == 512  # Not overridden
    assert config["sft"]["num_epochs"] == 1


def test_cli_overrides(base_config_file: str) -> None:
    config = load_config(base_config_file, overrides={"seed": 123})
    assert config["seed"] == 123


def test_missing_config_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_config("/nonexistent/config.yaml")
