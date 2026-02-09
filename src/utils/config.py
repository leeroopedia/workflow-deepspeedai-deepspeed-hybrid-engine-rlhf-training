"""Configuration loading and merging utilities.

Supports YAML config files with hierarchical overrides:
experiment configs override defaults, and CLI arguments override both.
"""

from pathlib import Path
from typing import Any, Dict, Optional

import yaml


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge override dict into base dict.

    Args:
        base: Base configuration dictionary.
        override: Override values to apply on top of base.

    Returns:
        Merged dictionary with override values taking precedence.
    """
    merged = base.copy()
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(
    config_path: str,
    experiment_path: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Load a YAML config file with optional experiment overrides.

    Args:
        config_path: Path to the base configuration YAML file.
        experiment_path: Optional path to an experiment config that overrides base values.
        overrides: Optional dictionary of additional overrides (e.g., from CLI args).

    Returns:
        Fully merged configuration dictionary.

    Raises:
        FileNotFoundError: If config_path does not exist.

    Example:
        >>> config = load_config("config/default.yaml", experiment_path="config/experiments/opt350m_debug.yaml")
        >>> print(config["model"]["name_or_path"])
        'facebook/opt-350m'
    """
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_file) as f:
        config = yaml.safe_load(f)

    if experiment_path is not None:
        exp_file = Path(experiment_path)
        if not exp_file.exists():
            raise FileNotFoundError(f"Experiment config not found: {experiment_path}")
        with open(exp_file) as f:
            experiment_config = yaml.safe_load(f)
        config = _deep_merge(config, experiment_config)

    if overrides:
        config = _deep_merge(config, overrides)

    return config
