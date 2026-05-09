"""General utilities for configuration and small shared helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict


def load_config(path: str | Path = "configs/default.yaml") -> Dict[str, Any]:
    """Load a YAML configuration file."""
    config_path = Path(path)
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("PyYAML is required to load YAML config files.") from exc

    with config_path.open("r", encoding="utf-8") as config_file:
        data = yaml.safe_load(config_file) or {}
    return data


def get_nested(config: Dict[str, Any], dotted_key: str, default: Any = None) -> Any:
    """Read a nested value from a config dict using a dotted key."""
    current: Any = config
    for part in dotted_key.split("."):
        if not isinstance(current, dict) or part not in current:
            return default
        current = current[part]
    return current
