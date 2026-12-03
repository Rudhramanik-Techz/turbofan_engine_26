"""Load YAML config and resolve paths against the project root."""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(name: str = "pipeline.yaml") -> dict:
    with open(ROOT / "config" / name, encoding="utf-8") as f:
        return yaml.safe_load(f)


def path(cfg: dict, key: str) -> Path:
    """Absolute path for an entry under cfg['paths']."""
    return ROOT / cfg["paths"][key]
