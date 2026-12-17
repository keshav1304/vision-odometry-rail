"""Resolve project paths from configs/paths.yaml, with env-var overrides (RAILVO_<KEY>)."""

import os
from functools import cache
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


@cache
def _config() -> dict[str, str]:
    with open(REPO_ROOT / "configs" / "paths.yaml") as f:
        return yaml.safe_load(f)


def get_path(key: str) -> Path:
    """Return the path for `key` (e.g. "railbench"), honoring RAILVO_<KEY> if set."""
    value = os.environ.get(f"RAILVO_{key.upper()}") or _config()[key]
    path = Path(value).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path
