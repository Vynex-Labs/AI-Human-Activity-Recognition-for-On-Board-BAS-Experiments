"""Configuration loading with environment overrides and validation.

Design rules (MASTER_PROMPT.md §16):
  * configuration-driven behavior — no hard-coded machine paths
  * no global state — every function takes an explicit repo root / paths
  * env override: SIH26174_<SECTION>_<KEY>, e.g. SIH26174_PATHS_DATA_ROOT
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

CONFIG_FILENAME = "config/config.yaml"
EXPERIMENT_FILENAME = "config/experiment.yaml"


class ConfigError(RuntimeError):
    """Raised when a configuration file is missing or invalid."""


def _coerce(raw: Any, val: str) -> Any:
    if isinstance(raw, bool):
        return val.lower() in ("1", "true", "yes", "on")
    if isinstance(raw, int):
        return int(val)
    if isinstance(raw, float):
        return float(val)
    if isinstance(raw, list):
        return [x.strip() for x in val.split(",") if x.strip()]
    return val


def _apply_env_overrides(node: dict[str, Any], prefix: str = "SIH26174") -> None:
    """Recursively apply SIH26174_<SECTION>_<KEY> overrides (dot-path joined
    with underscores, e.g. SIH26174_APP_GUI_PORT → app.gui.port)."""
    for key, value in node.items():
        if isinstance(value, dict):
            _apply_env_overrides(value, f"{prefix}_{key.upper()}")
        else:
            val = os.environ.get(f"{prefix}_{key.upper()}")
            if val is not None:
                node[key] = _coerce(value, val)


def _load_yaml(path: Path, what: str) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"{what} not found at {path}")
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ConfigError(f"{what} at {path} must be a mapping")
    return data


def _resolve(p: str | Path, root: Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (root / path)


@dataclass(frozen=True)
class Paths:
    repo_root: Path
    data_root: Path
    dataset_dir: Path
    runs_root: Path
    logs_dir: Path
    models_dir: Path
    recordings_dir: Path


@dataclass(frozen=True)
class AppConfig:
    paths: Paths
    raw: dict[str, Any] = field(repr=False, compare=False)

    def get(self, *keys: str, default: Any = None) -> Any:
        cur: Any = self.raw
        for k in keys:
            if not isinstance(cur, dict) or k not in cur:
                return default
            cur = cur[k]
        return cur


def load_config(repo_root: str | Path, config_file: str | Path | None = None) -> AppConfig:
    """Load global config + apply env overrides. Never raises for values it
    does not understand (forward-compat); validates structure."""
    root = Path(repo_root).resolve()
    path = Path(config_file) if config_file else root / CONFIG_FILENAME
    raw = _load_yaml(path, "global config")
    _apply_env_overrides(raw)

    for required in ("paths", "hardware", "dataset", "precision"):
        if required not in raw:
            raise ConfigError(f"global config missing section '{required}'")
    p = raw["paths"]
    for key in ("data_root", "runs_root", "logs_dir", "models_dir", "recordings_dir"):
        if key not in p:
            raise ConfigError(f"global config paths missing '{key}'")

    paths = Paths(
        repo_root=root,
        data_root=_resolve(p["data_root"], root),
        dataset_dir=_resolve(p.get("dataset_dir", "data/dataset"), root),
        runs_root=_resolve(p["runs_root"], root),
        logs_dir=_resolve(p["logs_dir"], root),
        models_dir=_resolve(p["models_dir"], root),
        recordings_dir=_resolve(p["recordings_dir"], root),
    )
    return AppConfig(paths=paths, raw=raw)
