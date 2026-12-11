"""Configs and paths.

Every run of an analysis is one TOML file in ``configs/<analysis>/``. Recordings are named relative to the data
root, which comes from (first match wins) the ``EPHYS_DATA_ROOT`` environment variable, ``paths.local.toml`` or
``paths.toml`` at the project root. The DataAnalyzer repository (loader, detectors, CSD, latency) is found the same
way (``DATAANALYZER``, ``dataanalyzer = ...``) and put on ``sys.path`` if it is not installed.
"""
from __future__ import annotations

import os
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # the project folder
CONFIGS = ROOT / "configs"
OUTPUT = Path(os.environ.get("EPHYS_OUTPUT") or ROOT / "output")     # $EPHYS_OUTPUT moves every result elsewhere


def _paths() -> dict:
    out = {}
    for name in ("paths.toml", "paths.local.toml"):
        p = ROOT / name
        if p.exists():
            out.update(tomllib.loads(p.read_text()))
    return out


def data_root() -> Path:
    env = os.environ.get("EPHYS_DATA_ROOT")
    return Path(env or _paths()["data_root"]).expanduser()


def data(rel: str | Path) -> Path:
    """A recording or folder named relative to the data root (an absolute path is kept as it is)."""
    rel = Path(rel)
    return rel if rel.is_absolute() else data_root() / rel


def ensure_dataanalyzer() -> None:
    """Make ``import dataanalyzer`` work: installed, or the repository named in paths.toml / $DATAANALYZER."""
    try:
        import dataanalyzer  # noqa: F401
        return
    except ImportError:
        pass
    where = os.environ.get("DATAANALYZER") or _paths().get("dataanalyzer")
    if not where:
        raise ImportError("dataanalyzer not found: set 'dataanalyzer' in paths.toml or $DATAANALYZER")
    repo = Path(where).expanduser()
    if not repo.is_absolute():
        repo = (ROOT / repo).resolve()
    if not (repo / "dataanalyzer" / "__init__.py").exists():
        raise ImportError(f"no dataanalyzer package in {repo} (paths.toml: dataanalyzer)")
    sys.path.insert(0, str(repo))


def load(path: str | Path) -> dict:
    """A run config, with ``_name`` (file stem), ``_analysis`` (its folder in configs/) and ``_path``."""
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = CONFIGS / path
    cfg = tomllib.loads(path.read_text())
    cfg["_path"] = path.resolve()
    cfg["_name"] = path.stem
    cfg["_analysis"] = cfg.get("analysis") or path.parent.name
    return cfg


def output_dir(cfg: dict) -> Path:
    out = OUTPUT / cfg["_analysis"] / cfg["_name"]
    out.mkdir(parents=True, exist_ok=True)
    return out


def configs_of(analysis: str) -> list[Path]:
    return sorted((CONFIGS / analysis).glob("*.toml"))
