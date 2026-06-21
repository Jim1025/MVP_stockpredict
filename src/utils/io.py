"""Config + path helpers."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


@dataclass
class Pair:
    tw: str
    adr: str
    name: str


def load_pairs(tickers_yaml_path: str | Path) -> list[Pair]:
    raw = load_yaml(tickers_yaml_path)
    return [Pair(**p) for p in raw["pairs"]]


def project_root() -> Path:
    # this file lives at <root>/src/utils/io.py
    return Path(__file__).resolve().parents[2]


def resolve(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (project_root() / p)


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
