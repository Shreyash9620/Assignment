"""Input/output and filesystem utilities for analytics artifacts."""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import pandas as pd


def ensure_dir(path: str | Path) -> Path:
    """Create directory if needed and return Path object."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_dataframe(df: pd.DataFrame, path: str | Path, index: bool = False) -> None:
    """Persist dataframe to CSV with UTF-8 encoding."""
    out = Path(path)
    ensure_dir(out.parent)
    df.to_csv(out, index=index, encoding="utf-8")


def save_json(data: Any, path: str | Path) -> None:
    """Persist JSON-serializable object to disk."""
    out = Path(path)
    ensure_dir(out.parent)
    if is_dataclass(data):
        payload = asdict(data)
    else:
        payload = data
    with out.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=True, default=str)

