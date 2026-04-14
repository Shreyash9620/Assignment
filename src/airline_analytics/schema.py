"""Schema inference helpers for messy airline review column names."""

from __future__ import annotations

import re
from typing import Dict, Iterable, List

import pandas as pd


def normalize_col(col: str) -> str:
    """Normalize arbitrary column names into snake_case ascii tokens."""
    return re.sub(r"[^a-z0-9]+", "_", col.strip().lower()).strip("_")


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with normalized column names."""
    out = df.copy()
    out.columns = [normalize_col(c) for c in out.columns]
    return out


def map_schema(df: pd.DataFrame, candidates: Dict[str, List[str]]) -> Dict[str, str]:
    """Map canonical feature names to present columns using candidate aliases."""
    observed = set(df.columns)
    mapping: Dict[str, str] = {}
    for canonical, aliases in candidates.items():
        normalized_aliases = [normalize_col(a) for a in aliases]
        matched = next((a for a in normalized_aliases if a in observed), None)
        if matched is not None:
            mapping[canonical] = matched
    return mapping


def require_columns(mapping: Dict[str, str], required_canonicals: Iterable[str]) -> None:
    """Validate required canonical columns exist in inferred mapping."""
    missing = [key for key in required_canonicals if key not in mapping]
    if missing:
        raise ValueError(
            "Missing required columns after schema mapping: "
            + ", ".join(sorted(missing))
        )
