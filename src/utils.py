"""
Shared Utility Functions
========================
Logging setup, figure-saving helpers, and table-export utilities
used across all analytics modules.
"""

import logging
import sys
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd

from src.config import FIGURE_DIR, FIGURE_DPI, FIGURE_FORMAT, TABLE_DIR


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a consistently configured logger for the given module name."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            "%(asctime)s | %(name)-28s | %(levelname)-7s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def save_figure(
    fig: plt.Figure,
    filename: str,
    subdir: Optional[str] = None,
    tight: bool = True,
) -> Path:
    """
    Persist a Matplotlib figure to disk and close it.

    Parameters
    ----------
    fig : plt.Figure
    filename : str  – stem only; extension appended automatically.
    subdir : str | None – optional subfolder under FIGURE_DIR.
    tight : bool – apply tight_layout before saving.

    Returns
    -------
    Path to the saved file.
    """
    target_dir = FIGURE_DIR / subdir if subdir else FIGURE_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    filepath = target_dir / f"{filename}.{FIGURE_FORMAT}"
    if tight:
        fig.tight_layout()
    fig.savefig(filepath, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return filepath


def save_table(
    df: pd.DataFrame,
    filename: str,
    subdir: Optional[str] = None,
) -> Path:
    """
    Export a DataFrame as both CSV and styled HTML for report embedding.

    Returns
    -------
    Path to the CSV file.
    """
    target_dir = TABLE_DIR / subdir if subdir else TABLE_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    csv_path = target_dir / f"{filename}.csv"
    df.to_csv(csv_path, index=True)
    return csv_path


def print_section_header(title: str) -> None:
    """Print a clear visual separator for console output."""
    width = 70
    print("\n" + "=" * width)
    print(f"  {title.upper()}")
    print("=" * width + "\n")
