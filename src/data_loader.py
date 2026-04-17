"""
Data Loader
============
Handles ingestion and initial profiling of the airline reviews dataset.
Provides raw-data summaries used in Section 3 (pre-cleaning comparison).
"""

import pandas as pd

from src.config import DATA_DIR, RAW_DATA_FILENAME, TARGET_COLUMN
from src.utils import get_logger, print_section_header

logger = get_logger(__name__)


def load_dataset(filename: str = RAW_DATA_FILENAME) -> pd.DataFrame:
    """
    Load the airline reviews CSV and perform minimal type coercion.

    Returns
    -------
    pd.DataFrame – raw, uncleaned dataset.
    """
    filepath = DATA_DIR / filename
    if not filepath.exists():
        raise FileNotFoundError(
            f"Dataset not found at {filepath}. "
            "Place the CSV in the 'data/' directory."
        )

    df = pd.read_csv(filepath)
    logger.info("Loaded %d rows and %d columns from %s", len(df), len(df.columns), filename)
    return df


def initial_profile(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate an initial data-quality profile: types, missing counts,
    unique values, and sample entries.

    Returns
    -------
    pd.DataFrame – profile summary indexed by column name.
    """
    print_section_header("Initial Data Profile")

    profile = pd.DataFrame({
        "dtype": df.dtypes,
        "non_null_count": df.count(),
        "null_count": df.isnull().sum(),
        "null_pct": (df.isnull().sum() / len(df) * 100).round(2),
        "n_unique": df.nunique(),
        "sample_value": df.iloc[0] if len(df) > 0 else None,
    })
    print(profile.to_string())
    print(f"\nDataset shape: {df.shape}")
    print(f"Target variable ('{TARGET_COLUMN}') distribution:")
    if TARGET_COLUMN in df.columns:
        print(df[TARGET_COLUMN].value_counts(dropna=False))
    return profile
