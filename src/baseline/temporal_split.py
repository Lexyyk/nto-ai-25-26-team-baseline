"""
Temporal splitting utilities for time-series data.
"""

import pandas as pd
from . import constants


def temporal_split_by_date(
    df: pd.DataFrame, split_date: pd.Timestamp, timestamp_col: str = constants.COL_TIMESTAMP
) -> tuple[pd.Series, pd.Series]:
    """Splits DataFrame into train and validation sets based on absolute date threshold."""
    if timestamp_col not in df.columns:
        raise ValueError(
            f"Timestamp column '{timestamp_col}' not found in DataFrame. Available columns: {df.columns.tolist()}"
        )

    # Ensure timestamp is datetime type
    if not pd.api.types.is_datetime64_any_dtype(df[timestamp_col]):
        df = df.copy()
        df[timestamp_col] = pd.to_datetime(df[timestamp_col])

    # Split based on date threshold
    train_mask = df[timestamp_col] <= split_date
    val_mask = df[timestamp_col] > split_date

    return train_mask, val_mask


def get_split_date_from_ratio(
    df: pd.DataFrame, ratio: float, timestamp_col: str = constants.COL_TIMESTAMP
) -> pd.Timestamp:
    """Calculates split date based on ratio of data points."""
    if not 0 < ratio < 1:
        raise ValueError(f"Ratio must be between 0 and 1, got {ratio}")

    if timestamp_col not in df.columns:
        raise ValueError(f"Timestamp column '{timestamp_col}' not found in DataFrame.")

    # Ensure timestamp is datetime type
    if not pd.api.types.is_datetime64_any_dtype(df[timestamp_col]):
        df = df.copy()
        df[timestamp_col] = pd.to_datetime(df[timestamp_col])

    # Calculate threshold based on ratio
    sorted_timestamps = df[timestamp_col].sort_values()
    threshold_index = int(len(sorted_timestamps) * ratio)

    return sorted_timestamps.iloc[threshold_index]


def temporal_train_val_split(
    df: pd.DataFrame, train_ratio: float = 0.8, timestamp_col: str = constants.COL_TIMESTAMP
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Splits DataFrame into train and validation DataFrames based on time ratio."""
    # Get split date
    split_date = get_split_date_from_ratio(df, train_ratio, timestamp_col)
    print(f"Temporal split date: {split_date}")

    # Get masks
    train_mask, val_mask = temporal_split_by_date(df, split_date, timestamp_col)

    # Return DataFrames
    return df[train_mask].copy(), df[val_mask].copy()
