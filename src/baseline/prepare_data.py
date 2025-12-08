"""
Data preparation script - loads and processes raw data.
"""

import pandas as pd

from . import config, constants
from .data_processing import load_and_merge_data
from .features import create_features


def prepare_data() -> None:
    """Load and prepare data for training."""
    print("=" * 70)
    print("DATA PREPARATION")
    print("=" * 70)

    # Load and merge all data
    print("\nLoading and merging data...")
    train_df, user_data_df, book_data_df, book_genres_df, descriptions_df = load_and_merge_data()

    print(f"Train data shape: {train_df.shape}")
    print(f"Users: {len(user_data_df)}")
    print(f"Books: {len(book_data_df)}")

    # Mark source
    train_df[constants.COL_SOURCE] = constants.VAL_SOURCE_TRAIN

    # Create basic features (metadata only, complex features in training)
    print("\nCreating basic features...")
    train_df = create_features(train_df)

    # Save processed data
    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    output_path = config.PROCESSED_DATA_DIR / constants.PROCESSED_DATA_FILENAME

    print(f"\nSaving processed data to {output_path}...")
    train_df.to_parquet(output_path, index=False, engine="pyarrow")

    print(f"✅ Saved {len(train_df):,} rows")
    print("\n" + "=" * 70)
    print("DATA PREPARATION COMPLETED!")
    print("=" * 70)


if __name__ == "__main__":
    prepare_data()
