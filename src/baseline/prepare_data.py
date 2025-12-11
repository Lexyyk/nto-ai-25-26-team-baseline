"""
Data preparation script that processes raw data and saves it to processed directory.

This script loads raw data, performs feature engineering (without aggregates),
and saves the processed data to data/processed/ for use in training and prediction.
"""

import pandas as pd

from . import config, constants
from .data_processing import load_and_merge_data, add_negative_samples
from .features import create_features

# Добавить в prepare_data.py после импортов
from .sequence_features import SequenceFeatureExtractor

def prepare_data() -> None:
    """Processes raw data and saves prepared features to processed directory."""
    print("=" * 60)
    print("Data Preparation Pipeline")
    print("=" * 60)
    
    # Load and merge raw data
    merged_df, targets_df, candidates_df, book_genres_df, descriptions_df = load_and_merge_data()

    # Add negative samples if enabled
    if config.ENABLE_NEGATIVE_SAMPLING:
        # Load book data for negative sampling
        book_data_df = pd.read_csv(config.RAW_DATA_DIR / constants.BOOK_DATA_FILENAME)
        merged_df = add_negative_samples(
            merged_df,
            book_data_df,
            negative_ratio=config.NEGATIVE_SAMPLING_RATIO,
            random_state=config.RANDOM_STATE
        )

    # Apply feature engineering WITHOUT aggregates
    featured_df = create_features(
        merged_df,
        book_genres_df,
        descriptions_df,
        include_aggregates=False,
        include_bert=True  # Включили BERT для продакшена
    )
    
    # Если включены sequence features, добавляем их
    if config.ENABLE_SEQUENCE_FEATURES:
        print("\nAdding sequence features...")
        # Создаем экстрактор и обучаем на train данных
        train_df = featured_df[featured_df[constants.COL_SOURCE] == constants.VAL_SOURCE_TRAIN].copy()
        seq_extractor = SequenceFeatureExtractor(max_sequence_length=config.MAX_SEQUENCE_LENGTH)
        seq_extractor.fit(train_df)
        
        # Добавляем признаки ко всем данным
        featured_df = seq_extractor.get_all_sequence_features(featured_df)
    
    # Ensure processed directory exists
    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    # Define the output path
    processed_path = config.PROCESSED_DATA_DIR / constants.PROCESSED_DATA_FILENAME
    
    # Save processed data as parquet for efficiency
    print(f"\nSaving processed data to {processed_path}...")
    
    # Оптимизация типов данных для экономии памяти
    for col in featured_df.select_dtypes(include=['int64']).columns:
        featured_df[col] = featured_df[col].astype('int32')
    
    for col in featured_df.select_dtypes(include=['float64']).columns:
        featured_df[col] = featured_df[col].astype('float32')
    
    featured_df.to_parquet(processed_path, index=False, engine="pyarrow", compression="snappy")
    print("Processed data saved successfully!")
    
    # Print statistics
    train_rows = len(featured_df[featured_df[constants.COL_SOURCE] == constants.VAL_SOURCE_TRAIN])
    total_features = len(featured_df.columns)
    
    print("\nData preparation complete!")
    print(f"  - Train rows: {train_rows:,}")
    print(f"  - Total features: {total_features}")
    print(f"  - Memory usage: {featured_df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
    print(f"  - Output file: {processed_path}")

if __name__ == "__main__":
    prepare_data()

