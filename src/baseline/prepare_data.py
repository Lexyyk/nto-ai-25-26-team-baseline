"""
Enhanced data preparation with book clustering and user profiling.
"""
from . import config, constants
from .data_processing import load_and_merge_data
from .features import create_features

def prepare_data() -> None:
    """Processes raw data with advanced clustering and profiling.
    
    Enhanced pipeline:
    1. Loads raw data
    2. Creates BERT embeddings for all book descriptions
    3. Performs book clustering (content-based)
    4. Generates genre-based features
    5. Creates user cluster profiles
    6. Applies full feature engineering
    7. Saves processed data
    """
    print("=" * 70)
    print("ENHANCED Data Preparation Pipeline with Clustering")
    print("=" * 70)

    # Load and merge raw data
    merged_df, targets_df, candidates_df, book_genres_df, descriptions_df = load_and_merge_data()

    # Apply ENHANCED feature engineering with clustering
    # Enable BERT for clustering (critical for content-based segmentation)
    # Enable aggregates=False initially (will be added during training)
    featured_df = create_features(
        merged_df, 
        book_genres_df, 
        descriptions_df, 
        include_aggregates=False,
        include_bert=True,  # ENABLED for clustering
        include_clustering=True  # NEW: Enable book clustering
    )

    # Ensure processed directory exists
    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Save processed data
    processed_path = config.PROCESSED_DATA_DIR / constants.PROCESSED_DATA_FILENAME
    print(f"\nSaving processed data to {processed_path}...")
    featured_df.to_parquet(processed_path, index=False, engine="pyarrow", compression="snappy")
    print("✅ Processed data saved successfully!")

    # Print statistics
    train_rows = len(featured_df[featured_df[constants.COL_SOURCE] == constants.VAL_SOURCE_TRAIN])
    total_features = len(featured_df.columns)
    
    # Check if clustering features exist
    cluster_features = [col for col in featured_df.columns if 'cluster' in col.lower()]
    
    print("\n" + "=" * 70)
    print("Data Preparation Summary")
    print("=" * 70)
    print(f"✓ Train rows: {train_rows:,}")
    print(f"✓ Total features: {total_features}")
    print(f"✓ Clustering features: {len(cluster_features)}")
    print(f"✓ Output file: {processed_path}")
    print(f"✓ File size: {processed_path.stat().st_size / 1024 / 1024:.1f} MB")
    print("=" * 70)

if __name__ == "__main__":
    prepare_data()
