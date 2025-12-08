"""
Enhanced inference script with LambdaRank ranking.
"""
import numpy as np
import lightgbm as lgb
import pandas as pd

from . import config, constants
from .data_processing import expand_candidates, load_and_merge_data
from .features import add_aggregate_features, handle_missing_values


def predict() -> None:
    """Generates ranked predictions using trained LambdaRank model."""
    
    print("\n" + "="*70)
    print("ENHANCED PREDICTION PIPELINE")
    print("="*70 + "\n")

    # Load targets and candidates
    print("Loading targets and candidates...")
    targets_df = pd.read_csv(
        config.RAW_DATA_DIR / constants.TARGETS_FILENAME,
        dtype={constants.COL_USER_ID: "int32"},
    )
    candidates_df = pd.read_csv(
        config.RAW_DATA_DIR / constants.CANDIDATES_FILENAME,
        dtype={constants.COL_USER_ID: "int32"},
    )
    print(f"✓ Targets: {len(targets_df):,} users")
    print(f"✓ Candidates: {len(candidates_df):,} users")

    # Expand candidates
    print("\nExpanding candidates...")
    candidates_pairs_df = expand_candidates(candidates_df)
    print(f"✓ Total candidate pairs: {len(candidates_pairs_df):,}")

    # Load prepared data for features
    processed_path = config.PROCESSED_DATA_DIR / constants.PROCESSED_DATA_FILENAME
    if not processed_path.exists():
        raise FileNotFoundError(
            f"Processed data not found at {processed_path}. "
            "Please run prepare_data first."
        )

    print(f"\nLoading prepared data from {processed_path}...")
    featured_df = pd.read_parquet(processed_path, engine="pyarrow")
    train_df = featured_df[featured_df[constants.COL_SOURCE] == constants.VAL_SOURCE_TRAIN].copy()

    # Load metadata
    print("Loading metadata...")
    user_data_df = pd.read_csv(config.RAW_DATA_DIR / constants.USER_DATA_FILENAME)
    book_data_df = pd.read_csv(config.RAW_DATA_DIR / constants.BOOK_DATA_FILENAME)
    book_data_df = book_data_df.drop_duplicates(subset=[constants.COL_BOOK_ID])

    # Merge metadata with candidates
    print("Merging metadata with candidates...")
    candidates_with_meta = candidates_pairs_df.merge(user_data_df, on=constants.COL_USER_ID, how="left")
    candidates_with_meta = candidates_with_meta.merge(book_data_df, on=constants.COL_BOOK_ID, how="left")

    # Get all features from prepared data (match by book_id)
    # Extract all feature columns (excluding metadata that will be merged separately)
    metadata_cols = [
        constants.COL_USER_ID, constants.COL_BOOK_ID, constants.COL_SOURCE,
        constants.COL_TIMESTAMP, constants.COL_HAS_READ, constants.COL_TARGET,
        constants.COL_PREDICTION, constants.COL_GENDER, constants.COL_AGE,
        constants.COL_AUTHOR_ID, constants.COL_PUBLICATION_YEAR,
        constants.COL_LANGUAGE, constants.COL_PUBLISHER, constants.COL_AVG_RATING,
        constants.COL_RELEVANCE
    ]
    
    feature_cols = [col for col in featured_df.columns if col not in metadata_cols]
    
    # Get unique book features
    book_features_df = featured_df[[constants.COL_BOOK_ID] + feature_cols].drop_duplicates(
        subset=[constants.COL_BOOK_ID]
    )
    
    # Merge book features
    cols_to_drop = [col for col in feature_cols if col in candidates_with_meta.columns]
    if cols_to_drop:
        candidates_with_meta = candidates_with_meta.drop(columns=cols_to_drop)
    
    candidates_with_meta = candidates_with_meta.merge(
        book_features_df, on=constants.COL_BOOK_ID, how="left"
    )

    # Compute aggregates on ALL train data
    print("\nComputing aggregate features on all train data...")
    candidates_with_agg = add_aggregate_features(candidates_with_meta.copy(), train_df)

    # Handle missing values
    print("Handling missing values...")
    candidates_final = handle_missing_values(candidates_with_agg, train_df)

    # Load feature list from training
    import json
    features_path = config.MODEL_DIR / "features_list.json"
    
    if features_path.exists():
        print("Loading feature list from training...")
        with open(features_path, "r") as f:
            features = json.load(f)
        print(f"✓ Loaded {len(features)} features")
    else:
        raise FileNotFoundError(f"Feature list not found at {features_path}")

    # Ensure all features exist
    missing_features = [f for f in features if f not in candidates_final.columns]
    if missing_features:
        print(f"⚠ Adding {len(missing_features)} missing features with defaults")
        for feat in missing_features:
            candidates_final[feat] = 0

    # Convert categoricals to match training
    for col in features:
        if col in featured_df.columns and featured_df[col].dtype.name == "category":
            train_categories = list(featured_df[col].cat.categories)
            if col in candidates_final.columns:
                candidates_final[col] = candidates_final[col].astype(str)
                valid_mask = candidates_final[col].isin([str(cat) for cat in train_categories])
                if not valid_mask.all():
                    candidates_final.loc[~valid_mask, col] = str(train_categories[0]) if train_categories else "0"
                candidates_final[col] = pd.Categorical(
                    candidates_final[col], categories=[str(c) for c in train_categories], ordered=False
                )

    # Prepare feature matrix
    X_test = candidates_final[features]
    print(f"\n✓ Prediction features: {len(features)}")
    print(f"  Data shape: {X_test.shape}")

    # Load trained model
    model_path = config.MODEL_DIR / config.MODEL_FILENAME
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}")

    print(f"\nLoading model from {model_path}...")
    model = lgb.Booster(model_file=str(model_path))

    # Generate predictions
    print("Generating predictions...")
    test_preds = model.predict(X_test)
    
    candidates_final['prediction'] = test_preds

    # Rank candidates for each user
    print("\nRanking candidates for each user...")
    submission_rows = []
    
    for user_id in targets_df[constants.COL_USER_ID]:
        user_candidates = candidates_final[candidates_final[constants.COL_USER_ID] == user_id].copy()
        
        if len(user_candidates) == 0:
            book_id_list = ""
        else:
            # Sort by prediction (descending)
            user_candidates = user_candidates.sort_values('prediction', ascending=False)
            
            # Select top-K
            k = min(constants.MAX_RANKING_LENGTH, len(user_candidates))
            top_books = user_candidates.head(k)
            
            book_id_list = ",".join([str(int(book_id)) for book_id in top_books[constants.COL_BOOK_ID]])
        
        submission_rows.append({
            constants.COL_USER_ID: user_id,
            constants.COL_BOOK_ID_LIST: book_id_list
        })

    # Create submission
    submission_df = pd.DataFrame(submission_rows)
    config.SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    submission_path = config.SUBMISSION_DIR / constants.SUBMISSION_FILENAME

    submission_df.to_csv(submission_path, index=False)
    
    print("\n" + "="*70)
    print(f"✅ SUBMISSION CREATED: {submission_path}")
    print("="*70)
    print(f"  Users: {len(submission_df)}")
    print(f"  Users with recommendations: {(submission_df[constants.COL_BOOK_ID_LIST] != '').sum()}")
    print(f"  File size: {submission_path.stat().st_size / 1024:.1f} KB")
    print("="*70 + "\n")


if __name__ == "__main__":
    predict()
