"""
Prediction script for test data using trained CatBoost model.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from catboost import CatBoostClassifier

from . import config, constants
from .data_processing import load_and_merge_data
from .features import (
    load_tags_dictionary,
    create_features_full,
    handle_missing_values
)


def load_targets_and_candidates() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load target users and candidate books."""
    targets_path = config.RAW_DATA_DIR / constants.TARGETS_FILENAME
    candidates_path = config.RAW_DATA_DIR / constants.CANDIDATES_FILENAME

    if not targets_path.exists():
        raise FileNotFoundError(f"Targets file not found: {targets_path}")
    if not candidates_path.exists():
        raise FileNotFoundError(f"Candidates file not found: {candidates_path}")

    targets_df = pd.read_csv(targets_path)
    candidates_df = pd.read_csv(candidates_path)

    print(f"Candidates columns: {candidates_df.columns.tolist()}")

    return targets_df, candidates_df


def expand_candidates(targets_df: pd.DataFrame, 
                     candidates_df: pd.DataFrame) -> pd.DataFrame:
    """Create all user-book pairs for prediction."""
    # The column name in candidates.csv is 'book_id_list'
    candidates_df['candidate_books'] = candidates_df['book_id_list'].apply(
        lambda x: [int(b) for b in str(x).split(',') if b.strip()]
    )

    # Expand to individual pairs
    pairs = []
    for _, row in candidates_df.iterrows():
        user_id = row[constants.COL_USER_ID]
        for book_id in row['candidate_books']:
            pairs.append({
                constants.COL_USER_ID: user_id,
                constants.COL_BOOK_ID: book_id
            })

    return pd.DataFrame(pairs)


def predict() -> None:
    """Generate predictions for test data."""
    print("=" * 70)
    print("УЛУЧШЕННЫЙ PREDICTION PIPELINE (CatBoost + BERT + SVD)")
    print("=" * 70)

    # Load targets and candidates
    print("\nLoading targets and candidates...")
    targets_df, candidates_df = load_targets_and_candidates()
    print(f"Targets: {len(targets_df):,} users")
    print(f"Candidates: {len(candidates_df):,} users")

    # Expand candidates to user-book pairs
    print("\nExpanding candidates...")
    test_pairs = expand_candidates(targets_df, candidates_df)
    print(f"Total candidate pairs: {len(test_pairs):,}")

    # Load processed training data for reference
    processed_path = config.PROCESSED_DATA_DIR / constants.PROCESSED_DATA_FILENAME
    if not processed_path.exists():
        raise FileNotFoundError(
            f"Processed data not found at {processed_path}. "
            "Run 'poetry run python -m src.baseline.prepare_data' first."
        )

    print(f"\nLoading processed data from {processed_path}...")
    featured_df = pd.read_parquet(processed_path, engine="pyarrow")
    train_data = featured_df[featured_df[constants.COL_SOURCE] == constants.VAL_SOURCE_TRAIN].copy()
    print(f"Training data: {len(train_data):,} rows")

    # Load additional data
    print("\nLoading metadata...")
    _, _, _, book_genres_df, descriptions_df = load_and_merge_data()

    # Merge metadata with test pairs
    print("\nMerging metadata with candidates...")
    test_df = test_pairs.copy()

    # Add dummy columns for compatibility
    test_df[constants.COL_SOURCE] = constants.VAL_SOURCE_TEST
    test_df[constants.COL_TIMESTAMP] = pd.Timestamp.now()
    test_df[constants.COL_HAS_READ] = 0
    test_df[constants.COL_RATING] = 0

    # Load book tags
    print("\nLoading book tags...")
    book_tags_df = None
    tags_dict = load_tags_dictionary()
    if tags_dict:
        tags_cache_path = config.PROCESSED_DATA_DIR / constants.BOOK_TAGS_CACHE_FILENAME
        if tags_cache_path.exists():
            book_tags_df = pd.read_parquet(tags_cache_path)
            print(f"Loaded cached book tags: {len(book_tags_df):,} books")
        else:
            print("Warning: Book tags cache not found. Run prepare_data first.")

    # Load SVD embeddings
    print("\nLoading SVD embeddings...")
    user_svd_embeddings = None
    book_svd_embeddings = None
    if getattr(config, 'USE_SVD_FEATURES', True):
        svd_path = config.PROCESSED_DATA_DIR / constants.SVD_EMBEDDINGS_FILENAME
        if svd_path.exists():
            import joblib
            svd_data = joblib.load(svd_path)
            user_svd_embeddings = svd_data['user_embeddings']
            book_svd_embeddings = svd_data['book_embeddings']
            print(f"Loading cached SVD embeddings from {svd_path}")
        else:
            print("Warning: SVD embeddings not found. Run train first.")

    # Create features
    print("\nCreating features for candidates...")
    test_df = create_features_full(
        test_df, train_data, book_genres_df, descriptions_df,
        book_tags_df, user_svd_embeddings, book_svd_embeddings, bert_embeddings=None
    )

    # Handle missing values
    print("\nHandling missing values...")
    test_df = handle_missing_values(test_df, train_data)

    # Load feature list from training
    features_path = config.MODEL_DIR / "features_list.json"
    if not features_path.exists():
        raise FileNotFoundError(
            f"Feature list not found: {features_path}. "
            "Run train first to generate features_list.json"
        )

    with open(features_path, "r") as f:
        train_features = json.load(f)
    print(f"\nLoaded {len(train_features)} features from training")

    # Select only features that exist in test data
    available_features = [f for f in train_features if f in test_df.columns]
    missing_features = set(train_features) - set(available_features)

    if missing_features:
        print(f"Warning: {len(missing_features)} features missing in test data")
        # Add missing features with default values
        for feat in missing_features:
            test_df[feat] = 0

    # Ensure all training features are present
    test_features = [f for f in train_features if f in test_df.columns or f in missing_features]
    X_test = test_df[test_features]

    print(f"\nPrediction features: {len(test_features)}")

    # Load model
    model_path = config.MODEL_DIR / config.MODEL_FILENAME
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}. "
            "Run train first to generate the model."
        )

    print(f"\nLoading model from {model_path}...")
    model = CatBoostClassifier()
    model.load_model(str(model_path))

    # Generate predictions
    print("\nGenerating predictions...")
    test_proba = model.predict_proba(X_test)

    # For binary classification (2 classes: 0 and 1)
    # Use probability of class 1 as ranking score
    if test_proba.shape[1] == 2:
        # Binary classification: use probability of positive class
        ranking_scores = test_proba[:, 1]
    else:
        # Multi-class: should not happen, but handle it
        print(f"Warning: Unexpected number of classes: {test_proba.shape[1]}")
        ranking_scores = test_proba[:, 1]

    test_df[constants.COL_PREDICTION] = ranking_scores

    # Rank books for each user
    print("\nRanking books for each user...")
    results = []

    for user_id in test_df[constants.COL_USER_ID].unique():
        user_preds = test_df[test_df[constants.COL_USER_ID] == user_id].copy()

        # Sort by prediction score (descending)
        user_preds = user_preds.sort_values(
            constants.COL_PREDICTION, 
            ascending=False
        )

        # Take top 20 books
        top_books = user_preds.head(20)[constants.COL_BOOK_ID].tolist()

        # Format as comma-separated string
        books_str = ','.join(map(str, top_books))

        # IMPORTANT: Use COL_BOOK_ID_LIST for submission format
        results.append({
            constants.COL_USER_ID: user_id,
            constants.COL_BOOK_ID_LIST: books_str
        })

    # Create submission DataFrame
    submission_df = pd.DataFrame(results)

    # Ensure all target users are in submission
    all_target_users = set(targets_df[constants.COL_USER_ID])
    submitted_users = set(submission_df[constants.COL_USER_ID])
    missing_users = all_target_users - submitted_users

    if missing_users:
        print(f"Warning: {len(missing_users)} users have no predictions")
        # Add empty predictions for missing users
        for user_id in missing_users:
            submission_df = pd.concat([
                submission_df,
                pd.DataFrame([{
                    constants.COL_USER_ID: user_id,
                    constants.COL_BOOK_ID_LIST: ''
                }])
            ], ignore_index=True)

    # Sort by user_id
    submission_df = submission_df.sort_values(constants.COL_USER_ID).reset_index(drop=True)

    # Save submission
    config.SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    submission_path = config.SUBMISSION_DIR / constants.SUBMISSION_FILENAME
    submission_df.to_csv(submission_path, index=False)

    print(f"\n✅ Submission saved to {submission_path}")
    print(f"✅ Total users: {len(submission_df):,}")
    print(f"✅ Users with recommendations: {(submission_df[constants.COL_BOOK_ID_LIST] != '').sum():,}")

    # Show sample predictions
    print("\n" + "=" * 70)
    print("SAMPLE PREDICTIONS")
    print("=" * 70)
    for i, row in submission_df.head(5).iterrows():
        books = row[constants.COL_BOOK_ID_LIST]
        num_books = len(books.split(',')) if books else 0
        print(f"User {row[constants.COL_USER_ID]}: {num_books} books")
        if books:
            print(f"  Books: {books[:100]}..." if len(books) > 100 else f"  Books: {books}")

    print("\n" + "=" * 70)
    print("PREDICTION COMPLETED!")
    print("=" * 70)


if __name__ == "__main__":
    predict()
