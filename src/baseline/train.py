"""
Training script with CatBoost and enhanced features.
"""

import json
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from . import config, constants
from .data_processing import load_and_merge_data
from .features import (
    load_tags_dictionary,
    compute_book_tags,
    create_bert_embeddings,
    create_svd_features,
    create_features_full,
    handle_missing_values
)
from .temporal_split import temporal_train_val_split


def compute_ndcg_at_k(y_true: np.ndarray, y_pred: np.ndarray, 
                      user_ids: np.ndarray, k: int = 20) -> float:
    """Compute NDCG@K for ranking evaluation."""
    unique_users = np.unique(user_ids)
    ndcg_scores = []

    for user_id in unique_users:
        mask = user_ids == user_id
        if mask.sum() < 2:
            continue

        user_true = y_true[mask]
        user_pred = y_pred[mask]

        # Sort by prediction and take top-k
        top_k_idx = np.argsort(user_pred)[::-1][:k]

        # Compute DCG
        dcg = 0.0
        for i, idx in enumerate(top_k_idx):
            rel = user_true[idx]
            dcg += (2**rel - 1) / np.log2(i + 2)

        # Compute IDCG
        sorted_true = np.sort(user_true)[::-1][:k]
        idcg = 0.0
        for i, rel in enumerate(sorted_true):
            idcg += (2**rel - 1) / np.log2(i + 2)

        if idcg > 0:
            ndcg_scores.append(dcg / idcg)

    return np.mean(ndcg_scores) if ndcg_scores else 0.0


def train() -> None:
    """Train the recommendation model with CatBoost."""
    print("=" * 70)
    print("УЛУЧШЕННЫЙ TRAINING PIPELINE (CatBoost + BERT + SVD)")
    print("=" * 70)

    # Load processed data
    processed_path = config.PROCESSED_DATA_DIR / constants.PROCESSED_DATA_FILENAME
    if not processed_path.exists():
        raise FileNotFoundError(
            f"Processed data not found at {processed_path}. "
            "Run 'poetry run python -m src.baseline.prepare_data' first."
        )

    print(f"\nLoading processed data from {processed_path}...")
    featured_df = pd.read_parquet(processed_path, engine="pyarrow")
    print(f"Loaded {len(featured_df):,} rows")

    # Get only training data
    train_data = featured_df[featured_df[constants.COL_SOURCE] == constants.VAL_SOURCE_TRAIN].copy()
    print(f"Training samples: {len(train_data):,}")

    # Load additional data
    print("\nLoading metadata...")
    _, _, _, book_genres_df, descriptions_df = load_and_merge_data()

    # Load tags dictionary and compute book tags
    print("\nLoading tags dictionary...")
    tags_dict = load_tags_dictionary()

    book_tags_df = None
    if tags_dict:
        tags_cache_path = config.PROCESSED_DATA_DIR / constants.BOOK_TAGS_CACHE_FILENAME
        if tags_cache_path.exists():
            print(f"Loading cached book tags from {tags_cache_path}")
            book_tags_df = pd.read_parquet(tags_cache_path)
        else:
            print("Computing book tags...")
            book_tags_df = compute_book_tags(descriptions_df, tags_dict)
            book_tags_df.to_parquet(tags_cache_path, index=False)
            print(f"Saved book tags cache to {tags_cache_path}")

    # Create BERT embeddings
    bert_embeddings = None
    if getattr(config, 'USE_BERT_EMBEDDINGS', False):
        print("\nCreating BERT embeddings...")
        bert_embeddings = create_bert_embeddings(descriptions_df)

    # Create SVD features
    user_svd_embeddings = None
    book_svd_embeddings = None
    if getattr(config, 'USE_SVD_FEATURES', True):
        print("\nCreating SVD collaborative features...")
        user_svd_embeddings, book_svd_embeddings = create_svd_features(train_data)

    # Temporal split
    print("\nPerforming temporal split...")
    train_df, val_df = temporal_train_val_split(
        train_data,
        timestamp_col=constants.COL_TIMESTAMP,
        train_ratio=config.TRAIN_RATIO
    )
    print(f"Train: {len(train_df):,}, Validation: {len(val_df):,}")

    # Create full features
    print("\nCreating features for train set...")
    train_df = create_features_full(
        train_df, train_df, book_genres_df, descriptions_df,
        book_tags_df, user_svd_embeddings, book_svd_embeddings, bert_embeddings
    )

    print("\nCreating features for validation set...")
    val_df = create_features_full(
        val_df, train_df, book_genres_df, descriptions_df,
        book_tags_df, user_svd_embeddings, book_svd_embeddings, bert_embeddings
    )

    # Handle missing values
    print("\nHandling missing values...")
    train_df = handle_missing_values(train_df, train_df)
    val_df = handle_missing_values(val_df, train_df)

    # Define target
    train_df[constants.COL_TARGET] = train_df[constants.COL_HAS_READ].astype(int)
    val_df[constants.COL_TARGET] = val_df[constants.COL_HAS_READ].astype(int)

    # Select features
    exclude_cols = {
        constants.COL_USER_ID, constants.COL_BOOK_ID, constants.COL_SOURCE,
        constants.COL_TIMESTAMP, constants.COL_HAS_READ, constants.COL_TARGET,
        constants.COL_PREDICTION, constants.COL_GENDER, constants.COL_AGE,
        constants.COL_AUTHOR_ID, constants.COL_PUBLICATION_YEAR,
        constants.COL_LANGUAGE, constants.COL_PUBLISHER, constants.COL_AVG_RATING,
        constants.COL_TITLE, constants.COL_AUTHOR_NAME, constants.COL_DESCRIPTION,
        constants.COL_RATING, 'tags'
    }

    features = [col for col in train_df.columns if col not in exclude_cols]
    print(f"\nUsing {len(features)} features")

    # Print feature groups
    bert_features = [f for f in features if f.startswith('bert_')]
    svd_features = [f for f in features if 'svd' in f.lower()]
    tag_features = [f for f in features if 'tag' in f.lower()]

    print(f"  - BERT features: {len(bert_features)}")
    print(f"  - SVD features: {len(svd_features)}")
    print(f"  - Tag features: {len(tag_features)}")

    # Prepare datasets
    X_train = train_df[features]
    y_train = train_df[constants.COL_TARGET]
    X_val = val_df[features]
    y_val = val_df[constants.COL_TARGET]

    # Convert categoricals for CatBoost
    cat_features = []
    for i, col in enumerate(features):
        if X_train[col].dtype == "object":
            X_train[col] = X_train[col].astype(str)
            X_val[col] = X_val[col].astype(str)
            cat_features.append(i)

    print(f"\nCategorical features: {len(cat_features)}")

    # Create CatBoost datasets
    train_pool = Pool(X_train, label=y_train, cat_features=cat_features)
    val_pool = Pool(X_val, label=y_val, cat_features=cat_features)

    # Train model
    print("\nTraining CatBoost model...")
    print(f"Task type: {config.CATBOOST_PARAMS.get('task_type', 'CPU')}")

    model = CatBoostClassifier(**config.CATBOOST_PARAMS)

    model.fit(
        train_pool,
        eval_set=val_pool,
        early_stopping_rounds=config.EARLY_STOPPING_ROUNDS,
        verbose=True
    )

    # Evaluate
    print("\n" + "=" * 70)
    print("EVALUATION")
    print("=" * 70)

    # Get predictions
    val_pred_proba = model.predict_proba(X_val)

    # For binary classification (2 classes: 0 and 1)
    # Use probability of class 1 as ranking score
    if val_pred_proba.shape[1] == 2:
        # Binary classification: use probability of positive class
        val_scores = val_pred_proba[:, 1]
    else:
        # Multi-class: should not happen, but handle it
        print(f"Warning: Unexpected number of classes: {val_pred_proba.shape[1]}")
        val_scores = val_pred_proba[:, 1]

    # NDCG@20
    ndcg = compute_ndcg_at_k(
        y_val.values, 
        val_scores, 
        val_df[constants.COL_USER_ID].values, 
        k=20
    )
    print(f"\n🎯 NDCG@20: {ndcg:.4f}")

    # Feature importance
    print("\nTop 30 Feature Importances:")
    feature_importance = model.get_feature_importance()
    importance_df = pd.DataFrame({
        'feature': features,
        'importance': feature_importance
    }).sort_values('importance', ascending=False)

    for i, row in importance_df.head(30).iterrows():
        marker = ""
        if 'bert' in row['feature']:
            marker = " [BERT]"
        elif 'svd' in row['feature']:
            marker = " [SVD]"
        elif 'tag' in row['feature']:
            marker = " [TAG]"
        print(f"  {row['feature']}: {row['importance']:.0f}{marker}")

    # Save model
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = config.MODEL_DIR / config.MODEL_FILENAME
    model.save_model(str(model_path))
    print(f"\n✅ Model saved to {model_path}")

    # Save feature list
    features_path = config.MODEL_DIR / "features_list.json"
    with open(features_path, "w") as f:
        json.dump(features, f)
    print(f"✅ Feature list saved to {features_path}")

    print("\n" + "=" * 70)
    print("TRAINING COMPLETED!")
    print("=" * 70)


if __name__ == "__main__":
    train()
