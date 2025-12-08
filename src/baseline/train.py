"""
Enhanced training script with LambdaRank for Learning-to-Rank.
"""
import json
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config, constants
from .evaluate import ndcg_at_k
from .features import add_aggregate_features, handle_missing_values
from .temporal_split import get_split_date_from_ratio, temporal_split_by_date


def train() -> None:
    """Enhanced training pipeline with LambdaRank.
    
    Key changes:
    - Uses LambdaRank objective instead of multiclass
    - Proper group handling for ranking
    - NDCG@20 as primary metric
    """
    
    print("\n" + "="*70)
    print("ENHANCED TRAINING PIPELINE - LambdaRank")
    print("="*70 + "\n")
    
    # Load prepared data
    processed_path = config.PROCESSED_DATA_DIR / constants.PROCESSED_DATA_FILENAME
    if not processed_path.exists():
        raise FileNotFoundError(
            f"Processed data not found at {processed_path}. "
            "Please run 'poetry run python -m src.baseline.prepare_data' first."
        )

    print(f"Loading prepared data from {processed_path}...")
    featured_df = pd.read_parquet(processed_path, engine="pyarrow")
    print(f"✓ Loaded {len(featured_df):,} rows with {len(featured_df.columns)} features")

    # Separate train set
    train_set = featured_df[featured_df[constants.COL_SOURCE] == constants.VAL_SOURCE_TRAIN].copy()

    # Ensure timestamp exists
    if constants.COL_TIMESTAMP not in train_set.columns:
        raise ValueError(f"Timestamp column '{constants.COL_TIMESTAMP}' not found")

    if not pd.api.types.is_datetime64_any_dtype(train_set[constants.COL_TIMESTAMP]):
        train_set[constants.COL_TIMESTAMP] = pd.to_datetime(train_set[constants.COL_TIMESTAMP])

    # Temporal split
    print(f"\nPerforming temporal split with ratio {config.TEMPORAL_SPLIT_RATIO}...")
    split_date = get_split_date_from_ratio(train_set, config.TEMPORAL_SPLIT_RATIO, constants.COL_TIMESTAMP)
    print(f"✓ Split date: {split_date}")
    
    train_mask, val_mask = temporal_split_by_date(train_set, split_date, constants.COL_TIMESTAMP)
    train_split = train_set[train_mask].copy()
    val_split = train_set[val_mask].copy()
    
    print(f"✓ Train split: {len(train_split):,} rows")
    print(f"✓ Validation split: {len(val_split):,} rows")

    # Verify temporal correctness
    max_train_ts = train_split[constants.COL_TIMESTAMP].max()
    min_val_ts = val_split[constants.COL_TIMESTAMP].min()
    print(f"  Max train timestamp: {max_train_ts}")
    print(f"  Min val timestamp: {min_val_ts}")
    
    if min_val_ts <= max_train_ts:
        raise ValueError("Temporal split validation failed!")
    print("✓ Temporal split validation passed")

    # Compute aggregates on train split only
    print("\nComputing aggregate features on train split...")
    train_split_with_agg = add_aggregate_features(train_split.copy(), train_split)
    val_split_with_agg = add_aggregate_features(val_split.copy(), train_split)

    # Handle missing values
    print("Handling missing values...")
    train_split_final = handle_missing_values(train_split_with_agg, train_split)
    val_split_final = handle_missing_values(val_split_with_agg, train_split)

    # Define features
    exclude_cols = [
        constants.COL_SOURCE,
        config.TARGET,
        constants.COL_PREDICTION,
        constants.COL_TIMESTAMP,
        constants.COL_USER_ID,  # Don't use as feature directly
        constants.COL_BOOK_ID,  # Don't use as feature directly
    ]
    
    features = [col for col in train_split_final.columns if col not in exclude_cols]
    non_feature_object_cols = train_split_final[features].select_dtypes(include=["object"]).columns.tolist()
    features = [f for f in features if f not in non_feature_object_cols]

    # Prepare training data
    X_train = train_split_final[features].copy()
    y_train = train_split_final[config.TARGET]
    X_val = val_split_final[features].copy()
    y_val = val_split_final[config.TARGET]

    # CRITICAL for LambdaRank: Create query groups
    # Group by user_id for ranking (each user is a query)
    print("\nPreparing ranking groups...")
    train_groups = train_split_final.groupby(constants.COL_USER_ID).size().values
    val_groups = val_split_final.groupby(constants.COL_USER_ID).size().values
    
    print(f"✓ Train groups: {len(train_groups):,} users")
    print(f"✓ Val groups: {len(val_groups):,} users")
    print(f"  Avg items per user: {train_groups.mean():.1f}")

    # Optimize memory
    print("\nOptimizing data types...")
    float64_cols = X_train.select_dtypes(include=["float64"]).columns
    if len(float64_cols) > 0:
        print(f"  Converting {len(float64_cols)} float64 -> float32")
        X_train[float64_cols] = X_train[float64_cols].astype("float32")
        X_val[float64_cols] = X_val[float64_cols].astype("float32")

    # Categorical features
    categorical_features = [f for f in features if train_split_final[f].dtype.name == "category"]
    if categorical_features:
        print(f"  Categorical features: {len(categorical_features)}")

    print(f"\n✓ Training features: {len(features)}")
    print(f"  Data shape: {X_train.shape}")
    print(f"  Memory: {X_train.memory_usage(deep=True).sum() / 1024**2:.1f} MB")

    # Ensure model directory exists
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = config.MODEL_DIR / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Train LambdaRank model
    print("\n" + "="*70)
    print("Training LightGBM LambdaRank model...")
    print("="*70)
    
    # Create LightGBM datasets with group information
    train_data = lgb.Dataset(
        X_train,
        label=y_train,
        group=train_groups,
        categorical_feature=categorical_features if categorical_features else 'auto'
    )
    
    val_data = lgb.Dataset(
        X_val,
        label=y_val,
        group=val_groups,
        reference=train_data,
        categorical_feature=categorical_features if categorical_features else 'auto'
    )

    # Callbacks
    callbacks = [
        lgb.early_stopping(stopping_rounds=config.EARLY_STOPPING_ROUNDS, verbose=True),
        lgb.log_evaluation(period=50),
    ]

    # Train model
    print("Starting training...")
    model = lgb.train(
        config.LGB_PARAMS,
        train_data,
        valid_sets=[val_data],
        callbacks=callbacks,
    )

    print(f"\n✓ Training complete! Best iteration: {model.best_iteration}")

    # Evaluate
    print("\nEvaluating model...")
    val_preds = model.predict(X_val, num_iteration=model.best_iteration)
    
    # Calculate NDCG@20 per user
    val_split_final['prediction'] = val_preds
    ndcg_scores = []
    
    for user_id in val_split_final[constants.COL_USER_ID].unique():
        user_data = val_split_final[val_split_final[constants.COL_USER_ID] == user_id]
        true_relevance = user_data[config.TARGET].values
        pred_scores = user_data['prediction'].values
        
        # Sort by prediction (descending)
        sorted_indices = np.argsort(-pred_scores)
        sorted_relevance = true_relevance[sorted_indices]
        
        # Calculate NDCG@20
        ndcg = ndcg_at_k(sorted_relevance, k=20)
        ndcg_scores.append(ndcg)
    
    mean_ndcg = np.mean(ndcg_scores)
    print(f"\n{'='*70}")
    print(f"Validation NDCG@20: {mean_ndcg:.6f}")
    print(f"{'='*70}\n")

    # Save model
    model_path = config.MODEL_DIR / config.MODEL_FILENAME
    model.save_model(str(model_path))
    print(f"✓ Model saved to {model_path}")

    # Save feature list
    features_path = config.MODEL_DIR / "features_list.json"
    with open(features_path, "w") as f:
        json.dump(features, f)
    print(f"✓ Feature list saved to {features_path}")

    print("\n" + "="*70)
    print("TRAINING COMPLETE!")
    print("="*70 + "\n")


if __name__ == "__main__":
    train()
