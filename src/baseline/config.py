"""
Configuration settings for the baseline solution.
"""

from pathlib import Path

# --- PATHS ---
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
SUBMISSION_DIR = PROJECT_ROOT / "submissions"

# --- MODEL ---
MODEL_FILENAME = "catboost_model.cbm"

# --- TRAINING ---
TRAIN_RATIO = 0.8
NUM_ITERATIONS = 3000
EARLY_STOPPING_ROUNDS = 150

# --- CatBoost Parameters (optimized for ranking with multiclass) ---
CATBOOST_PARAMS = {
    "loss_function": "MultiClass",
    "iterations": NUM_ITERATIONS,
    "learning_rate": 0.03,
    "depth": 8,
    "l2_leaf_reg": 3,
    "bootstrap_type": "Bernoulli",
    "subsample": 0.8,
    "random_strength": 1.0,
    "border_count": 128,
    "grow_policy": "SymmetricTree",
    "eval_metric": "MultiClass",
    "verbose": 50,
    "random_seed": 42,
    "task_type": "CPU",  # Измените на "GPU" если есть GPU
    "devices": "0",
}

# --- TAG FEATURES ---
# Number of top tags to create binary features for
NUM_TOP_TAGS_FEATURES = 50

# Minimum keyword matches to assign a tag to a book
MIN_TAG_KEYWORD_MATCHES = 2

# --- TEXT FEATURES ---
TFIDF_MAX_FEATURES = 100
USE_BERT_EMBEDDINGS = False  # Измените на True чтобы включить BERT (медленно)
BERT_EMBEDDING_DIM = 312  # rubert-tiny2 dimension

# --- SVD FEATURES ---
USE_SVD_FEATURES = True
SVD_N_COMPONENTS = 50

# --- ENSEMBLE ---
USE_ENSEMBLE = False  # Enable after first training
ENSEMBLE_WEIGHTS = {
    "catboost": 0.7,
    "lgbm": 0.3
}
