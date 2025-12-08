"""
Configuration file for the NTO ML competition baseline - Enhanced version.
"""
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

from . import constants

# --- DIRECTORIES ---
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
OUTPUT_DIR = ROOT_DIR / "output"
MODEL_DIR = OUTPUT_DIR / "models"
SUBMISSION_DIR = OUTPUT_DIR / "submissions"

# --- PARAMETERS ---
N_SPLITS = 5
RANDOM_STATE = 924
TARGET = constants.COL_RELEVANCE

# --- TEMPORAL SPLIT CONFIG ---
TEMPORAL_SPLIT_RATIO = 0.8

# --- TRAINING CONFIG ---
EARLY_STOPPING_ROUNDS = 100
MODEL_FILENAME_PATTERN = "lgb_fold_{fold}.txt"
MODEL_FILENAME = "lgb_ranker_model.txt"

# --- TF-IDF PARAMETERS (Enhanced) ---
TFIDF_MAX_FEATURES = 1000
TFIDF_MIN_DF = 3
TFIDF_MAX_DF = 0.90
TFIDF_NGRAM_RANGE = (1, 3)

# --- BERT PARAMETERS ---
BERT_MODEL_NAME = constants.BERT_MODEL_NAME
BERT_BATCH_SIZE = 16
BERT_MAX_LENGTH = 512
BERT_EMBEDDING_DIM = 768
BERT_DEVICE = "cuda" if torch and torch.cuda.is_available() else "cpu"
BERT_GPU_MEMORY_FRACTION = 0.70

# --- CLUSTERING PARAMETERS (NEW) ---
BOOK_CLUSTERS_COUNT = 25
GENRE_CLUSTERS_COUNT = 15
CLUSTERING_RANDOM_STATE = 943
USE_PCA_FOR_CLUSTERING = True
PCA_COMPONENTS = 100

# --- FEATURES ---
CAT_FEATURES = [
    constants.COL_USER_ID,
    constants.COL_BOOK_ID,
    constants.COL_GENDER,
    constants.COL_AGE,
    constants.COL_AUTHOR_ID,
    constants.COL_PUBLICATION_YEAR,
    constants.COL_LANGUAGE,
    constants.COL_PUBLISHER,
]

# --- MODEL PARAMETERS (LambdaRank) ---
LGB_PARAMS = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "ndcg_eval_at": [5, 10, 20],
    "label_gain": [0, 1, 3],  # Asymmetric: read (3) >> planned (1) > cold (0)
    "n_estimators": 3000,
    "learning_rate": 0.015,
    "num_leaves": 63,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.85,
    "bagging_freq": 1,
    "lambda_l1": 0.05,
    "lambda_l2": 0.05,
    "min_child_samples": 20,
    "verbose": -1,
    "n_jobs": -1,
    "seed": RANDOM_STATE,
    "boosting_type": "gbdt",
    "max_bin": 255,
    "force_row_wise": True,
}

LGB_FIT_PARAMS = {
    "eval_metric": "ndcg",
    "callbacks": [],
}
