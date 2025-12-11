"""
Configuration file for the NTO ML competition baseline.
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
N_SPLITS = 5  # Deprecated: kept for backwards compatibility, not used in temporal split
RANDOM_STATE = 42
TARGET = constants.COL_RELEVANCE  # Multiclass target: 0=cold, 1=planned, 2=read

# --- TEMPORAL SPLIT CONFIG ---
# Ratio of data to use for training (0 < TEMPORAL_SPLIT_RATIO < 1)
# 0.8 means 80% of data points (by timestamp) go to train, 20% to validation
TEMPORAL_SPLIT_RATIO = 0.8

# --- TRAINING CONFIG ---
EARLY_STOPPING_ROUNDS = 50
MODEL_FILENAME_PATTERN = "lgb_fold_{fold}.txt"  # Deprecated: kept for backwards compatibility
MODEL_FILENAME = "lgb_model.txt"  # Single model filename for temporal split

# --- TF-IDF PARAMETERS ---
TFIDF_MAX_FEATURES = 500
TFIDF_MIN_DF = 2
TFIDF_MAX_DF = 0.95
TFIDF_NGRAM_RANGE = (1, 2)

# --- BERT PARAMETERS ---
BERT_MODEL_NAME = constants.BERT_MODEL_NAME
BERT_BATCH_SIZE = 8
BERT_MAX_LENGTH = 512
BERT_EMBEDDING_DIM = 768
BERT_DEVICE = "cuda" if torch and torch.cuda.is_available() else "cpu"
# Limit GPU memory usage to prevent overheating and OOM errors
BERT_GPU_MEMORY_FRACTION = 0.75

# Добавить в config.py после CAT_FEATURES

# --- NEW FEATURES CONFIG ---
ENABLE_TEMPORAL_FEATURES = True
ENABLE_SEQUENCE_FEATURES = True
ENABLE_GENRE_INTERACTION_FEATURES = True
MAX_SEQUENCE_LENGTH = 50

# --- NEGATIVE SAMPLING CONFIG ---
ENABLE_NEGATIVE_SAMPLING = True
NEGATIVE_SAMPLING_RATIO = 1.0  # Ratio of negative samples to positive samples per user

# Дополнительные категориальные признаки
NEW_CAT_FEATURES = [
    'hour',
    'day_of_week',
    'month',
    'year',
    'day_of_month',
    'user_top_genre_id'
]

# Обновленный список категориальных признаков
CAT_FEATURES = [
    constants.COL_USER_ID,
    constants.COL_BOOK_ID,
    constants.COL_GENDER,
    constants.COL_AGE,
    constants.COL_AUTHOR_ID,
    constants.COL_PUBLICATION_YEAR,
    constants.COL_LANGUAGE,
    constants.COL_PUBLISHER,
] + NEW_CAT_FEATURES

# Обновленные параметры LightGBM для улучшения качества
LGB_PARAMS = {
    "objective": "multiclass",
    "num_class": 3,
    "metric": "multi_logloss",
    "n_estimators": 3000,  # Увеличили количество деревьев
    "learning_rate": 0.005,  # Уменьшили learning rate для более точного обучения
    "feature_fraction": 0.7,  # Уменьшили fraction признаков
    "bagging_fraction": 0.8,
    "bagging_freq": 2,  # Чаще делаем бэггинг
    "lambda_l1": 0.5,  # Увеличили L1 регуляризацию
    "lambda_l2": 1.0,  # Увеличили L2 регуляризацию
    "num_leaves": 127,  # Увеличили количество листьев для сложных паттернов
    "min_child_samples": 50,  # Минимум образцов в листе
    "max_depth": -1,  # Не ограничиваем глубину
    "verbose": -1,
    "n_jobs": -1,
    "seed": RANDOM_STATE,
    "boosting_type": "gbdt",
    "max_bin": 511,  # Увеличили max_bin для лучшего квантования
    "force_row_wise": True,
    "extra_trees": True,  # Добавили extra trees для разнообразия
}

# Новые параметры для работы с временными данными
TEMPORAL_FEATURE_CONFIG = {
    'use_time_decay': True,
    'decay_rate': 0.95,
    'recent_days': 30
}

# LightGBM's fit method allows for a list of callbacks, including early stopping.
# To use it, we need to specify parameters for the early stopping callback.
LGB_FIT_PARAMS = {
    "eval_metric": "multi_logloss",
    "callbacks": [],  # Placeholder for early stopping callback
}

