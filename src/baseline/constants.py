"""
Constants used across the baseline solution.
"""

# --- FILE NAMES ---
TRAIN_FILENAME = "train.csv"
BOOKS_FILENAME = "books.csv"
USERS_FILENAME = "users.csv"
BOOK_GENRES_FILENAME = "book_genres.csv"
TARGETS_FILENAME = "targets.csv"
CANDIDATES_FILENAME = "candidates.csv"
SUBMISSION_FILENAME = "submission.csv"
TAGS_DICTIONARY_FILENAME = "russian_book_tags_final_comprehensive.csv"

# Processed data
PROCESSED_DATA_FILENAME = "processed_features.parquet"
BOOK_TAGS_CACHE_FILENAME = "book_tags_cache.parquet"
BERT_EMBEDDINGS_FILENAME = "bert_embeddings.joblib"
SVD_EMBEDDINGS_FILENAME = "svd_embeddings.joblib"

# --- COLUMN NAMES ---
# User columns
COL_USER_ID = "user_id"
COL_GENDER = "gender"
COL_AGE = "age"

# Book columns
COL_BOOK_ID = "book_id"
COL_TITLE = "title"
COL_AUTHOR_ID = "author_id"
COL_AUTHOR_NAME = "author_name"
COL_PUBLICATION_YEAR = "publication_year"
COL_LANGUAGE = "language"
COL_PUBLISHER = "publisher"
COL_DESCRIPTION = "description"
COL_AVG_RATING = "avg_rating"

# Interaction columns
COL_HAS_READ = "has_read"
COL_RATING = "rating"
COL_TIMESTAMP = "timestamp"

# Genre columns
COL_GENRE = "genre"

# Tag columns
COL_TAG = "тег"  # Russian column name in tags dictionary
COL_WORDS = "слова"  # Russian column name in tags dictionary

# Target and prediction columns
COL_BOOKS = "books"  # Column name used internally
COL_BOOK_ID_LIST = "book_id_list"  # Column name in submission file
COL_PREDICTION = "prediction"
COL_TARGET = "target"

# Meta columns
COL_SOURCE = "source"

# --- FEATURE NAMES ---
# Book popularity features
F_DESCRIPTION_LENGTH = "description_length"
F_DESCRIPTION_WORD_COUNT = "description_word_count"
F_HAS_BESTSELLER = "has_bestseller"
F_HAS_AWARD = "has_award"
F_HAS_MOVIE = "has_movie"
F_HAS_CLASSIC = "has_classic"
F_HAS_SERIES = "has_series"
F_POPULARITY_SCORE = "popularity_score"

# SVD features
F_SVD_USER_PREFIX = "svd_user_"
F_SVD_BOOK_PREFIX = "svd_book_"
F_SVD_DOT_PRODUCT = "svd_dot_product"

# Tag features
F_USER_TAG_AFFINITY = "user_tag_affinity"
F_USER_TOP_TAG_MATCH = "user_top_tag_match"
F_USER_TAG_DIVERSITY = "user_tag_diversity"

# --- SOURCE VALUES ---
VAL_SOURCE_TRAIN = "train"
VAL_SOURCE_TEST = "test"

# --- MISSING VALUES ---
MISSING_NUM_VALUE = 0
MISSING_CAT_VALUE = "missing"

# --- BERT ---
BERT_MODEL_NAME = "cointegrated/rubert-tiny2"
BERT_MAX_LENGTH = 512

# --- SVD ---
SVD_N_COMPONENTS = 50

# --- TAG FEATURES ---
MIN_TAG_KEYWORD_MATCHES = 2

# --- VALIDATION ---
MAX_RANKING_LENGTH = 20  # Maximum number of books to recommend per user

# Top tags for features (will be populated during training)
TOP_TAGS_FOR_FEATURES = []
