"""
Feature engineering module with BERT, SVD, and improved tag features.
"""

import re
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

import torch
from transformers import AutoTokenizer, AutoModel

from . import config, constants


def load_tags_dictionary() -> Dict[str, List[str]]:
    """Load tags dictionary from CSV with 3 columns: тег, количество слов, слова."""
    tags_path = config.RAW_DATA_DIR / constants.TAGS_DICTIONARY_FILENAME

    if not tags_path.exists():
        print(f"Warning: Tags dictionary not found at {tags_path}")
        return {}

    try:
        tags_df = pd.read_csv(tags_path, encoding='utf-8')

        # Check columns
        if constants.COL_TAG not in tags_df.columns or constants.COL_WORDS not in tags_df.columns:
            print(f"Error: Expected columns '{constants.COL_TAG}' and '{constants.COL_WORDS}'")
            print(f"Found columns: {tags_df.columns.tolist()}")
            return {}

        tags_dict = {}
        for _, row in tags_df.iterrows():
            tag = row[constants.COL_TAG]
            words_str = row[constants.COL_WORDS]

            if pd.isna(words_str):
                continue

            # Parse words (могут быть через запятую)
            words = [w.strip().lower() for w in str(words_str).split(',')]
            words = [w for w in words if w]  # Remove empty

            if words:
                tags_dict[tag] = words

        print(f"Loaded {len(tags_dict)} tags from dictionary")
        return tags_dict

    except Exception as e:
        print(f"Error loading tags dictionary: {e}")
        return {}


def detect_book_tags(description: str, tags_dict: Dict[str, List[str]], 
                     min_matches: int = 2) -> List[str]:
    """Detect tags for a book based on keywords in description."""
    if pd.isna(description) or not isinstance(description, str):
        return []

    description_lower = description.lower()
    detected_tags = []

    for tag, keywords in tags_dict.items():
        matches = sum(1 for keyword in keywords if keyword in description_lower)
        if matches >= min_matches:
            detected_tags.append(tag)

    return detected_tags


def compute_book_tags(descriptions_df: pd.DataFrame, 
                      tags_dict: Dict[str, List[str]]) -> pd.DataFrame:
    """Compute tags for all books with progress bar."""
    print(f"Computing tags for {len(descriptions_df)} books...")

    # Get min_matches with fallback
    min_matches = getattr(constants, 'MIN_TAG_KEYWORD_MATCHES', 2)

    tags_list = []
    for _, row in tqdm(descriptions_df.iterrows(), 
                       total=len(descriptions_df), 
                       desc="Detecting tags",
                       mininterval=1.0):
        desc = row.get(constants.COL_DESCRIPTION, '')
        tags = detect_book_tags(desc, tags_dict, min_matches=min_matches)
        tags_list.append(tags)

    result_df = pd.DataFrame({
        constants.COL_BOOK_ID: descriptions_df[constants.COL_BOOK_ID],
        'tags': tags_list,
        'tag_count': [len(tags) for tags in tags_list]
    })

    print(f"Average tags per book: {result_df['tag_count'].mean():.2f}")
    return result_df


def create_tag_features_for_books(df: pd.DataFrame, 
                                  book_tags_df: pd.DataFrame) -> pd.DataFrame:
    """Add binary tag features for books."""
    df = df.copy()

    # Merge tags ONLY if not already present
    if 'tags' not in df.columns and 'tag_count' not in df.columns:
        df = df.merge(
            book_tags_df[[constants.COL_BOOK_ID, 'tags', 'tag_count']], 
            on=constants.COL_BOOK_ID, 
            how='left'
        )

    # Ensure tags column exists and has proper type
    if 'tags' not in df.columns:
        df['tags'] = [[] for _ in range(len(df))]
    else:
        df['tags'] = df['tags'].fillna('').apply(lambda x: x if isinstance(x, list) else [])

    # Ensure tag_count exists
    if 'tag_count' not in df.columns:
        df['tag_count'] = df['tags'].apply(len)
    else:
        df['tag_count'] = df['tag_count'].fillna(0)

    # Get number of top tags to use
    num_top_tags = getattr(config, 'NUM_TOP_TAGS_FEATURES', 50)

    # Binary features for top tags
    if hasattr(constants, 'TOP_TAGS_FOR_FEATURES'):
        available_tags = constants.TOP_TAGS_FOR_FEATURES[:num_top_tags]
        for tag in available_tags:
            feature_name = f"tag_{tag.replace(' ', '_').replace('-', '_')}"
            df[feature_name] = df['tags'].apply(lambda x: 1 if tag in x else 0)

        print(f"  Created {len(available_tags)} tag binary features")

    return df


def create_bert_embeddings(descriptions_df: pd.DataFrame, 
                          force_recompute: bool = False) -> pd.DataFrame:
    """Create BERT embeddings for book descriptions."""
    embeddings_path = config.PROCESSED_DATA_DIR / constants.BERT_EMBEDDINGS_FILENAME

    # Load cached if exists
    if embeddings_path.exists() and not force_recompute:
        print(f"Loading cached BERT embeddings from {embeddings_path}")
        embeddings_dict = joblib.load(embeddings_path)

        # Convert to DataFrame
        book_ids = []
        embeddings = []
        for book_id, emb in embeddings_dict.items():
            book_ids.append(book_id)
            embeddings.append(emb)

        embeddings_array = np.array(embeddings)
        result_df = pd.DataFrame({constants.COL_BOOK_ID: book_ids})

        for i in range(embeddings_array.shape[1]):
            result_df[f'bert_{i}'] = embeddings_array[:, i]

        print(f"Loaded BERT embeddings: {embeddings_array.shape}")
        return result_df

    # Compute new embeddings
    print("Computing BERT embeddings (this may take a while)...")
    print(f"Using model: {constants.BERT_MODEL_NAME}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(constants.BERT_MODEL_NAME)
    model = AutoModel.from_pretrained(constants.BERT_MODEL_NAME).to(device)
    model.eval()

    embeddings_dict = {}

    with torch.no_grad():
        for idx, row in tqdm(descriptions_df.iterrows(), 
                           total=len(descriptions_df),
                           desc="BERT encoding",
                           mininterval=1.0):
            book_id = row[constants.COL_BOOK_ID]
            description = row[constants.COL_DESCRIPTION]

            if pd.isna(description):
                description = ""

            # Tokenize
            inputs = tokenizer(
                str(description),
                max_length=constants.BERT_MAX_LENGTH,
                truncation=True,
                padding='max_length',
                return_tensors='pt'
            ).to(device)

            # Get embeddings
            outputs = model(**inputs)

            # Use [CLS] token embedding
            embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy()[0]
            embeddings_dict[book_id] = embedding

    # Save cache
    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(embeddings_dict, embeddings_path)
    print(f"Saved BERT embeddings to {embeddings_path}")

    # Convert to DataFrame
    book_ids = []
    embeddings = []
    for book_id, emb in embeddings_dict.items():
        book_ids.append(book_id)
        embeddings.append(emb)

    embeddings_array = np.array(embeddings)
    result_df = pd.DataFrame({constants.COL_BOOK_ID: book_ids})

    for i in range(embeddings_array.shape[1]):
        result_df[f'bert_{i}'] = embeddings_array[:, i]

    print(f"Created BERT embeddings: {embeddings_array.shape}")
    return result_df


def create_svd_features(train_df: pd.DataFrame, 
                       force_recompute: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Create SVD-based collaborative filtering features."""
    svd_path = config.PROCESSED_DATA_DIR / constants.SVD_EMBEDDINGS_FILENAME

    # Load cached if exists
    if svd_path.exists() and not force_recompute:
        print(f"Loading cached SVD embeddings from {svd_path}")
        svd_data = joblib.load(svd_path)
        return svd_data['user_embeddings'], svd_data['book_embeddings']

    print("Computing SVD embeddings...")

    # Create user-book interaction matrix
    interactions = train_df.copy()

    # Map ratings: has_read=0 -> 0, has_read=1 with rating
    interactions['interaction_score'] = interactions.apply(
        lambda row: row[constants.COL_RATING] if row[constants.COL_HAS_READ] == 1 else 0,
        axis=1
    )

    # Pivot to matrix
    user_book_matrix = interactions.pivot_table(
        index=constants.COL_USER_ID,
        columns=constants.COL_BOOK_ID,
        values='interaction_score',
        fill_value=0
    )

    print(f"User-book matrix shape: {user_book_matrix.shape}")

    # Apply SVD
    n_components = min(constants.SVD_N_COMPONENTS, 
                      min(user_book_matrix.shape) - 1)

    svd = TruncatedSVD(n_components=n_components, random_state=42)
    user_factors = svd.fit_transform(user_book_matrix)
    book_factors = svd.components_.T

    # Normalize
    user_factors = normalize(user_factors, axis=1)
    book_factors = normalize(book_factors, axis=1)

    print(f"SVD user factors shape: {user_factors.shape}")
    print(f"SVD book factors shape: {book_factors.shape}")

    # Convert to DataFrames
    user_embeddings_df = pd.DataFrame(
        user_factors,
        index=user_book_matrix.index,
        columns=[f'{constants.F_SVD_USER_PREFIX}{i}' for i in range(n_components)]
    ).reset_index()

    book_embeddings_df = pd.DataFrame(
        book_factors,
        index=user_book_matrix.columns,
        columns=[f'{constants.F_SVD_BOOK_PREFIX}{i}' for i in range(n_components)]
    ).reset_index()

    # Save cache
    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        'user_embeddings': user_embeddings_df,
        'book_embeddings': book_embeddings_df,
        'svd_model': svd
    }, svd_path)

    print(f"Saved SVD embeddings to {svd_path}")

    return user_embeddings_df, book_embeddings_df


def add_svd_features(df: pd.DataFrame, 
                    user_embeddings_df: pd.DataFrame,
                    book_embeddings_df: pd.DataFrame) -> pd.DataFrame:
    """Add SVD features and compute dot product."""
    df = df.copy()

    # Merge user embeddings
    df = df.merge(user_embeddings_df, on=constants.COL_USER_ID, how='left')

    # Merge book embeddings
    df = df.merge(book_embeddings_df, on=constants.COL_BOOK_ID, how='left')

    # Compute dot product of user and book embeddings
    user_cols = [col for col in df.columns if col.startswith(constants.F_SVD_USER_PREFIX)]
    book_cols = [col for col in df.columns if col.startswith(constants.F_SVD_BOOK_PREFIX)]

    if user_cols and book_cols:
        user_vectors = df[user_cols].fillna(0).values
        book_vectors = df[book_cols].fillna(0).values
        df[constants.F_SVD_DOT_PRODUCT] = (user_vectors * book_vectors).sum(axis=1)

    return df


def compute_user_tag_affinity(user_history: pd.DataFrame, 
                              book_tags_df: pd.DataFrame) -> Dict[str, float]:
    """Compute user's affinity for each tag based on reading history."""
    # Merge user books with their tags
    user_books = user_history.merge(book_tags_df, on=constants.COL_BOOK_ID, how='left')

    tag_scores = {}

    for _, row in user_books.iterrows():
        tags = row.get('tags', [])
        if not isinstance(tags, list):
            continue

        rating = row.get(constants.COL_RATING, 3)
        weight = rating / 5.0  # Normalize to [0, 1]

        for tag in tags:
            tag_scores[tag] = tag_scores.get(tag, 0) + weight

    # Normalize by total interactions
    if tag_scores and len(user_books) > 0:
        for tag in tag_scores:
            tag_scores[tag] /= len(user_books)

    return tag_scores


def add_user_tag_affinity_features(df: pd.DataFrame, 
                                   train_df: pd.DataFrame,
                                   book_tags_df: pd.DataFrame) -> pd.DataFrame:
    """Add user tag affinity features."""
    df = df.copy()

    # Ensure tags and tag_count columns exist
    if 'tags' not in df.columns or 'tag_count' not in df.columns:
        # Merge only if not present
        df = df.merge(
            book_tags_df[[constants.COL_BOOK_ID, 'tags', 'tag_count']],
            on=constants.COL_BOOK_ID, 
            how='left'
        )

    # Ensure tags is list type
    if 'tags' in df.columns:
        df['tags'] = df['tags'].fillna('').apply(lambda x: x if isinstance(x, list) else [])
    else:
        df['tags'] = [[] for _ in range(len(df))]

    # Ensure tag_count exists
    if 'tag_count' not in df.columns:
        df['tag_count'] = df['tags'].apply(len)
    else:
        df['tag_count'] = df['tag_count'].fillna(0)

    # Compute user profiles
    user_profiles = {}
    for user_id in tqdm(train_df[constants.COL_USER_ID].unique(),
                        desc="Computing user tag profiles",
                        mininterval=1.0):
        user_history = train_df[train_df[constants.COL_USER_ID] == user_id]
        user_profiles[user_id] = compute_user_tag_affinity(user_history, book_tags_df)

    # Compute affinity scores
    affinity_scores = []
    top_tag_matches = []

    for _, row in df.iterrows():
        user_id = row[constants.COL_USER_ID]
        book_tags = row.get('tags', [])
        user_profile = user_profiles.get(user_id, {})

        if not book_tags or not user_profile:
            affinity_scores.append(0.0)
            top_tag_matches.append(0)
            continue

        # Average affinity for book's tags
        scores = [user_profile.get(tag, 0) for tag in book_tags]
        affinity_scores.append(np.mean(scores) if scores else 0.0)

        # Check if any of book's tags is in user's top tags
        top_user_tags = sorted(user_profile.keys(), 
                              key=lambda x: user_profile[x], 
                              reverse=True)[:5]
        top_tag_matches.append(int(any(tag in top_user_tags for tag in book_tags)))

    df[constants.F_USER_TAG_AFFINITY] = affinity_scores
    df[constants.F_USER_TOP_TAG_MATCH] = top_tag_matches

    # Tag diversity
    df[constants.F_USER_TAG_DIVERSITY] = df[constants.COL_USER_ID].map(
        lambda uid: len(user_profiles.get(uid, {}))
    )

    return df


def add_genre_features(df: pd.DataFrame, 
                      book_genres_df: pd.DataFrame) -> pd.DataFrame:
    """Add genre-based features."""
    df = df.copy()

    # Count genres per book
    genre_counts = book_genres_df.groupby(constants.COL_BOOK_ID).size().reset_index(name='genre_count')
    df = df.merge(genre_counts, on=constants.COL_BOOK_ID, how='left')
    df['genre_count'] = df['genre_count'].fillna(0)

    return df


def add_book_popularity_features(df: pd.DataFrame, 
                                 descriptions_df: pd.DataFrame) -> pd.DataFrame:
    """Add book popularity and metadata features."""
    df = df.copy()

    # Merge descriptions
    df = df.merge(descriptions_df[[constants.COL_BOOK_ID, constants.COL_DESCRIPTION]],
                  on=constants.COL_BOOK_ID, how='left')

    df[constants.COL_DESCRIPTION] = df[constants.COL_DESCRIPTION].fillna('')

    # Description length features
    df[constants.F_DESCRIPTION_LENGTH] = df[constants.COL_DESCRIPTION].str.len()
    df[constants.F_DESCRIPTION_WORD_COUNT] = df[constants.COL_DESCRIPTION].str.split().str.len()

    # Keyword-based popularity indicators
    desc_lower = df[constants.COL_DESCRIPTION].str.lower()
    df[constants.F_HAS_BESTSELLER] = desc_lower.str.contains('бестселлер|bestseller', na=False).astype(int)
    df[constants.F_HAS_AWARD] = desc_lower.str.contains('премия|награда|award', na=False).astype(int)
    df[constants.F_HAS_MOVIE] = desc_lower.str.contains('фильм|сериал|экранизация|movie', na=False).astype(int)
    df[constants.F_HAS_CLASSIC] = desc_lower.str.contains('классика|classic', na=False).astype(int)
    df[constants.F_HAS_SERIES] = desc_lower.str.contains('серия|цикл|series', na=False).astype(int)

    # Popularity score (composite)
    df[constants.F_POPULARITY_SCORE] = (
        df[constants.F_HAS_BESTSELLER] * 3 +
        df[constants.F_HAS_AWARD] * 2 +
        df[constants.F_HAS_MOVIE] * 2 +
        df[constants.F_HAS_CLASSIC] * 1 +
        df[constants.F_HAS_SERIES] * 1
    )

    return df


def handle_missing_values(df: pd.DataFrame, train_df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values in features."""
    df = df.copy()

    # Numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isna().any():
            fill_value = train_df[col].median() if col in train_df.columns else constants.MISSING_NUM_VALUE
            df[col] = df[col].fillna(fill_value)

    # Categorical columns
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns
    for col in categorical_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(constants.MISSING_CAT_VALUE)

    return df


def create_features_full(df: pd.DataFrame,
                        train_df: pd.DataFrame,
                        book_genres_df: pd.DataFrame,
                        descriptions_df: pd.DataFrame,
                        book_tags_df: Optional[pd.DataFrame] = None,
                        user_svd_embeddings: Optional[pd.DataFrame] = None,
                        book_svd_embeddings: Optional[pd.DataFrame] = None,
                        bert_embeddings: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Create all features for the dataset."""
    print("Creating features...")
    df = df.copy()

    # 1. Basic book metadata features
    print("Adding book popularity features...")
    df = add_book_popularity_features(df, descriptions_df)

    # 2. Genre features
    print("Adding genre features...")
    df = add_genre_features(df, book_genres_df)

    # 3. Tag features
    if book_tags_df is not None:
        print("Adding tag features...")
        df = create_tag_features_for_books(df, book_tags_df)
        df = add_user_tag_affinity_features(df, train_df, book_tags_df)

    # 4. BERT embeddings
    if bert_embeddings is not None and getattr(config, 'USE_BERT_EMBEDDINGS', False):
        print("Adding BERT embeddings...")
        df = df.merge(bert_embeddings, on=constants.COL_BOOK_ID, how='left')

    # 5. SVD collaborative features
    if (user_svd_embeddings is not None and 
        book_svd_embeddings is not None and 
        getattr(config, 'USE_SVD_FEATURES', True)):
        print("Adding SVD features...")
        df = add_svd_features(df, user_svd_embeddings, book_svd_embeddings)

    print(f"Final feature count: {len(df.columns)}")

    return df


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Simplified feature creation for backward compatibility."""
    # This is a simplified version that doesn't require all the extra data
    # Use this for quick processing when full pipeline is not needed
    return df
