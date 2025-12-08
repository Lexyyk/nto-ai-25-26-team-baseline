"""
Data loading and processing utilities.
"""

import pandas as pd
from . import config, constants


def load_and_merge_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load and merge all data files.

    Returns:
        Tuple of (train_df, books_df, users_df, book_genres_df, descriptions_df)
    """
    # Load main data files
    train_df = pd.read_csv(config.RAW_DATA_DIR / constants.TRAIN_FILENAME)
    books_df = pd.read_csv(config.RAW_DATA_DIR / constants.BOOKS_FILENAME)
    users_df = pd.read_csv(config.RAW_DATA_DIR / constants.USERS_FILENAME)  # FIX: Use USERS_FILENAME

    # Load book genres
    book_genres_df = pd.read_csv(config.RAW_DATA_DIR / constants.BOOK_GENRES_FILENAME)

    # Load book descriptions (if available)
    descriptions_path = config.RAW_DATA_DIR / "book_descriptions.csv"
    if descriptions_path.exists():
        descriptions_df = pd.read_csv(descriptions_path)
    else:
        # Create empty DataFrame with expected columns
        descriptions_df = pd.DataFrame(columns=[constants.COL_BOOK_ID, constants.COL_DESCRIPTION])

    return train_df, books_df, users_df, book_genres_df, descriptions_df

def expand_candidates(candidates_df: pd.DataFrame) -> pd.DataFrame:
    """Expand candidates from book_id_list to individual pairs."""
    rows = []

    for _, row in candidates_df.iterrows():
        user_id = row[constants.COL_USER_ID]
        book_id_list = row[constants.COL_BOOK_ID_LIST]

        if pd.isna(book_id_list) or book_id_list == "":
            continue

        book_ids = [int(bid) for bid in str(book_id_list).split(",")]

        for book_id in book_ids:
            rows.append({
                constants.COL_USER_ID: user_id,
                constants.COL_BOOK_ID: book_id
            })

    return pd.DataFrame(rows)
