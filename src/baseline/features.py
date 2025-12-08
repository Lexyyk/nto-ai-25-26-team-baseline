"""
Enhanced feature engineering with book clustering and user profiling.
"""
import time
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from . import config, constants


def add_interaction_feature(df: pd.DataFrame, train_df: pd.DataFrame) -> pd.DataFrame:
    """Adds binary interaction feature."""
    print("Adding interaction feature...")
    interaction_pairs = set(
        zip(train_df[constants.COL_USER_ID], train_df[constants.COL_BOOK_ID], strict=False)
    )
    df[constants.F_USER_BOOK_INTERACTION] = df.apply(
        lambda row: 1 if (row[constants.COL_USER_ID], row[constants.COL_BOOK_ID]) in interaction_pairs else 0,
        axis=1,
    ).astype("int8")
    interaction_count = df[constants.F_USER_BOOK_INTERACTION].sum()
    print(f"  Interactions found: {interaction_count:,} / {len(df):,} ({100 * interaction_count / len(df):.1f}%)")
    return df


def add_aggregate_features(df: pd.DataFrame, train_df: pd.DataFrame) -> pd.DataFrame:
    """Calculates enhanced aggregate features."""
    print("Adding enhanced aggregate features...")
    
    # User-based aggregates
    user_agg = train_df.groupby(constants.COL_USER_ID)[config.TARGET].agg(['mean', 'count', 'std']).reset_index()
    user_agg.columns = [
        constants.COL_USER_ID,
        constants.F_USER_MEAN_RATING,
        constants.F_USER_RATINGS_COUNT,
        'user_rating_std'
    ]
    
    # Book-based aggregates
    book_agg = train_df.groupby(constants.COL_BOOK_ID)[config.TARGET].agg(['mean', 'count', 'std']).reset_index()
    book_agg.columns = [
        constants.COL_BOOK_ID,
        constants.F_BOOK_MEAN_RATING,
        constants.F_BOOK_RATINGS_COUNT,
        'book_rating_std'
    ]
    
    # Author-based aggregates
    author_agg = train_df.groupby(constants.COL_AUTHOR_ID)[config.TARGET].agg(['mean', 'count']).reset_index()
    author_agg.columns = [constants.COL_AUTHOR_ID, constants.F_AUTHOR_MEAN_RATING, 'author_book_count']
    
    # Merge
    df = df.merge(user_agg, on=constants.COL_USER_ID, how='left')
    df = df.merge(book_agg, on=constants.COL_BOOK_ID, how='left')
    df = df.merge(author_agg, on=constants.COL_AUTHOR_ID, how='left')
    
    return df


def add_genre_features(df: pd.DataFrame, book_genres_df: pd.DataFrame) -> pd.DataFrame:
    """Enhanced genre features with TF-IDF style encoding."""
    print("Adding enhanced genre features...")
    
    # Basic genre count
    genre_counts = book_genres_df.groupby(constants.COL_BOOK_ID)[constants.COL_GENRE_ID].count().reset_index()
    genre_counts.columns = [constants.COL_BOOK_ID, constants.F_BOOK_GENRES_COUNT]
    df = df.merge(genre_counts, on=constants.COL_BOOK_ID, how='left')
    
    # Genre popularity (how many books in each genre)
    genre_popularity = book_genres_df.groupby(constants.COL_GENRE_ID).size().to_dict()
    
    # Create genre TF-IDF style features
    # For each book, calculate weighted genre score
    def get_genre_diversity_score(book_id):
        book_genres = book_genres_df[book_genres_df[constants.COL_BOOK_ID] == book_id][constants.COL_GENRE_ID].values
        if len(book_genres) == 0:
            return 0.0
        # Inverse frequency weighting
        scores = [1.0 / np.log(1 + genre_popularity.get(g, 1)) for g in book_genres]
        return np.mean(scores) if scores else 0.0
    
    # Add genre diversity score (rare genres get higher scores)
    unique_books = df[constants.COL_BOOK_ID].unique()
    genre_diversity_map = {book_id: get_genre_diversity_score(book_id) for book_id in tqdm(unique_books, desc="Genre diversity")}
    df['genre_diversity_score'] = df[constants.COL_BOOK_ID].map(genre_diversity_map).fillna(0.0).astype('float32')
    
    return df


def add_text_features(df: pd.DataFrame, train_df: pd.DataFrame, descriptions_df: pd.DataFrame) -> pd.DataFrame:
    """Enhanced TF-IDF features."""
    print("Adding enhanced text features (TF-IDF)...")
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    vectorizer_path = config.MODEL_DIR / constants.TFIDF_VECTORIZER_FILENAME

    # Get training books
    train_books = train_df[constants.COL_BOOK_ID].unique()
    train_descriptions = descriptions_df[descriptions_df[constants.COL_BOOK_ID].isin(train_books)].copy()
    train_descriptions[constants.COL_DESCRIPTION] = train_descriptions[constants.COL_DESCRIPTION].fillna("")

    # Load or fit vectorizer
    if vectorizer_path.exists():
        print(f"  Loading existing vectorizer from {vectorizer_path}")
        vectorizer = joblib.load(vectorizer_path)
    else:
        print("  Fitting TF-IDF vectorizer...")
        vectorizer = TfidfVectorizer(
            max_features=config.TFIDF_MAX_FEATURES,
            min_df=config.TFIDF_MIN_DF,
            max_df=config.TFIDF_MAX_DF,
            ngram_range=config.TFIDF_NGRAM_RANGE,
        )
        vectorizer.fit(train_descriptions[constants.COL_DESCRIPTION])
        joblib.dump(vectorizer, vectorizer_path)
        print(f"  Vectorizer saved to {vectorizer_path}")

    # Transform all descriptions
    all_descriptions = descriptions_df[[constants.COL_BOOK_ID, constants.COL_DESCRIPTION]].copy()
    all_descriptions[constants.COL_DESCRIPTION] = all_descriptions[constants.COL_DESCRIPTION].fillna("")
    description_map = dict(zip(all_descriptions[constants.COL_BOOK_ID], all_descriptions[constants.COL_DESCRIPTION], strict=False))
    
    df_descriptions = df[constants.COL_BOOK_ID].map(description_map).fillna("")
    tfidf_matrix = vectorizer.transform(df_descriptions)
    
    tfidf_feature_names = [f"tfidf_{i}" for i in range(tfidf_matrix.shape[1])]
    tfidf_df = pd.DataFrame(tfidf_matrix.toarray(), columns=tfidf_feature_names, index=df.index)
    
    df_with_tfidf = pd.concat([df.reset_index(drop=True), tfidf_df.reset_index(drop=True)], axis=1)
    print(f"  Added {len(tfidf_feature_names)} TF-IDF features")
    
    return df_with_tfidf


def add_bert_features(df: pd.DataFrame, _train_df: pd.DataFrame, descriptions_df: pd.DataFrame) -> pd.DataFrame:
    """BERT embeddings with enhanced processing."""
    print("Adding BERT embeddings...")
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    embeddings_path = config.MODEL_DIR / constants.BERT_EMBEDDINGS_FILENAME

    if embeddings_path.exists():
        print(f"  Loading cached BERT embeddings from {embeddings_path}")
        embeddings_dict = joblib.load(embeddings_path)
    else:
        print(f"  Computing BERT embeddings using device: {config.BERT_DEVICE}")
        
        if config.BERT_DEVICE == "cuda" and torch is not None:
            torch.cuda.set_per_process_memory_fraction(config.BERT_GPU_MEMORY_FRACTION)
            print(f"  GPU memory limited to {config.BERT_GPU_MEMORY_FRACTION * 100:.0f}%")

        tokenizer = AutoTokenizer.from_pretrained(config.BERT_MODEL_NAME)
        model = AutoModel.from_pretrained(config.BERT_MODEL_NAME)
        model.to(config.BERT_DEVICE)
        model.eval()

        all_descriptions = descriptions_df[[constants.COL_BOOK_ID, constants.COL_DESCRIPTION]].copy()
        all_descriptions[constants.COL_DESCRIPTION] = all_descriptions[constants.COL_DESCRIPTION].fillna("")
        unique_books = all_descriptions.drop_duplicates(subset=[constants.COL_BOOK_ID])
        book_ids = unique_books[constants.COL_BOOK_ID].to_numpy()
        descriptions = unique_books[constants.COL_DESCRIPTION].to_numpy().tolist()

        embeddings_dict = {}
        num_batches = (len(descriptions) + config.BERT_BATCH_SIZE - 1) // config.BERT_BATCH_SIZE
        
        with torch.no_grad():
            for batch_idx in tqdm(range(num_batches), desc="BERT batches"):
                start_idx = batch_idx * config.BERT_BATCH_SIZE
                end_idx = min(start_idx + config.BERT_BATCH_SIZE, len(descriptions))
                batch_descriptions = descriptions[start_idx:end_idx]
                batch_book_ids = book_ids[start_idx:end_idx]

                encoded = tokenizer(
                    batch_descriptions,
                    padding=True,
                    truncation=True,
                    max_length=config.BERT_MAX_LENGTH,
                    return_tensors="pt",
                )
                encoded = {k: v.to(config.BERT_DEVICE) for k, v in encoded.items()}
                outputs = model(**encoded)

                # Mean pooling
                attention_mask = encoded["attention_mask"]
                attention_mask_expanded = attention_mask.unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
                sum_embeddings = torch.sum(outputs.last_hidden_state * attention_mask_expanded, dim=1)
                sum_mask = torch.clamp(attention_mask_expanded.sum(dim=1), min=1e-9)
                mean_pooled = sum_embeddings / sum_mask

                batch_embeddings = mean_pooled.cpu().numpy()
                for book_id, embedding in zip(batch_book_ids, batch_embeddings, strict=False):
                    embeddings_dict[book_id] = embedding

                if config.BERT_DEVICE == "cuda":
                    time.sleep(0.1)

        joblib.dump(embeddings_dict, embeddings_path)
        print(f"  Saved BERT embeddings to {embeddings_path}")

    # Map to DataFrame
    df_book_ids = df[constants.COL_BOOK_ID].to_numpy()
    embeddings_list = []
    for book_id in df_book_ids:
        if book_id in embeddings_dict:
            embeddings_list.append(embeddings_dict[book_id])
        else:
            embeddings_list.append(np.zeros(config.BERT_EMBEDDING_DIM))

    embeddings_array = np.array(embeddings_list)
    bert_feature_names = [f"bert_{i}" for i in range(config.BERT_EMBEDDING_DIM)]
    bert_df = pd.DataFrame(embeddings_array, columns=bert_feature_names, index=df.index)
    
    df_with_bert = pd.concat([df.reset_index(drop=True), bert_df.reset_index(drop=True)], axis=1)
    print(f"  Added {len(bert_feature_names)} BERT features")
    
    return df_with_bert


def add_clustering_features(df: pd.DataFrame, train_df: pd.DataFrame, book_genres_df: pd.DataFrame) -> pd.DataFrame:
    """NEW: Adds book clustering and user profiling features.
    
    Creates content-based book clusters and user cluster preferences.
    This is the key enhancement for better segmentation.
    """
    print("\n" + "="*70)
    print("CLUSTERING & SEGMENTATION MODULE")
    print("="*70)
    
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    cluster_model_path = config.MODEL_DIR / "book_cluster_model.pkl"
    pca_model_path = config.MODEL_DIR / "pca_model.pkl"
    
    # Extract BERT features for clustering
    bert_cols = [col for col in df.columns if col.startswith("bert_")]
    
    if not bert_cols:
        print("⚠ WARNING: No BERT features found. Clustering requires BERT embeddings!")
        print("  Adding dummy cluster features...")
        df['book_content_cluster'] = 0
        df['user_cluster_affinity'] = 0.0
        return df
    
    print(f"✓ Found {len(bert_cols)} BERT features for clustering")
    
    # Get unique books with their BERT embeddings
    book_features_df = df[[constants.COL_BOOK_ID] + bert_cols].drop_duplicates(subset=[constants.COL_BOOK_ID])
    book_ids = book_features_df[constants.COL_BOOK_ID].values
    bert_embeddings = book_features_df[bert_cols].values
    
    print(f"✓ Processing {len(book_ids):,} unique books")
    
    # Apply PCA for dimensionality reduction (makes clustering faster and more stable)
    if config.USE_PCA_FOR_CLUSTERING:
        if pca_model_path.exists():
            print(f"  Loading PCA model from {pca_model_path}")
            pca = joblib.load(pca_model_path)
        else:
            print(f"  Fitting PCA: {len(bert_cols)} -> {config.PCA_COMPONENTS} dimensions")
            pca = PCA(n_components=config.PCA_COMPONENTS, random_state=config.CLUSTERING_RANDOM_STATE)
            pca.fit(bert_embeddings)
            joblib.dump(pca, pca_model_path)
            print(f"  ✓ PCA variance explained: {pca.explained_variance_ratio_.sum():.3f}")
        
        bert_embeddings_reduced = pca.transform(bert_embeddings)
    else:
        bert_embeddings_reduced = bert_embeddings
    
    # Normalize features for better clustering
    scaler = StandardScaler()
    bert_embeddings_normalized = scaler.fit_transform(bert_embeddings_reduced)
    
    # Perform MiniBatchKMeans clustering
    if cluster_model_path.exists():
        print(f"  Loading cluster model from {cluster_model_path}")
        kmeans = joblib.load(cluster_model_path)
    else:
        print(f"  Training MiniBatchKMeans with {config.BOOK_CLUSTERS_COUNT} clusters...")
        kmeans = MiniBatchKMeans(
            n_clusters=config.BOOK_CLUSTERS_COUNT,
            random_state=config.CLUSTERING_RANDOM_STATE,
            batch_size=1000,
            max_iter=100,
            n_init=10,
            verbose=0
        )
        kmeans.fit(bert_embeddings_normalized)
        joblib.dump(kmeans, cluster_model_path)
        print(f"  ✓ Clustering complete (inertia: {kmeans.inertia_:.2f})")
    
    # Assign cluster labels to books
    cluster_labels = kmeans.predict(bert_embeddings_normalized)
    book_to_cluster = dict(zip(book_ids, cluster_labels))
    
    # Add book cluster feature
    df['book_content_cluster'] = df[constants.COL_BOOK_ID].map(book_to_cluster).fillna(-1).astype('int16')
    
    # Calculate cluster statistics
    cluster_counts = pd.Series(cluster_labels).value_counts().sort_index()
    print(f"\n  Cluster distribution:")
    print(f"    Min size: {cluster_counts.min()}")
    print(f"    Max size: {cluster_counts.max()}")
    print(f"    Mean size: {cluster_counts.mean():.1f}")
    
    # USER PROFILING: Calculate user's affinity to each cluster
    print("\n  Computing user cluster profiles...")
    
    # For each user in train, find their interaction clusters
    train_with_clusters = train_df.copy()
    train_with_clusters['book_cluster'] = train_with_clusters[constants.COL_BOOK_ID].map(book_to_cluster).fillna(-1).astype('int16')
    
    # Calculate user's cluster preferences (weighted by relevance)
    user_cluster_stats = {}
    
    for user_id in tqdm(train_with_clusters[constants.COL_USER_ID].unique(), desc="User profiling"):
        user_data = train_with_clusters[train_with_clusters[constants.COL_USER_ID] == user_id]
        
        # Count interactions per cluster, weighted by relevance
        cluster_weights = user_data.groupby('book_cluster')[config.TARGET].agg(['sum', 'count']).to_dict('index')
        
        # Store dominant clusters and affinity scores
        user_cluster_stats[user_id] = {
            'clusters': cluster_weights,
            'total_interactions': len(user_data)
        }
    
    # For each row in df, calculate user's affinity to the book's cluster
    def get_user_cluster_affinity(row):
        user_id = row[constants.COL_USER_ID]
        book_cluster = row['book_content_cluster']
        
        if user_id not in user_cluster_stats or book_cluster == -1:
            return 0.0
        
        user_stats = user_cluster_stats[user_id]
        cluster_info = user_stats['clusters'].get(book_cluster, {'sum': 0, 'count': 0})
        
        # Affinity score: (weighted sum) / (total interactions)
        if user_stats['total_interactions'] > 0:
            return cluster_info['sum'] / user_stats['total_interactions']
        return 0.0
    
    df['user_cluster_affinity'] = df.apply(get_user_cluster_affinity, axis=1).astype('float32')
    
    # Additional cluster features
    # 1. Cluster popularity (how many interactions this cluster has)
    cluster_popularity = train_with_clusters.groupby('book_cluster').size().to_dict()
    df['cluster_popularity'] = df['book_content_cluster'].map(cluster_popularity).fillna(0).astype('int32')
    
    # 2. Cluster average relevance
    cluster_avg_relevance = train_with_clusters.groupby('book_cluster')[config.TARGET].mean().to_dict()
    df['cluster_avg_relevance'] = df['book_content_cluster'].map(cluster_avg_relevance).fillna(0).astype('float32')
    
    # 3. User's cluster diversity (how many different clusters user interacted with)
    user_cluster_diversity = train_with_clusters.groupby(constants.COL_USER_ID)['book_cluster'].nunique().to_dict()
    df['user_cluster_diversity'] = df[constants.COL_USER_ID].map(user_cluster_diversity).fillna(0).astype('int16')
    
    print(f"\n✓ Clustering features added:")
    print(f"  • book_content_cluster: Book's thematic cluster (0-{config.BOOK_CLUSTERS_COUNT-1})")
    print(f"  • user_cluster_affinity: User's preference for book's cluster")
    print(f"  • cluster_popularity: Total interactions in cluster")
    print(f"  • cluster_avg_relevance: Average relevance in cluster")
    print(f"  • user_cluster_diversity: User's cluster exploration")
    print("="*70 + "\n")
    
    return df


def handle_missing_values(df: pd.DataFrame, train_df: pd.DataFrame) -> pd.DataFrame:
    """Enhanced missing value handling."""
    print("Handling missing values...")
    
    global_mean = train_df[config.TARGET].mean()
    age_median = df[constants.COL_AGE].median()
    
    df[constants.COL_AGE] = df[constants.COL_AGE].fillna(age_median)
    
    # Fill aggregate features
    agg_features = [
        constants.F_USER_MEAN_RATING,
        constants.F_BOOK_MEAN_RATING,
        constants.F_AUTHOR_MEAN_RATING,
    ]
    for feat in agg_features:
        if feat in df.columns:
            df[feat] = df[feat].fillna(global_mean)
    
    count_features = [
        constants.F_USER_RATINGS_COUNT,
        constants.F_BOOK_RATINGS_COUNT,
        'user_rating_std',
        'book_rating_std',
        'author_book_count',
    ]
    for feat in count_features:
        if feat in df.columns:
            df[feat] = df[feat].fillna(0)
    
    df[constants.COL_AVG_RATING] = df[constants.COL_AVG_RATING].fillna(global_mean)
    df[constants.F_BOOK_GENRES_COUNT] = df[constants.F_BOOK_GENRES_COUNT].fillna(0)
    
    # Fill text features
    tfidf_cols = [col for col in df.columns if col.startswith("tfidf_")]
    for col in tfidf_cols:
        df[col] = df[col].fillna(0.0)
    
    bert_cols = [col for col in df.columns if col.startswith("bert_")]
    for col in bert_cols:
        df[col] = df[col].fillna(0.0)
    
    # Fill clustering features
    cluster_features = ['genre_diversity_score', 'user_cluster_affinity', 
                       'cluster_popularity', 'cluster_avg_relevance', 'user_cluster_diversity']
    for feat in cluster_features:
        if feat in df.columns:
            df[feat] = df[feat].fillna(0)
    
    # Categorical features
    for col in config.CAT_FEATURES:
        if col in df.columns:
            if df[col].dtype.name in ("category", "object") and df[col].isna().any():
                df[col] = df[col].astype(str).fillna(constants.MISSING_CAT_VALUE).astype("category")
            elif pd.api.types.is_numeric_dtype(df[col].dtype) and df[col].isna().any():
                df[col] = df[col].fillna(constants.MISSING_NUM_VALUE)
    
    return df


def create_features(
    df: pd.DataFrame,
    book_genres_df: pd.DataFrame,
    descriptions_df: pd.DataFrame,
    include_aggregates: bool = False,
    include_bert: bool = True,
    include_clustering: bool = False,
) -> pd.DataFrame:
    """Enhanced feature engineering pipeline with clustering.
    
    Args:
        df: Merged DataFrame
        book_genres_df: Book-genre mapping
        descriptions_df: Book descriptions
        include_aggregates: Whether to compute aggregate features
        include_bert: Whether to compute BERT embeddings
        include_clustering: NEW - Whether to perform clustering
    """
    print("\n" + "="*70)
    print("ENHANCED FEATURE ENGINEERING PIPELINE")
    print("="*70 + "\n")
    
    train_df = df[df[constants.COL_SOURCE] == constants.VAL_SOURCE_TRAIN].copy()
    
    # Step 1: Interaction features
    df = add_interaction_feature(df, train_df)
    
    # Step 2: Genre features (enhanced)
    df = add_genre_features(df, book_genres_df)
    
    # Step 3: Text features
    df = add_text_features(df, train_df, descriptions_df)
    
    # Step 4: BERT embeddings (required for clustering)
    if include_bert:
        df = add_bert_features(df, train_df, descriptions_df)
    else:
        print("⚠ BERT features disabled")
    
    # Step 5: CLUSTERING (NEW - most important enhancement)
    if include_clustering:
        if include_bert:
            df = add_clustering_features(df, train_df, book_genres_df)
        else:
            print("⚠ Clustering skipped (requires BERT features)")
    
    # Step 6: Aggregates (optional, computed during training)
    if include_aggregates:
        df = add_aggregate_features(df, train_df)
    
    # Step 7: Handle missing values
    df = handle_missing_values(df, train_df)
    
    # Step 8: Convert categoricals
    for col in config.CAT_FEATURES:
        if col in df.columns:
            df[col] = df[col].astype("category")
    
    print("\n✅ Feature engineering complete!")
    print(f"   Total features: {len(df.columns)}")
    
    return df
