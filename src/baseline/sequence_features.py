"""
Модуль для создания последовательностных признаков и работы с историей пользователей.
"""

import numpy as np
import pandas as pd
from collections import defaultdict
from typing import Dict, List, Tuple
from sklearn.preprocessing import LabelEncoder

from . import constants


class SequenceFeatureExtractor:
    """Класс для извлечения признаков из последовательностей взаимодействий."""
    
    def __init__(self, max_sequence_length: int = 50):
        self.max_sequence_length = max_sequence_length
        self.user_sequences = {}
        self.book_encoder = LabelEncoder()
        
    def fit(self, train_df: pd.DataFrame) -> 'SequenceFeatureExtractor':
        """Создает последовательности для пользователей."""
        # Сортируем по времени
        train_df = train_df.sort_values([constants.COL_USER_ID, constants.COL_TIMESTAMP])
        
        # Кодируем book_id для экономии памяти
        all_book_ids = train_df[constants.COL_BOOK_ID].unique()
        self.book_encoder.fit(all_book_ids)
        
        # Создаем последовательности для каждого пользователя
        for user_id, group in train_df.groupby(constants.COL_USER_ID, observed=True):
            # Кодируем book_id
            book_ids = self.book_encoder.transform(group[constants.COL_BOOK_ID].values)
            
            # Сохраняем последовательность
            self.user_sequences[user_id] = {
                'book_ids': book_ids[-self.max_sequence_length:],
                'has_read': group[constants.COL_HAS_READ].values[-self.max_sequence_length:],
                'timestamps': group[constants.COL_TIMESTAMP].values[-self.max_sequence_length:],
                'sequence_length': min(len(group), self.max_sequence_length)
            }
        
        return self
    
    def get_user_sequence_features(self, user_id: int, book_id: int) -> Dict:
        """Извлекает признаки из последовательности пользователя для конкретной книги."""
        features = {}
        
        if user_id not in self.user_sequences:
            # Если пользователя нет в обучающей выборке
            features['user_in_train'] = 0
            features['sequence_length'] = 0
            features['last_interaction_type'] = -1
            features['book_in_user_history'] = 0
            features['days_since_last_interaction'] = 365  # большое значение
            return features
        
        seq_data = self.user_sequences[user_id]
        features['user_in_train'] = 1
        features['sequence_length'] = seq_data['sequence_length']
        
        # Тип последнего взаимодействия
        if seq_data['sequence_length'] > 0:
            features['last_interaction_type'] = seq_data['has_read'][-1]
        else:
            features['last_interaction_type'] = -1
        
        # Проверяем, есть ли книга в истории пользователя
        book_encoded = self.book_encoder.transform([book_id])[0] if book_id in self.book_encoder.classes_ else -1
        features['book_in_user_history'] = 1 if book_encoded in seq_data['book_ids'] else 0
        
        # Время с последнего взаимодействия (если есть timestamp)
        if seq_data['sequence_length'] > 0 and len(seq_data['timestamps']) > 0:
            last_timestamp = pd.Timestamp(seq_data['timestamps'][-1])
            features['days_since_last_interaction'] = (pd.Timestamp.now() - last_timestamp).days
        else:
            features['days_since_last_interaction'] = 365
        
        # Статистика по последовательности
        if seq_data['sequence_length'] > 0:
            features['read_ratio_in_history'] = np.mean(seq_data['has_read'])
            features['recent_read_ratio'] = np.mean(seq_data['has_read'][-10:]) if len(seq_data['has_read']) >= 10 else np.mean(seq_data['has_read'])
        else:
            features['read_ratio_in_history'] = 0
            features['recent_read_ratio'] = 0
        
        return features
    
    def get_all_sequence_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Добавляет последовательностные признаки к датафрейму."""
        print("Adding sequence features...")
        
        features_list = []
        for idx, row in df.iterrows():
            user_id = row[constants.COL_USER_ID]
            book_id = row[constants.COL_BOOK_ID]
            
            features = self.get_user_sequence_features(user_id, book_id)
            features_list.append(features)
        
        # Создаем датафрейм с новыми признаками
        features_df = pd.DataFrame(features_list, index=df.index)
        
        # Объединяем с исходным датафреймом
        result_df = pd.concat([df, features_df], axis=1)
        
        print(f"  - Added {len(features_df.columns)} sequence features")
        return result_df


def create_user_item_matrix(train_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Создает разреженную матрицу пользователь-книга."""
    from scipy import sparse
    
    # Создаем маппинги для user_id и book_id
    user_ids = train_df[constants.COL_USER_ID].unique()
    book_ids = train_df[constants.COL_BOOK_ID].unique()
    
    user_to_idx = {user_id: idx for idx, user_id in enumerate(user_ids)}
    book_to_idx = {book_id: idx for idx, book_id in enumerate(book_ids)}
    
    # Создаем матрицу взаимодействий
    rows = train_df[constants.COL_USER_ID].map(user_to_idx)
    cols = train_df[constants.COL_BOOK_ID].map(book_to_idx)
    data = train_df[constants.COL_HAS_READ].values  # или rating, если нужно
    
    interaction_matrix = sparse.csr_matrix(
        (data, (rows, cols)),
        shape=(len(user_ids), len(book_ids))
    )
    
    # Возвращаем матрицу и маппинги
    return interaction_matrix, user_to_idx, book_to_idx