"""
Модуль для аугментации данных и создания дополнительных примеров.
"""

import pandas as pd
import numpy as np
from typing import List, Dict
from sklearn.utils import shuffle

from . import constants


class DataAugmentor:
    """Класс для аугментации обучающих данных."""
    
    def __init__(self, negative_sampling_ratio: float = 3.0):
        self.negative_sampling_ratio = negative_sampling_ratio
        
    def augment_with_negatives(self, train_df: pd.DataFrame, all_book_ids: List[int]) -> pd.DataFrame:
        """Добавляет негативные примеры для балансировки классов."""
        print("Augmenting data with negative samples...")
        
        # Положительные примеры (has_read=1)
        positive_samples = train_df[train_df[constants.COL_HAS_READ] == 1].copy()
        
        # Создаем негативные примеры
        augmented_samples = []
        
        for user_id in train_df[constants.COL_USER_ID].unique():
            user_books = set(train_df[train_df[constants.COL_USER_ID] == user_id][constants.COL_BOOK_ID])
            
            # Книги, с которыми пользователь не взаимодействовал
            available_negatives = list(set(all_book_ids) - user_books)
            
            if len(available_negatives) > 0:
                # Выбираем случайные негативные примеры
                n_negatives = min(
                    int(len(user_books) * self.negative_sampling_ratio),
                    len(available_negatives)
                )
                
                selected_negatives = np.random.choice(
                    available_negatives, 
                    size=n_negatives, 
                    replace=False
                )
                
                # Создаем негативные записи
                for book_id in selected_negatives:
                    augmented_samples.append({
                        constants.COL_USER_ID: user_id,
                        constants.COL_BOOK_ID: book_id,
                        constants.COL_HAS_READ: 0,
                        constants.COL_RELEVANCE: 0,  # cold candidate
                        constants.COL_TIMESTAMP: pd.Timestamp.now()  # текущее время
                    })
        
        # Создаем датафрейм с аугментированными данными
        if augmented_samples:
            augmented_df = pd.DataFrame(augmented_samples)
            
            # Объединяем с исходными данными
            result_df = pd.concat([train_df, augmented_df], ignore_index=True)
            
            print(f"  - Added {len(augmented_df):,} negative samples")
            print(f"  - Total samples: {len(result_df):,}")
            
            # Перемешиваем данные
            result_df = shuffle(result_df, random_state=42)
            
            return result_df
        
        return train_df
    
    def create_hard_negatives(self, train_df: pd.DataFrame, predictions_df: pd.DataFrame) -> pd.DataFrame:
        """Создает hard negative examples на основе предсказаний модели."""
        print("Creating hard negative examples...")
        
        # Находим книги, которые модель считает релевантными, но пользователь не взаимодействовал с ними
        hard_negatives = []
        
        for user_id in predictions_df[constants.COL_USER_ID].unique():
            user_predictions = predictions_df[predictions_df[constants.COL_USER_ID] == user_id]
            
            # Сортируем по убыванию вероятности
            user_predictions = user_predictions.sort_values('prediction', ascending=False)
            
            # Берем топ-N книг, которые не были в обучающих данных
            user_books = set(train_df[train_df[constants.COL_USER_ID] == user_id][constants.COL_BOOK_ID])
            candidate_books = user_predictions[~user_predictions[constants.COL_BOOK_ID].isin(user_books)]
            
            # Берем топ-K как hard negatives
            top_k = min(5, len(candidate_books))
            hard_candidates = candidate_books.head(top_k)
            
            for _, row in hard_candidates.iterrows():
                hard_negatives.append({
                    constants.COL_USER_ID: user_id,
                    constants.COL_BOOK_ID: row[constants.COL_BOOK_ID],
                    constants.COL_HAS_READ: 0,
                    constants.COL_RELEVANCE: 0,
                    constants.COL_TIMESTAMP: pd.Timestamp.now()
                })
        
        if hard_negatives:
            hard_df = pd.DataFrame(hard_negatives)
            result_df = pd.concat([train_df, hard_df], ignore_index=True)
            
            print(f"  - Added {len(hard_df):,} hard negative samples")
            return shuffle(result_df, random_state=42)
        
        return train_df