"""
Анализ важности признаков для отладки и улучшения модели.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.inspection import permutation_importance

from . import config


def plot_feature_importance(model: lgb.Booster, feature_names: list, top_n: int = 30):
    """Визуализация важности признаков LightGBM."""
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importance(importance_type='gain')
    })
    
    importance_df = importance_df.sort_values('importance', ascending=False).head(top_n)
    
    plt.figure(figsize=(10, 12))
    bars = plt.barh(range(len(importance_df)), importance_df['importance'])
    plt.yticks(range(len(importance_df)), importance_df['feature'])
    plt.xlabel('Feature Importance (Gain)')
    plt.title(f'Top {top_n} Feature Importance')
    plt.gca().invert_yaxis()
    
    # Добавляем значения на график
    for i, (bar, importance) in enumerate(zip(bars, importance_df['importance'])):
        plt.text(bar.get_width() + bar.get_width() * 0.01, 
                bar.get_y() + bar.get_height()/2, 
                f'{importance:.1f}', 
                ha='left', va='center')
    
    plt.tight_layout()
    plt.savefig(config.MODEL_DIR / 'feature_importance.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    return importance_df


def analyze_feature_correlations(df: pd.DataFrame, target_col: str = 'relevance'):
    """Анализ корреляций признаков с целевой переменной."""
    # Вычисляем корреляции только с числовыми признаками
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if target_col in numeric_cols:
        correlations = df[numeric_cols].corr()[target_col].sort_values(ascending=False)
        
        plt.figure(figsize=(10, 8))
        correlations.drop(target_col).head(20).plot(kind='barh')
        plt.xlabel('Correlation with Target')
        plt.title('Top 20 Features Correlated with Target')
        plt.tight_layout()
        plt.savefig(config.MODEL_DIR / 'feature_correlations.png', dpi=150, bbox_inches='tight')
        plt.show()
        
        return correlations


def calculate_permutation_importance(model, X_val, y_val, feature_names, n_repeats: int = 5):
    """Вычисляет пермутационную важность признаков."""
    print("Calculating permutation importance...")
    
    # Для мультиклассовой классификации
    result = permutation_importance(
        model, X_val, y_val,
        n_repeats=n_repeats,
        random_state=config.RANDOM_STATE,
        n_jobs=-1
    )
    
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance_mean': result.importances_mean,
        'importance_std': result.importances_std
    })
    
    importance_df = importance_df.sort_values('importance_mean', ascending=False)
    
    # Визуализация
    plt.figure(figsize=(10, 12))
    top_n = min(30, len(importance_df))
    top_features = importance_df.head(top_n)
    
    y_pos = np.arange(top_n)
    plt.barh(y_pos, top_features['importance_mean'])
    plt.yticks(y_pos, top_features['feature'])
    plt.xlabel('Permutation Importance')
    plt.title(f'Top {top_n} Permutation Importance')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(config.MODEL_DIR / 'permutation_importance.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    return importance_df