import pandas as pd
import numpy as np
from pathlib import Path

# Load key data files
train_df = pd.read_csv('data/raw/train.csv')
targets_df = pd.read_csv('data/raw/targets.csv')
candidates_df = pd.read_csv('data/raw/candidates.csv')
books_df = pd.read_csv('data/raw/books.csv')

print('=== TRAIN DATA ANALYSIS ===')
print(f'Total interactions: {len(train_df):,}')
print(f'Unique users: {train_df.user_id.nunique():,}')
print(f'Unique books: {train_df.book_id.nunique():,}')

print('\nRead vs Planned:')
print(train_df.has_read.value_counts())

print('\nUsers with most interactions:')
print(train_df.user_id.value_counts().head(10))

print('\nBooks with most interactions:')
print(train_df.book_id.value_counts().head(10))

print('\n=== TARGETS ANALYSIS ===')
print(f'Total target users: {len(targets_df):,} (should match candidates)')

print('\n=== CANDIDATES ANALYSIS ===')
candidates_df['book_count'] = candidates_df.book_id_list.str.split(',').str.len()
print(f'Candidates per user - min: {candidates_df.book_count.min()}, max: {candidates_df.book_count.max()}, mean: {candidates_df.book_count.mean():.1f}')

print(f'\nTotal candidate books across all users: {candidates_df.book_count.sum():,}')

print('\n=== BOOKS ANALYSIS ===')
print(f'Total books in catalog: {len(books_df):,}')

print('\n=== NEGATIVE SAMPLING OPPORTUNITIES ===')
# For each target user, calculate potential negative samples
user_interactions = train_df.groupby('user_id')['book_id'].nunique()
print(f'Average books per user in train: {user_interactions.mean():.1f}')
print(f'Median books per user in train: {user_interactions.median():.1f}')

# Estimate negative samples needed
avg_candidates = candidates_df.book_count.mean()
estimated_negatives_needed = len(targets_df) * (avg_candidates - user_interactions.mean())
print(f'Estimated negatives needed per user: {avg_candidates - user_interactions.mean():.1f}')
print(f'Total estimated negatives needed: {estimated_negatives_needed:,.0f}')

# Analyze what percentage of candidates are "cold" for target users
target_users = set(targets_df.user_id.unique())
train_users_in_targets = target_users.intersection(set(train_df.user_id.unique()))
print(f'\\nTarget users also in train: {len(train_users_in_targets):,}/{len(target_users):,} ({len(train_users_in_targets)/len(target_users)*100:.1f}%)')

# Sample a few users to understand candidate composition
sample_user = candidates_df.iloc[0]
sample_user_id = sample_user.user_id
sample_candidates = [int(x) for x in sample_user.book_id_list.split(',')]
sample_train_books = set(train_df[train_df.user_id == sample_user_id].book_id.unique())

print(f'\\nSample user {sample_user_id}:')
print(f'  Total candidates: {len(sample_candidates)}')
print(f'  Books in train history: {len(sample_train_books.intersection(sample_candidates))}')
print(f'  Cold candidates: {len(sample_candidates) - len(sample_train_books.intersection(sample_candidates))}')



