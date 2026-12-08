"""Divisão reprodutível da base em treinamento (80%) e teste (20%)."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split


def split_train_test(
    ratings: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
    stratify_by_user: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Divide as avaliações em conjuntos de treinamento e teste.

    Quando ``stratify_by_user=True`` e todos os usuários possuem pelo menos 2
    avaliações (caso do MovieLens 1M, onde o mínimo é 20), preserva a proporção
    80/20 dentro do histórico de cada usuário, evitando cold-start artificial.
    """
    stratify_col = None
    if stratify_by_user and "user_id" in ratings.columns:
        user_counts = ratings["user_id"].value_counts()
        if (user_counts >= 2).all():
            stratify_col = ratings["user_id"]

    train_df, test_df = train_test_split(
        ratings,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_col,
    )

    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)
