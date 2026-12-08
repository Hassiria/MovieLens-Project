"""Testes unitários para o cálculo de métricas Precision, Recall, NDCG, MAE e MSE."""

from __future__ import annotations

import pandas as pd
import pytest

from movielens_rec.evaluation.metrics import compute_metrics, compute_ranking_metrics


def test_ranking_metrics_perfect_ordering() -> None:
    # Usuário 1 tem 2 filmes relevantes (notas 5 e 4) ranqueados no topo
    df = pd.DataFrame(
        [
            (1, 101, 5.0, 4.9),
            (1, 102, 4.0, 4.5),
            (1, 103, 2.0, 2.1),
            (1, 104, 1.0, 1.2),
        ],
        columns=["user_id", "movie_id", "rating", "predicted_rating"],
    )

    precision, recall, ndcg = compute_ranking_metrics(df, top_n=2, relevance_threshold=4.0)
    assert precision == pytest.approx(1.0)
    assert recall == pytest.approx(1.0)
    assert ndcg == pytest.approx(1.0)


def test_error_metrics_mae_mse_rmse() -> None:
    df = pd.DataFrame(
        [
            (1, 101, 5.0, 4.0),  # erro = 1.0, erro^2 = 1.0
            (1, 102, 3.0, 1.0),  # erro = 2.0, erro^2 = 4.0
        ],
        columns=["user_id", "movie_id", "rating", "predicted_rating"],
    )

    result = compute_metrics(df, k=10, top_n=2, relevance_threshold=4.0)
    assert result.mae == pytest.approx(1.5)
    assert result.mse == pytest.approx(2.5)
    assert result.rmse == pytest.approx(2.5**0.5)
