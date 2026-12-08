"""Testes unitários para o motor UserKNNRecommender e o ExperimentRunner."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from movielens_rec.data.splitter import split_train_test
from movielens_rec.evaluation.runner import ExperimentRunner
from movielens_rec.models.user_knn import UserKNNRecommender


def _build_synthetic_ratings() -> pd.DataFrame:
    """Base sintética onde usuários 1 e 2 têm gostos idênticos e usuário 3 oposto."""
    rows = [
        # Usuário 1 gosta dos filmes 10 e 20, não gosta do 30
        (1, 10, 5.0),
        (1, 20, 5.0),
        (1, 30, 1.0),
        # Usuário 2 tem padrão quase idêntico ao 1 e avaliou o filme 40 com 5.0
        (2, 10, 5.0),
        (2, 20, 4.0),
        (2, 30, 1.0),
        (2, 40, 5.0),
        # Usuário 3 tem padrão oposto e avaliou o filme 40 com 1.0
        (3, 10, 1.0),
        (3, 20, 1.0),
        (3, 30, 5.0),
        (3, 40, 1.0),
    ]
    return pd.DataFrame(rows, columns=["user_id", "movie_id", "rating"])


def test_user_knn_predicts_closer_to_similar_neighbor() -> None:
    train_df = _build_synthetic_ratings()
    model = UserKNNRecommender().fit(train_df)

    # Com k=1, o vizinho mais similar ao usuário 1 é o usuário 2 (que deu 5.0 ao filme 40)
    pred = model.predict_pairs(
        user_ids=np.array([1], dtype=np.int32),
        movie_ids=np.array([40], dtype=np.int32),
        k=1,
        mean_centered=False,
    )
    assert pred[0] == pytest.approx(5.0, abs=1e-4)

    # Com mean_centered=True, também deve prever nota alta para o filme 40
    pred_centered = model.predict_pairs(
        user_ids=np.array([1], dtype=np.int32),
        movie_ids=np.array([40], dtype=np.int32),
        k=1,
        mean_centered=True,
    )
    assert pred_centered[0] > 4.5


def test_user_knn_handles_unknown_user_and_item_gracefully() -> None:
    train_df = _build_synthetic_ratings()
    model = UserKNNRecommender().fit(train_df)

    preds = model.predict_pairs(
        user_ids=np.array([999, 1], dtype=np.int32),
        movie_ids=np.array([10, 999], dtype=np.int32),
        k=2,
    )
    assert preds[0] == pytest.approx(model.global_mean_, abs=1e-4)
    assert preds[1] == pytest.approx(float(model.user_means_[0]), abs=1e-4)


def test_recommend_for_user_excludes_seen_movies() -> None:
    train_df = _build_synthetic_ratings()
    model = UserKNNRecommender().fit(train_df)

    recs = model.recommend_for_user(user_id=1, k=2, top_n=5, mean_centered=True, min_neighbors=1)
    assert list(recs["movie_id"]) == [40]
    assert recs.loc[0, "neighbors_count"] >= 1


def test_experiment_runner_caches_predictions_when_top_n_changes() -> None:
    train_df = _build_synthetic_ratings()
    test_df = pd.DataFrame([(1, 40, 5.0), (2, 10, 5.0)], columns=["user_id", "movie_id", "rating"])

    model = UserKNNRecommender().fit(train_df)
    runner = ExperimentRunner(model, test_df)

    _, hit_first = runner.get_predictions(k=2, mean_centered=False)
    _, hit_second = runner.get_predictions(k=2, mean_centered=False)
    assert hit_first is False
    assert hit_second is True

    m1 = runner.evaluate(k=2, top_n=1, relevance_threshold=4.0)
    m2 = runner.evaluate(k=2, top_n=2, relevance_threshold=3.0)
    assert m1.mae == pytest.approx(m2.mae)
    assert m1.mse == pytest.approx(m2.mse)


def test_split_train_test_preserves_80_20_ratio() -> None:
    rng = np.random.default_rng(42)
    rows = [(u, m, float(rng.integers(1, 6))) for u in range(1, 11) for m in range(1, 21)]
    df = pd.DataFrame(rows, columns=["user_id", "movie_id", "rating"])

    train_df, test_df = split_train_test(df, test_size=0.20, random_state=42, stratify_by_user=True)
    assert len(train_df) == 160
    assert len(test_df) == 40
    assert set(train_df["user_id"]) == set(test_df["user_id"])
