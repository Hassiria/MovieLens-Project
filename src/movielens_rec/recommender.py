"""Fachada de alto nível para experimentos e recomendações reais de filmes."""

from __future__ import annotations

import pandas as pd

from movielens_rec.config import ProjectConfig
from movielens_rec.data.loader import MovieLensData, load_movielens_1m
from movielens_rec.data.splitter import split_train_test
from movielens_rec.evaluation.runner import ExperimentRunner
from movielens_rec.models.user_knn import UserKNNRecommender


class MovieRecommenderService:
    """Agrupa dados, divisão 80/20, modelo treinado e runner de avaliação."""

    def __init__(self, config: ProjectConfig | None = None) -> None:
        self.config = config or ProjectConfig()
        self.data: MovieLensData = load_movielens_1m(self.config)
        self.train_df, self.test_df = split_train_test(
            self.data.ratings,
            test_size=self.config.test_size,
            random_state=self.config.random_state,
            stratify_by_user=True,
        )
        self.model = UserKNNRecommender(
            min_rating=self.config.min_rating,
            max_rating=self.config.max_rating,
        ).fit(self.train_df)
        self.runner = ExperimentRunner(self.model, self.test_df)

    def get_user_history(self, user_id: int, limit: int = 15) -> pd.DataFrame:
        """Retorna os filmes mais bem avaliados pelo usuário no conjunto de treinamento."""
        user_ratings = self.train_df[self.train_df["user_id"] == user_id]
        merged = user_ratings.merge(self.data.movies, on="movie_id", how="left")
        return (
            merged[["movie_id", "title", "genres", "rating"]]
            .sort_values(by=["rating", "title"], ascending=[False, True])
            .head(limit)
            .reset_index(drop=True)
        )

    def recommend_movies(
        self,
        user_id: int,
        k: int = 20,
        top_n: int = 10,
        mean_centered: bool = True,
        min_neighbors: int = 3,
    ) -> pd.DataFrame:
        """Retorna Top-N filmes inéditos recomendados com título, gênero e explicação."""
        recs = self.model.recommend_for_user(
            user_id=user_id,
            k=k,
            top_n=top_n,
            mean_centered=mean_centered,
            min_neighbors=min_neighbors,
        )
        if recs.empty:
            return recs

        merged = recs.merge(self.data.movies, on="movie_id", how="left")
        return merged[
            [
                "movie_id",
                "title",
                "genres",
                "predicted_rating",
                "neighbors_count",
                "neighbors_avg_rating",
            ]
        ]
