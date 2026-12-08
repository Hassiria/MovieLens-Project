"""Orquestrador de experimentos com cache de previsões por (K, mean_centered)."""

from __future__ import annotations

import time
from collections.abc import Sequence

import pandas as pd

from movielens_rec.evaluation.metrics import EvaluationMetrics, compute_metrics
from movielens_rec.models.user_knn import UserKNNRecommender


class ExperimentRunner:
    """Executa e compara experimentos reutilizando previsões já computadas.

    Se o usuário alterar apenas ``top_n`` ou ``relevance_threshold`` mantendo
    o mesmo ``k`` e ``mean_centered``, as previsões são recuperadas do cache
    e apenas o cálculo de ranking é reexecutado em milissegundos.
    """

    def __init__(self, recommender: UserKNNRecommender, test_df: pd.DataFrame) -> None:
        self.recommender = recommender
        self.test_df = test_df
        self._predictions_cache: dict[tuple[int, bool], pd.DataFrame] = {}

    def get_predictions(self, k: int, mean_centered: bool = False) -> tuple[pd.DataFrame, bool]:
        """Retorna (predictions_df, cache_hit) para a combinação (k, mean_centered)."""
        cache_key = (int(k), bool(mean_centered))
        if cache_key in self._predictions_cache:
            return self._predictions_cache[cache_key], True

        preds_df = self.recommender.predict_df(
            self.test_df,
            k=k,
            mean_centered=mean_centered,
        )
        self._predictions_cache[cache_key] = preds_df
        return preds_df, False

    def evaluate(
        self,
        k: int,
        top_n: int = 10,
        relevance_threshold: float = 4.0,
        mean_centered: bool = False,
    ) -> EvaluationMetrics:
        """Avalia uma configuração específica aproveitando o cache de previsões."""
        start_time = time.perf_counter()
        preds_df, _ = self.get_predictions(k=k, mean_centered=mean_centered)
        elapsed = time.perf_counter() - start_time

        metrics = compute_metrics(
            preds_df,
            k=k,
            top_n=top_n,
            relevance_threshold=relevance_threshold,
            mean_centered=mean_centered,
            elapsed_seconds=elapsed,
        )
        # Inclui o tempo total (previsão + métricas)
        total_elapsed = time.perf_counter() - start_time
        return EvaluationMetrics(
            **{**metrics.to_dict(), "elapsed_seconds": total_elapsed}
        )

    def compare_k_values(
        self,
        k_values: Sequence[int] = (5, 10, 20, 30, 40),
        top_n: int = 10,
        relevance_threshold: float = 4.0,
        mean_centered: bool = False,
    ) -> pd.DataFrame:
        """Executa e consolida a comparação entre diferentes quantidades de vizinhos K."""
        rows = [
            self.evaluate(
                k=k,
                top_n=top_n,
                relevance_threshold=relevance_threshold,
                mean_centered=mean_centered,
            ).to_dict()
            for k in k_values
        ]
        return pd.DataFrame(rows)

    def clear_cache(self) -> None:
        self._predictions_cache.clear()
