"""Cálculo das métricas de avaliação: Precision@N, Recall@N, NDCG@N, MAE, MSE e RMSE."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


@dataclass(frozen=True)
class EvaluationMetrics:
    """Resultado consolidado de um experimento de avaliação."""

    k: int
    top_n: int
    relevance_threshold: float
    mean_centered: bool
    precision: float
    recall: float
    ndcg: float
    mae: float
    mse: float
    rmse: float
    elapsed_seconds: float

    def to_dict(self) -> dict[str, int | float | bool]:
        return asdict(self)


def compute_ranking_metrics(
    predictions_df: pd.DataFrame,
    top_n: int = 10,
    relevance_threshold: float = 4.0,
) -> tuple[float, float, float]:
    """Calcula Precision@N, Recall@N e NDCG@N médios por usuário."""
    if predictions_df.empty:
        return 0.0, 0.0, 0.0

    # Ordena por usuário e maior nota prevista (desempate determinístico por movie_id)
    sorted_df = predictions_df.sort_values(
        by=["user_id", "predicted_rating", "movie_id"],
        ascending=[True, False, True],
        kind="mergesort",
    )

    user_ids = sorted_df["user_id"].to_numpy()
    reals = sorted_df["rating"].to_numpy(dtype=np.float32)

    _, split_idx = np.unique(user_ids, return_index=True)
    user_real_groups = np.split(reals, split_idx[1:])

    precisions: list[float] = []
    recalls: list[float] = []
    ndcgs: list[float] = []

    discounts = 1.0 / np.log2(np.arange(2, top_n + 2, dtype=np.float64))

    for user_reals in user_real_groups:
        top_reals = user_reals[:top_n]
        rel_top = (top_reals >= relevance_threshold).astype(np.float64)
        n_rel_top = float(rel_top.sum())
        n_rel_total = float((user_reals >= relevance_threshold).sum())

        precision_u = n_rel_top / len(top_reals) if len(top_reals) > 0 else 0.0
        recall_u = n_rel_top / n_rel_total if n_rel_total > 0.0 else 0.0

        # NDCG@N binário
        k_len = len(rel_top)
        dcg = float(np.dot(rel_top, discounts[:k_len]))
        ideal_hits = int(min(n_rel_total, top_n))
        idcg = float(discounts[:ideal_hits].sum()) if ideal_hits > 0 else 0.0
        ndcg_u = dcg / idcg if idcg > 0.0 else 0.0

        precisions.append(precision_u)
        recalls.append(recall_u)
        ndcgs.append(ndcg_u)

    return (
        float(np.mean(precisions)),
        float(np.mean(recalls)),
        float(np.mean(ndcgs)),
    )


def compute_metrics(
    predictions_df: pd.DataFrame,
    k: int,
    top_n: int = 10,
    relevance_threshold: float = 4.0,
    mean_centered: bool = False,
    elapsed_seconds: float = 0.0,
) -> EvaluationMetrics:
    """Calcula todas as métricas obrigatórias e complementares a partir das previsões."""
    y_true = predictions_df["rating"].to_numpy(dtype=np.float64)
    y_pred = predictions_df["predicted_rating"].to_numpy(dtype=np.float64)

    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))

    precision, recall, ndcg = compute_ranking_metrics(
        predictions_df,
        top_n=top_n,
        relevance_threshold=relevance_threshold,
    )

    return EvaluationMetrics(
        k=k,
        top_n=top_n,
        relevance_threshold=relevance_threshold,
        mean_centered=mean_centered,
        precision=precision,
        recall=recall,
        ndcg=ndcg,
        mae=mae,
        mse=mse,
        rmse=rmse,
        elapsed_seconds=elapsed_seconds,
    )
