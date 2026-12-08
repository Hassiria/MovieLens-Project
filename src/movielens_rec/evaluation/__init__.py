"""Camada de avaliação: métricas de erro, ranking e runner de experimentos."""

from movielens_rec.evaluation.metrics import EvaluationMetrics, compute_metrics, compute_ranking_metrics
from movielens_rec.evaluation.runner import ExperimentRunner

__all__ = [
    "EvaluationMetrics",
    "ExperimentRunner",
    "compute_metrics",
    "compute_ranking_metrics",
]
