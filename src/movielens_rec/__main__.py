"""Execução via linha de comando: python -m movielens_rec."""

from __future__ import annotations

import argparse

from movielens_rec.config import ProjectConfig
from movielens_rec.recommender import MovieRecommenderService


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Executa o pipeline completo MovieLens 1M (80/20 + User-KNN + comparação de K)."
    )
    parser.add_argument(
        "--k-values",
        type=int,
        nargs="+",
        default=[5, 10, 20, 30, 40],
        help="Lista de valores de vizinhos K para comparar.",
    )
    parser.add_argument("--top-n", type=int, default=10, help="Quantidade Top-N para Precision/Recall.")
    parser.add_argument("--threshold", type=float, default=4.0, help="Nota mínima de relevância.")
    parser.add_argument(
        "--mean-centered",
        action="store_true",
        help="Usa User-KNN centralizado na média do usuário (KNNWithMeans).",
    )
    args = parser.parse_args()

    cfg = ProjectConfig()
    print("1. Carregando base MovieLens 1M (com cache Parquet) e dividindo em 80% treino / 20% teste...")
    service = MovieRecommenderService(cfg)

    print(
        f"   Total: {len(service.data.ratings):,} avaliações | "
        f"Treino: {len(service.train_df):,} (80%) | Teste: {len(service.test_df):,} (20%)"
    )
    print(
        f"   Matriz de similaridade ({service.model.n_users}x{service.model.n_users}) "
        f"calculada em {service.model.fit_time_seconds_:.2f}s.\n"
    )

    modo = "User-KNN Centralizado (KNNWithMeans)" if args.mean_centered else "User-KNN Clássico (KNNBasic)"
    print(f"2. Comparando valores de K = {args.k_values} | Modo: {modo}")
    results = service.runner.compare_k_values(
        k_values=args.k_values,
        top_n=args.top_n,
        relevance_threshold=args.threshold,
        mean_centered=args.mean_centered,
    )

    cols = ["k", "precision", "recall", "ndcg", "mae", "mse", "rmse", "elapsed_seconds"]
    print(results[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
