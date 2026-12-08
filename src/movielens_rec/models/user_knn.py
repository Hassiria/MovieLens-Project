"""Recomendador User-Based KNN vetorizado sobre matrizes esparsas (SciPy CSR/CSC).

A matriz de similaridade por cosseno entre usuários é calculada uma única vez
no método ``fit()``. Assim, avaliar múltiplos valores de ``K`` reutiliza a
mesma matriz de similaridade sem nenhum retreinamento redundante.
"""

from __future__ import annotations

import time
import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix, csr_matrix
from sklearn.metrics.pairwise import cosine_similarity


class UserKNNRecommender:
    """Filtragem Colaborativa Baseada em Usuários (User-KNN) com similaridade cosseno."""

    def __init__(self, min_rating: float = 1.0, max_rating: float = 5.0) -> None:
        self.min_rating = float(min_rating)
        self.max_rating = float(max_rating)

        self.user_ids_: np.ndarray | None = None
        self.movie_ids_: np.ndarray | None = None
        self._user_to_idx: dict[int, int] = {}
        self._movie_to_idx: dict[int, int] = {}

        self.train_csr_: csr_matrix | None = None
        self.train_csc_: csc_matrix | None = None
        self.user_means_: np.ndarray | None = None
        self.global_mean_: float = 3.0
        self.similarity_matrix_: np.ndarray | None = None
        self.fit_time_seconds_: float = 0.0

    @property
    def is_fitted(self) -> bool:
        return self.similarity_matrix_ is not None

    @property
    def n_users(self) -> int:
        return 0 if self.user_ids_ is None else len(self.user_ids_)

    @property
    def n_items(self) -> int:
        return 0 if self.movie_ids_ is None else len(self.movie_ids_)

    def fit(self, train_df: pd.DataFrame) -> "UserKNNRecommender":
        """Constrói a matriz esparsa Usuário x Filme e pré-calcula a similaridade cosseno."""
        start_time = time.perf_counter()

        unique_users = np.sort(train_df["user_id"].unique()).astype(np.int32)
        unique_movies = np.sort(train_df["movie_id"].unique()).astype(np.int32)

        self.user_ids_ = unique_users
        self.movie_ids_ = unique_movies
        self._user_to_idx = {int(uid): idx for idx, uid in enumerate(unique_users)}
        self._movie_to_idx = {int(mid): idx for idx, mid in enumerate(unique_movies)}

        u_idx = np.searchsorted(unique_users, train_df["user_id"].to_numpy(dtype=np.int32))
        i_idx = np.searchsorted(unique_movies, train_df["movie_id"].to_numpy(dtype=np.int32))
        ratings = train_df["rating"].to_numpy(dtype=np.float32)

        n_users = len(unique_users)
        n_items = len(unique_movies)

        self.train_csr_ = csr_matrix((ratings, (u_idx, i_idx)), shape=(n_users, n_items), dtype=np.float32)
        self.train_csc_ = self.train_csr_.tocsc()

        self.global_mean_ = float(ratings.mean()) if len(ratings) > 0 else 3.0

        row_sums = np.asarray(self.train_csr_.sum(axis=1)).ravel().astype(np.float32)
        row_counts = np.diff(self.train_csr_.indptr).astype(np.float32)
        self.user_means_ = np.divide(
            row_sums,
            row_counts,
            out=np.full(n_users, self.global_mean_, dtype=np.float32),
            where=row_counts > 0,
        )

        sim = cosine_similarity(self.train_csr_, dense_output=True).astype(np.float32)
        np.fill_diagonal(sim, 0.0)
        self.similarity_matrix_ = sim

        self.fit_time_seconds_ = time.perf_counter() - start_time
        return self

    def _check_is_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError("O recomendador precisa ser treinado com fit() antes de prever.")

    def predict_pairs(
        self,
        user_ids: np.ndarray,
        movie_ids: np.ndarray,
        k: int = 20,
        mean_centered: bool = False,
        min_k: int = 1,
    ) -> np.ndarray:
        """Prevê notas para um vetor de pares (user_id, movie_id) reutilizando a similaridade."""
        self._check_is_fitted()
        assert self.train_csc_ is not None
        assert self.similarity_matrix_ is not None
        assert self.user_means_ is not None

        if k < 1:
            raise ValueError("O número de vizinhos k deve ser >= 1.")

        n_samples = len(user_ids)
        predictions = np.full(n_samples, self.global_mean_, dtype=np.float32)

        u_idx = np.fromiter(
            (self._user_to_idx.get(int(uid), -1) for uid in user_ids),
            dtype=np.int32,
            count=n_samples,
        )
        i_idx = np.fromiter(
            (self._movie_to_idx.get(int(mid), -1) for mid in movie_ids),
            dtype=np.int32,
            count=n_samples,
        )

        # Usuários conhecidos com filmes desconhecidos recebem sua média histórica
        known_user_unknown_item = (u_idx >= 0) & (i_idx < 0)
        predictions[known_user_unknown_item] = self.user_means_[u_idx[known_user_unknown_item]]

        valid_mask = (u_idx >= 0) & (i_idx >= 0)
        valid_positions = np.flatnonzero(valid_mask)
        if len(valid_positions) == 0:
            return np.clip(predictions, self.min_rating, self.max_rating)

        valid_u = u_idx[valid_positions]
        valid_i = i_idx[valid_positions]

        # Agrupa por item para fatiar a matriz de similaridade em blocos vetorizados
        order = np.argsort(valid_i, kind="mergesort")
        sorted_i = valid_i[order]
        sorted_u = valid_u[order]
        sorted_pos = valid_positions[order]

        unique_items, split_indices = np.unique(sorted_i, return_index=True)
        user_groups = np.split(sorted_u, split_indices[1:])
        pos_groups = np.split(sorted_pos, split_indices[1:])

        indptr = self.train_csc_.indptr
        indices = self.train_csc_.indices
        data = self.train_csc_.data
        sim_matrix = self.similarity_matrix_
        user_means = self.user_means_

        for item_col, target_users, target_pos in zip(unique_items, user_groups, pos_groups):
            start, end = indptr[item_col], indptr[item_col + 1]
            if start == end:
                predictions[target_pos] = user_means[target_users]
                continue

            raters = indices[start:end]
            rater_ratings = data[start:end]
            rater_vals = rater_ratings - user_means[raters] if mean_centered else rater_ratings

            sim_sub = sim_matrix[np.ix_(target_users, raters)]
            sim_pos = np.where(sim_sub > 0.0, sim_sub, 0.0)

            n_raters = len(raters)
            if n_raters > k:
                top_idx = np.argpartition(sim_pos, -k, axis=1)[:, -k:]
                rows = np.arange(len(target_users))[:, None]
                top_sims = sim_pos[rows, top_idx]
                top_vals = rater_vals[top_idx]
            else:
                top_sims = sim_pos
                top_vals = np.broadcast_to(rater_vals, sim_pos.shape)

            neighbor_counts = (top_sims > 0.0).sum(axis=1)
            denom = top_sims.sum(axis=1)
            numer = (top_sims * top_vals).sum(axis=1)

            has_estimate = (neighbor_counts >= min_k) & (denom > 0.0)
            ratio = np.divide(numer, denom, out=np.zeros_like(numer), where=has_estimate)
            base = user_means[target_users] if mean_centered else np.zeros(len(target_users), dtype=np.float32)

            fallback = user_means[target_users] if mean_centered else np.full(len(target_users), self.global_mean_, dtype=np.float32)
            item_preds = np.where(has_estimate, base + ratio, fallback)
            predictions[target_pos] = item_preds

        return np.clip(predictions, self.min_rating, self.max_rating)

    def predict_df(
        self,
        test_df: pd.DataFrame,
        k: int = 20,
        mean_centered: bool = False,
        min_k: int = 1,
    ) -> pd.DataFrame:
        """Retorna um DataFrame com user_id, movie_id, rating real e predicted_rating."""
        preds = self.predict_pairs(
            user_ids=test_df["user_id"].to_numpy(dtype=np.int32),
            movie_ids=test_df["movie_id"].to_numpy(dtype=np.int32),
            k=k,
            mean_centered=mean_centered,
            min_k=min_k,
        )
        return pd.DataFrame(
            {
                "user_id": test_df["user_id"].to_numpy(dtype=np.int32),
                "movie_id": test_df["movie_id"].to_numpy(dtype=np.int32),
                "rating": test_df["rating"].to_numpy(dtype=np.float32),
                "predicted_rating": preds,
            }
        )

    def recommend_for_user(
        self,
        user_id: int,
        k: int = 20,
        top_n: int = 10,
        mean_centered: bool = True,
        min_neighbors: int = 3,
    ) -> pd.DataFrame:
        """Gera recomendações Top-N de filmes ainda não vistos por um usuário, com explicabilidade."""
        self._check_is_fitted()
        assert self.train_csr_ is not None
        assert self.train_csc_ is not None
        assert self.similarity_matrix_ is not None
        assert self.user_means_ is not None
        assert self.movie_ids_ is not None

        u_idx = self._user_to_idx.get(int(user_id))
        if u_idx is None:
            raise KeyError(f"Usuário {user_id} não encontrado na base de treinamento.")

        seen_start, seen_end = self.train_csr_.indptr[u_idx], self.train_csr_.indptr[u_idx + 1]
        seen_items = set(self.train_csr_.indices[seen_start:seen_end].tolist())

        sim_u = self.similarity_matrix_[u_idx]
        user_mean = float(self.user_means_[u_idx])
        indptr = self.train_csc_.indptr
        indices = self.train_csc_.indices
        data = self.train_csc_.data
        user_means = self.user_means_

        records: list[dict[str, float | int]] = []
        for item_col in range(self.n_items):
            if item_col in seen_items:
                continue

            start, end = indptr[item_col], indptr[item_col + 1]
            if start == end:
                continue

            raters = indices[start:end]
            sims = sim_u[raters]
            pos_mask = sims > 0.0
            n_pos = int(pos_mask.sum())
            if n_pos < min_neighbors:
                continue

            pos_sims = sims[pos_mask]
            pos_raters = raters[pos_mask]
            pos_ratings = data[start:end][pos_mask]

            if n_pos > k:
                top_idx = np.argpartition(pos_sims, -k)[-k:]
                top_sims = pos_sims[top_idx]
                top_raters = pos_raters[top_idx]
                top_ratings = pos_ratings[top_idx]
            else:
                top_sims = pos_sims
                top_raters = pos_raters
                top_ratings = pos_ratings

            denom = float(top_sims.sum())
            if denom <= 0.0:
                continue

            if mean_centered:
                vals = top_ratings - user_means[top_raters]
                est = user_mean + float(np.dot(top_sims, vals)) / denom
            else:
                est = float(np.dot(top_sims, top_ratings)) / denom

            est = float(np.clip(est, self.min_rating, self.max_rating))
            records.append(
                {
                    "movie_id": int(self.movie_ids_[item_col]),
                    "predicted_rating": est,
                    "neighbors_count": int(len(top_sims)),
                    "neighbors_avg_rating": float(top_ratings.mean()),
                }
            )

        if not records:
            return pd.DataFrame(
                columns=["movie_id", "predicted_rating", "neighbors_count", "neighbors_avg_rating"]
            )

        recs_df = pd.DataFrame(records)
        recs_df = recs_df.sort_values(
            by=["predicted_rating", "neighbors_count", "neighbors_avg_rating"],
            ascending=[False, False, False],
        ).head(top_n)

        return recs_df.reset_index(drop=True)
