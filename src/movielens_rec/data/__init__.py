"""Camada de dados: download, cache Parquet e divisão treino/teste."""

from movielens_rec.data.loader import MovieLensData, download_movielens_1m, load_movielens_1m
from movielens_rec.data.splitter import split_train_test

__all__ = [
    "MovieLensData",
    "download_movielens_1m",
    "load_movielens_1m",
    "split_train_test",
]
