"""Download automático, extração e cache em Parquet da base MovieLens 1M."""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import requests

from movielens_rec.config import ProjectConfig


@dataclass(frozen=True)
class MovieLensData:
    """Conjunto estruturado da base MovieLens 1M."""

    ratings: pd.DataFrame
    movies: pd.DataFrame
    users: pd.DataFrame


def download_movielens_1m(config: ProjectConfig | None = None) -> Path:
    """Baixa e extrai o arquivo ml-1m.zip caso ainda não exista localmente."""
    cfg = config or ProjectConfig()
    ratings_path = cfg.extracted_dir / "ratings.dat"

    if ratings_path.exists():
        return cfg.extracted_dir

    cfg.raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = cfg.raw_dir / "ml-1m.zip"

    with requests.get(cfg.dataset_url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with open(zip_path, "wb") as fh:
            for chunk in response.iter_content(chunk_size=1024 * 256):
                if chunk:
                    fh.write(chunk)

    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(cfg.raw_dir)

    return cfg.extracted_dir


def _parse_raw_files(extracted_dir: Path) -> MovieLensData:
    """Lê os arquivos .dat originais com tipos otimizados para memória."""
    ratings = pd.read_csv(
        extracted_dir / "ratings.dat",
        sep="::",
        engine="python",
        encoding="latin-1",
        names=["user_id", "movie_id", "rating", "timestamp"],
        dtype={
            "user_id": "int32",
            "movie_id": "int32",
            "rating": "float32",
            "timestamp": "int64",
        },
    )

    movies = pd.read_csv(
        extracted_dir / "movies.dat",
        sep="::",
        engine="python",
        encoding="latin-1",
        names=["movie_id", "title", "genres"],
        dtype={"movie_id": "int32", "title": "string", "genres": "string"},
    )

    users = pd.read_csv(
        extracted_dir / "users.dat",
        sep="::",
        engine="python",
        encoding="latin-1",
        names=["user_id", "gender", "age", "occupation", "zip_code"],
        dtype={
            "user_id": "int32",
            "gender": "string",
            "age": "int16",
            "occupation": "int16",
            "zip_code": "string",
        },
    )

    return MovieLensData(ratings=ratings, movies=movies, users=users)


def load_movielens_1m(
    config: ProjectConfig | None = None,
    force_rebuild: bool = False,
) -> MovieLensData:
    """Carrega a base MovieLens 1M utilizando cache binário em Parquet.

    Na primeira execução, baixa o arquivo original do GroupLens, faz o parse
    e salva em ``data/processed/*.parquet``. Nas execuções seguintes, carrega
    diretamente do Parquet em ~50 ms.
    """
    cfg = config or ProjectConfig()
    ratings_pq = cfg.processed_dir / "ratings.parquet"
    movies_pq = cfg.processed_dir / "movies.parquet"
    users_pq = cfg.processed_dir / "users.parquet"

    if (
        not force_rebuild
        and ratings_pq.exists()
        and movies_pq.exists()
        and users_pq.exists()
    ):
        return MovieLensData(
            ratings=pd.read_parquet(ratings_pq),
            movies=pd.read_parquet(movies_pq),
            users=pd.read_parquet(users_pq),
        )

    extracted_dir = download_movielens_1m(cfg)
    data = _parse_raw_files(extracted_dir)

    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    data.ratings.to_parquet(ratings_pq, index=False)
    data.movies.to_parquet(movies_pq, index=False)
    data.users.to_parquet(users_pq, index=False)

    return data
