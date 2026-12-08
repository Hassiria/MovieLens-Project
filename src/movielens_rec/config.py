"""Configurações centralizadas do projeto MovieLens 1M."""

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ProjectConfig:
    """Parâmetros padrão e caminhos multiplataforma do projeto."""

    dataset_url: str = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
    data_dir: Path = PROJECT_ROOT / "data"
    random_state: int = 42
    test_size: float = 0.20
    default_k: int = 20
    default_top_n: int = 10
    default_relevance_threshold: float = 4.0
    default_k_values: tuple[int, ...] = (5, 10, 20, 30, 40)
    min_rating: float = 1.0
    max_rating: float = 5.0

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def extracted_dir(self) -> Path:
        return self.raw_dir / "ml-1m"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"
