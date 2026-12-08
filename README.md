# MovieLens-Project — Sistema de Recomendação de Filmes com Filtragem Colaborativa

## Integrantes
[Hassíria Yasmim Silva](https://github.com/Hassiria) | [José Matheus Leal de Lima](https://github.com/josematheusleal)

---

## Sobre o Projeto

Sistema de recomendação de filmes baseado em **Filtragem Colaborativa Baseada em Usuários (User-Based Collaborative Filtering / User-KNN)** com similaridade por cosseno, aplicado à base **MovieLens 1M** (~1 milhão de avaliações de 6.040 usuários em 3.706 filmes).

O projeto foi estruturado em uma **arquitetura modular em camadas** com motor vetorizado em matrizes esparsas (`scipy.sparse`), cache binário em **Parquet**, pré-computação única da matriz de similaridade ($6040 \times 6040$) e interface web interativa em **Streamlit**.

---

## Requisitos Atendidos

1. **Download automático da base MovieLens 1M** (`src/movielens_rec/data/loader.py`), com cache em Parquet para carregamento em milissegundos.
2. **Divisão em 80% treinamento (800.167 avaliações) e 20% teste (200.042 avaliações)** (`src/movielens_rec/data/splitter.py`), estratificada por usuário e reprodutível (`random_state=42`).
3. **Recomendador colaborativo User-KNN com similaridade por cosseno** (`src/movielens_rec/models/user_knn.py`), suportando tanto o modo clássico (`KNNBasic`) quanto o centralizado na média do usuário (`KNNWithMeans`).
4. **Treinamento exclusivo com 80% da base**, calculando a matriz de similaridade uma única vez (~1,2 s).
5. **Teste com os 20% restantes**, com cache de previsões por `K`.
6. **Avaliação com `Precision`, `Recall`, `MAE` e `MSE`** (além de `RMSE` e `NDCG@N`) (`src/movielens_rec/evaluation/metrics.py`).
7. **Comparação sistemática de diferentes quantidades de vizinhos (`K = 5, 10, 20, 30, 40`)** (`src/movielens_rec/evaluation/runner.py`), disponível via terminal, notebook e dashboard interativo.

---

## Arquitetura do Projeto

```text
MovieLens-Project/
├── src/
│   └── movielens_rec/
│       ├── config.py              # Constantes, URL e caminhos multiplataforma
│       ├── recommender.py         # Fachada de alto nível (experimentos + recomendações reais)
│       ├── __main__.py            # Execução completa via CLI
│       ├── data/
│       │   ├── loader.py          # Download do GroupLens ML-1M e cache Parquet
│       │   └── splitter.py        # Divisão 80/20 estratificada por usuário
│       ├── models/
│       │   └── user_knn.py        # Motor User-KNN vetorizado em SciPy CSR/CSC
│       └── evaluation/
│           ├── metrics.py         # Precision@N, Recall@N, NDCG@N, MAE, MSE, RMSE
│           └── runner.py          # Orquestrador de benchmarks com cache por K
├── app/
│   └── streamlit_app.py           # Dashboard interativo + Simulador de recomendações
├── notebooks/
│   └── experimento_movielens.ipynb # Notebook enxuto executando os 7 requisitos
├── tests/                         # Testes unitários (pytest)
├── pyproject.toml
├── requirements.txt
└── MovieLensProject.ipynb         # Versão inicial original (histórico Colab)
```

---

## Resultados Obtidos na Base MovieLens 1M (80/20, Top-10, Nota ≥ 4.0)

### User-KNN Clássico (`KNNBasic`)

| K (Vizinhos) | Precision | Recall | NDCG | MAE | MSE | RMSE |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **5** | 0.7303 | 0.6278 | 0.8404 | 0.8072 | 1.0400 | 1.0198 |
| **10** | 0.7404 | 0.6333 | 0.8532 | 0.7825 | 0.9685 | 0.9841 |
| **20** | 0.7444 | 0.6353 | 0.8602 | 0.7697 | 0.9359 | 0.9674 |
| **30** | 0.7463 | 0.6365 | 0.8622 | 0.7664 | 0.9272 | 0.9629 |
| **40** | **0.7472** | **0.6370** | **0.8628** | **0.7652** | **0.9242** | **0.9614** |

### User-KNN Centralizado na Média (`KNNWithMeans`)

| K (Vizinhos) | Precision | Recall | NDCG | MAE | MSE | RMSE |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **5** | 0.7298 | 0.6275 | 0.8376 | 0.7427 | 0.9101 | 0.9540 |
| **10** | 0.7384 | 0.6316 | 0.8499 | 0.7185 | 0.8525 | 0.9233 |
| **20** | 0.7434 | 0.6344 | 0.8577 | 0.7085 | 0.8290 | 0.9105 |
| **30** | 0.7451 | 0.6353 | 0.8603 | 0.7062 | 0.8232 | 0.9073 |
| **40** | **0.7458** | **0.6356** | **0.8608** | **0.7057** | **0.8218** | **0.9065** |

> **Destaque:** Ao descontar o viés médio de avaliação de cada usuário (`KNNWithMeans`), o erro quadrático médio (**MSE**) cai de `0.9242` para **`0.8218`** e o erro absoluto médio (**MAE**) cai de `0.7652` para **`0.7057`**.

---

## Como Executar

### 1. Instalar dependências
```bash
pip install -r requirements.txt
```

### 2. Executar o App Web Interativo (Streamlit)
Permite testar parâmetros instantaneamente, gerar gráficos comparativos de `K` e simular recomendações reais com títulos e gêneros para qualquer usuário (1 a 6040):
```bash
streamlit run app/streamlit_app.py
```

### 3. Executar o Benchmark Completo via Terminal (CLI)
No PowerShell (Windows):
```powershell
$env:PYTHONPATH="src"; python -m movielens_rec --k-values 5 10 20 30 40
$env:PYTHONPATH="src"; python -m movielens_rec --k-values 5 10 20 30 40 --mean-centered
```
No Linux/macOS:
```bash
PYTHONPATH=src python -m movielens_rec --k-values 5 10 20 30 40
```

### 4. Executar o Notebook Didático
Abra `notebooks/experimento_movielens.ipynb` no Jupyter/VS Code para executar os 7 passos com tabelas e gráficos.

### 5. Rodar os Testes Unitários
```bash
pytest -v
```
