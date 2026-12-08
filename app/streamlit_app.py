"""Interface web interativa em Streamlit para o Sistema de Recomendação MovieLens 1M."""

from __future__ import annotations

import sys
from pathlib import Path

# Garante importação do pacote src/ mesmo sem instalação editável prévia
SRC_PATH = Path(__file__).resolve().parents[1] / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

import pandas as pd
import streamlit as st

from movielens_rec.config import ProjectConfig
from movielens_rec.recommender import MovieRecommenderService

st.set_page_config(
    page_title="MovieLens 1M — Recomendador User-KNN",
    page_icon="🎬",
    layout="wide",
)


@st.cache_resource(show_spinner="Carregando MovieLens 1M e pré-calculando matriz de similaridade...")
def load_service() -> MovieRecommenderService:
    """Inicializa dados, split 80/20 e matriz de similaridade 6040x6040 uma única vez."""
    return MovieRecommenderService(ProjectConfig())


def main() -> None:
    st.title("🎬 Sistema de Recomendação de Filmes — MovieLens 1M")
    st.caption(
        "Filtragem Colaborativa Baseada em Usuários (User-KNN com Similaridade por Cosseno) "
        "| Divisão 80% Treinamento / 20% Teste"
    )

    service = load_service()

    # Métricas gerais da base no topo
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Avaliações Totais", f"{len(service.data.ratings):,}".replace(",", "."))
    c2.metric("Treinamento (80%)", f"{len(service.train_df):,}".replace(",", "."))
    c3.metric("Teste (20%)", f"{len(service.test_df):,}".replace(",", "."))
    c4.metric("Usuários / Filmes", f"{service.model.n_users:,} / {service.model.n_items:,}".replace(",", "."))
    c5.metric("Tempo de Similaridade", f"{service.model.fit_time_seconds_:.2f} s")

    # Barra lateral com controles compartilhados
    st.sidebar.header("Configurações do Modelo")
    modo_label = st.sidebar.radio(
        "Variação do User-KNN",
        options=["User-KNN Centralizado na Média (KNNWithMeans)", "User-KNN Clássico (KNNBasic)"],
        index=0,
        help="O modo centralizado desconta o rigor/generosidade média de cada usuário, reduzindo MAE e MSE.",
    )
    mean_centered = modo_label.startswith("User-KNN Centralizado")

    k_selecionado = st.sidebar.select_slider(
        "Quantidade de vizinhos (K)",
        options=[5, 10, 15, 20, 30, 40, 50, 80, 100],
        value=20,
    )
    top_n = st.sidebar.selectbox("Top-N filmes", options=[5, 10, 15, 20], index=1)
    nota_relevancia = st.sidebar.selectbox(
        "Nota mínima de relevância",
        options=[3.0, 3.5, 4.0, 4.5, 5.0],
        index=2,
    )

    if "historico" not in st.session_state:
        st.session_state["historico"] = []

    tab_eval, tab_compare, tab_sim = st.tabs(
        [
            "📊 Experimentação Interativa",
            "📈 Comparação de Vizinhos (K)",
            "🍿 Simulador de Recomendações",
        ]
    )

    # -------------------------------------------------------------------------
    # ABA 1: Experimentação Interativa (instantânea via cache de previsões)
    # -------------------------------------------------------------------------
    with tab_eval:
        st.subheader("Avaliação no Conjunto de Teste (20%)")
        st.info(
            "A matriz de similaridade entre os 6.040 usuários já está em cache. "
            "Alterar Top-N ou Nota mínima para o mesmo K reavalia as métricas instantaneamente."
        )

        col_btn1, col_btn2, _ = st.columns([1.4, 1, 4])
        executar = col_btn1.button("Executar experimento", type="primary", use_container_width=True)
        limpar = col_btn2.button("Limpar histórico", use_container_width=True)

        if limpar:
            st.session_state["historico"] = []

        if executar or not st.session_state["historico"]:
            resultado = service.runner.evaluate(
                k=k_selecionado,
                top_n=top_n,
                relevance_threshold=nota_relevancia,
                mean_centered=mean_centered,
            )
            registro = {
                "Modo": "KNNWithMeans" if mean_centered else "KNNBasic",
                "K": resultado.k,
                "Top-N": resultado.top_n,
                "Nota mínima": resultado.relevance_threshold,
                "Precision": round(resultado.precision, 4),
                "Recall": round(resultado.recall, 4),
                "NDCG": round(resultado.ndcg, 4),
                "MAE": round(resultado.mae, 4),
                "MSE": round(resultado.mse, 4),
                "RMSE": round(resultado.rmse, 4),
                "Tempo (s)": round(resultado.elapsed_seconds, 3),
            }

            if executar or not st.session_state["historico"]:
                st.session_state["historico"].append(registro)

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Precision@N", f"{resultado.precision:.4f}")
            m2.metric("Recall@N", f"{resultado.recall:.4f}")
            m3.metric("MAE", f"{resultado.mae:.4f}")
            m4.metric("MSE", f"{resultado.mse:.4f}")
            m5.metric("Tempo da Execução", f"{resultado.elapsed_seconds:.3f} s")

        if st.session_state["historico"]:
            st.markdown("#### Histórico de Experimentos")
            hist_df = pd.DataFrame(st.session_state["historico"])
            st.dataframe(hist_df, use_container_width=True, hide_index=True)

    # -------------------------------------------------------------------------
    # ABA 2: Comparação de Múltiplos Valores de K (Requisito 7)
    # -------------------------------------------------------------------------
    with tab_compare:
        st.subheader("Comparação entre Diferentes Quantidades de Vizinhos (K)")
        k_list = st.multiselect(
            "Selecione os valores de K para comparar",
            options=[5, 10, 15, 20, 30, 40, 50, 80, 100],
            default=[5, 10, 20, 30, 40],
        )

        if st.button("Rodar Benchmark Comparativo", type="primary") and k_list:
            k_sorted = sorted(k_list)
            with st.spinner("Avaliando todos os valores de K selecionados..."):
                comp_df = service.runner.compare_k_values(
                    k_values=k_sorted,
                    top_n=top_n,
                    relevance_threshold=nota_relevancia,
                    mean_centered=mean_centered,
                )
            st.session_state["last_comparison"] = comp_df

        if "last_comparison" in st.session_state:
            comp_df: pd.DataFrame = st.session_state["last_comparison"]
            display_cols = ["k", "precision", "recall", "ndcg", "mae", "mse", "rmse", "elapsed_seconds"]
            st.dataframe(
                comp_df[display_cols].rename(
                    columns={
                        "k": "K (Vizinhos)",
                        "precision": "Precision",
                        "recall": "Recall",
                        "ndcg": "NDCG",
                        "mae": "MAE",
                        "mse": "MSE",
                        "rmse": "RMSE",
                        "elapsed_seconds": "Tempo (s)",
                    }
                ).round(4),
                use_container_width=True,
                hide_index=True,
            )

            g1, g2 = st.columns(2)
            with g1:
                st.markdown("**Métricas de Ranking (quanto maior, melhor)**")
                st.line_chart(comp_df.set_index("k")[["precision", "recall", "ndcg"]])
            with g2:
                st.markdown("**Métricas de Erro (quanto menor, melhor)**")
                st.line_chart(comp_df.set_index("k")[["mae", "mse", "rmse"]])

    # -------------------------------------------------------------------------
    # ABA 3: Simulador Real de Recomendações com Títulos e Explicação
    # -------------------------------------------------------------------------
    with tab_sim:
        st.subheader("Recomendações Personalizadas para um Usuário Real")
        user_ids = service.model.user_ids_.tolist() if service.model.user_ids_ is not None else [1]
        selected_user = st.number_input(
            "ID do Usuário (1 a 6040)",
            min_value=int(min(user_ids)),
            max_value=int(max(user_ids)),
            value=1,
            step=1,
        )
        min_neighbors = st.slider("Mínimo de vizinhos que avaliaram o filme", 1, 15, 5)

        col_hist, col_recs = st.columns(2)
        with col_hist:
            st.markdown(f"#### Filmes Favoritos do Usuário #{selected_user} (Treino)")
            hist = service.get_user_history(int(selected_user), limit=12)
            st.dataframe(
                hist.rename(
                    columns={
                        "movie_id": "ID",
                        "title": "Título",
                        "genres": "Gêneros",
                        "rating": "Nota Dada",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

        with col_recs:
            st.markdown(f"#### Top-{top_n} Recomendações Inéditas (K={k_selecionado})")
            recs = service.recommend_movies(
                user_id=int(selected_user),
                k=k_selecionado,
                top_n=top_n,
                mean_centered=mean_centered,
                min_neighbors=min_neighbors,
            )
            if recs.empty:
                st.warning("Nenhum filme atingiu o mínimo de vizinhos configurado. Tente reduzir o filtro.")
            else:
                recs_display = recs.copy()
                recs_display["predicted_rating"] = recs_display["predicted_rating"].round(2)
                recs_display["neighbors_avg_rating"] = recs_display["neighbors_avg_rating"].round(2)
                st.dataframe(
                    recs_display.rename(
                        columns={
                            "movie_id": "ID",
                            "title": "Título",
                            "genres": "Gêneros",
                            "predicted_rating": "Nota Prevista",
                            "neighbors_count": "Vizinhos",
                            "neighbors_avg_rating": "Média dos Vizinhos",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )


if __name__ == "__main__":
    main()
