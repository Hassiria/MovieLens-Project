# MovieLens-Project Sistema de Recomendação de Filmes com Filtragem Colaborativa

## Integrantes
[Hassíria Yasmim Silva](https://github.com/Hassiria) | [José Matheus Leal de Lima](https://github.com/josematheusleal)

## Sobre o Projeto

Este projeto tem como objetivo desenvolver um sistema de recomendação de filmes utilizando técnicas de Aprendizado de Máquina, com foco na **Filtragem Colaborativa baseada em Usuários (User-Based Collaborative Filtering)**.

A proposta consiste em analisar as avaliações realizadas por diferentes usuários para identificar aqueles que possuem preferências semelhantes e, a partir dessas similaridades, estimar avaliações e selecionar filmes que possam ser do interesse de cada usuário.

Para o desenvolvimento, é utilizada a base de dados **MovieLens 1M**, disponibilizada pelo GroupLens Research, que contém aproximadamente um milhão de avaliações de filmes realizadas por usuários.

O algoritmo escolhido é o **K-Nearest Neighbors (KNN)**, que utiliza a similaridade entre usuários para realizar previsões de avaliações.

O projeto também conta com uma etapa de experimentação interativa, permitindo modificar parâmetros do algoritmo, executar novos testes e comparar os resultados obtidos.

## Objetivos

- Desenvolver um sistema de recomendação de filmes utilizando filtragem colaborativa baseada em usuários.
- Aplicar o algoritmo KNN para identificar usuários com preferências semelhantes.
- Realizar previsões de avaliações de filmes com base na similaridade entre usuários.
- Avaliar o desempenho do sistema por meio de métricas específicas.
- Comparar diferentes quantidades de vizinhos (K) e analisar seus impactos nos resultados.
- Disponibilizar uma interface interativa para testar diferentes configurações do modelo.

## Base de Dados

**MovieLens 1M – GroupLens Research**

A base de dados utilizada contém aproximadamente um milhão de avaliações de filmes, realizadas por usuários cadastrados na plataforma MovieLens.

As principais informações utilizadas são:

- `user_id`: identificador do usuário.
- `movie_id`: identificador do filme.
- `rating`: nota atribuída ao filme.
- `timestamp`: data e horário da avaliação.

As avaliações possuem valores inteiros entre 1 e 5, representando o nível de satisfação dos usuários em relação aos filmes.

**Fonte:** [MovieLens – GroupLens Research](https://grouplens.org/datasets/movielens/1m/)

## Técnica de Recomendação

**Filtragem Colaborativa Baseada em Usuários (User-Based Collaborative Filtering)**

A filtragem colaborativa baseada em usuários considera que pessoas com históricos de avaliação semelhantes podem apresentar interesses parecidos.

Para identificar essas relações, é utilizado o algoritmo KNN (K-Nearest Neighbors), que busca os usuários mais próximos de determinado usuário com base na similaridade entre seus padrões de avaliação.

Neste projeto, é utilizada a similaridade por cosseno (`cosine`) para comparar os usuários.

A partir dessas comparações, o algoritmo realiza previsões das avaliações que os usuários poderiam atribuir a determinados filmes.

## Etapas de Desenvolvimento

O desenvolvimento do projeto foi organizado em 10 etapas, desde a preparação do ambiente até a experimentação interativa do sistema.

### 1. Instalação e importação das bibliotecas

Instalação e importação das bibliotecas necessárias para o desenvolvimento do projeto.

São utilizadas ferramentas para manipulação de dados, operações numéricas, implementação do algoritmo de recomendação e avaliação dos resultados.

### 2. Carregamento da base de dados

Download e carregamento da base MovieLens 1M, disponibilizada pelo GroupLens Research.

Os dados são extraídos e organizados em um DataFrame utilizando o Pandas, com informações sobre usuários, filmes, avaliações e datas.

### 3. Análise exploratória dos dados

Análise inicial da base de dados para compreender sua estrutura e características.

São verificadas a quantidade de avaliações, usuários e filmes, a existência de valores ausentes e a distribuição das notas atribuídas pelos usuários.

### 4. Preparação dos dados

Organização das informações para utilização no algoritmo de recomendação.

São selecionadas as colunas necessárias e verificadas as estruturas e os formatos dos dados, garantindo que estejam adequados para a biblioteca Scikit-Surprise.

### 5. Divisão dos dados em treinamento e teste

Separação da base de dados em dois conjuntos:

- **80% para treinamento:** utilizados para identificar os padrões de avaliação e as similaridades entre os usuários.
- **20% para teste:** utilizados para avaliar o desempenho do modelo em avaliações que não participaram do treinamento.

É utilizado um estado aleatório fixo (`random_state=42`) para permitir a reprodução dos experimentos.

### 6. Configuração do modelo de recomendação

Preparação dos dados para utilização na biblioteca Scikit-Surprise.

Nesta etapa, são definidos o intervalo de avaliações, a estrutura do conjunto de treinamento e as configurações de similaridade.

O modelo utiliza a similaridade por cosseno (`cosine`) e a configuração `user_based=True`, indicando que as comparações serão realizadas entre usuários.

### 7. Treinamento e previsões com KNN

Implementação e treinamento do algoritmo KNNBasic.

O modelo identifica usuários com padrões de avaliação semelhantes e utiliza essas informações para estimar as notas que determinado usuário poderia atribuir a filmes.

Inicialmente, é utilizado K=10, considerando até 10 vizinhos nas previsões.

Após o treinamento, são realizadas previsões utilizando o conjunto de teste.

### 8. Avaliação do modelo

Avaliação do desempenho do sistema utilizando quatro métricas principais:

- **Precisão (Precision):** mede a proporção de filmes selecionados que são considerados relevantes.
- **Recall:** mede a proporção de filmes relevantes que foram encontrados pelo sistema.
- **MAE (Mean Absolute Error):** calcula a média dos erros absolutos entre as avaliações reais e previstas.
- **MSE (Mean Squared Error):** calcula a média dos erros quadráticos entre as avaliações reais e previstas.

Para o cálculo de Precisão e Recall, são considerados inicialmente relevantes os filmes que possuem avaliação igual ou superior a 4.

As métricas de ranking são calculadas sobre os filmes presentes no conjunto de teste, ordenados pelas avaliações estimadas pelo modelo.

### 9. Comparação de diferentes valores de K

Realização de experimentos para analisar como a quantidade de vizinhos influencia o desempenho do algoritmo.

São testados os valores de K:

- K = 5
- K = 10
- K = 20
- K = 30
- K = 40

Para cada configuração, o modelo é treinado e avaliado utilizando os mesmos conjuntos de treinamento e teste.

Os resultados são armazenados em uma tabela, permitindo comparar as métricas de Precisão, Recall, MAE e MSE e observar quais configurações apresentam melhores resultados.

### 10. Experimentação interativa

Desenvolvimento de uma interface interativa utilizando a biblioteca IPyWidgets, permitindo realizar experimentos diretamente no Google Colab.

A interface possibilita modificar três parâmetros:

- **Quantidade de vizinhos (K):** define quantos usuários semelhantes serão considerados pelo algoritmo.
- **Quantidade de filmes:** define quantos filmes serão considerados no cálculo das métricas de Precisão e Recall.
- **Nota mínima de relevância:** estabelece a avaliação mínima para que um filme seja considerado relevante.

Após selecionar os parâmetros, o usuário pode executar um novo experimento e visualizar os resultados obtidos.

A interface também disponibiliza:

- Exibição dos resultados do experimento atual.
- Histórico dos experimentos realizados.
- Comparação entre diferentes configurações.
- Opção para limpar o histórico.

Essa etapa permite explorar de maneira prática como as alterações nos parâmetros influenciam o comportamento e o desempenho do sistema de recomendação.

## Métricas de Avaliação

| Métrica | Objetivo | Interpretação |
|---|---|---|
| Precision | Avaliar a relevância dos filmes selecionados | Quanto maior, melhor |
| Recall | Avaliar a identificação dos filmes relevantes | Quanto maior, melhor |
| MAE | Medir o erro absoluto das previsões | Quanto menor, melhor |
| MSE | Medir o erro quadrático das previsões | Quanto menor, melhor |

## Tecnologias e Bibliotecas Utilizadas

- **Python:** linguagem de programação utilizada no desenvolvimento.
- **Pandas:** manipulação e organização dos dados.
- **NumPy:** operações numéricas.
- **Scikit-Surprise:** implementação do algoritmo KNNBasic e recursos para sistemas de recomendação.
- **Scikit-learn:** divisão dos dados e cálculo das métricas de avaliação.
- **IPyWidgets:** criação da interface interativa.
- **Google Colab:** ambiente utilizado para execução do notebook.

## Como Executar o Projeto

1. Acesse o notebook do projeto no Google Colab.
2. Execute as células na ordem apresentada, começando pela instalação das bibliotecas.
3. Aguarde o download e o carregamento da base MovieLens 1M.
4. Execute as etapas de preparação, treinamento e avaliação do modelo.
5. Na etapa 10, utilize os controles interativos para modificar os parâmetros e realizar novos experimentos.

**Observação:** para que o projeto funcione corretamente, é necessário executar as etapas anteriores antes de utilizar a experimentação interativa.



