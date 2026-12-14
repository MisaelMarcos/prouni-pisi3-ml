# Prouni (2005–2019) — Clusterização, EDA, Classificação, SHAP e Justiça (PISI3)

Repositório individual da disciplina de **Projeto Interdisciplinar de Sistemas de Informação III (PISI3 — UFRPE)**.

## Dataset
- **Prouni 2005–2019** (`lfarhat/brasil-students-scholarship-prouni-20052019` via `kagglehub`), com recorte temporal para o ano de **2019** e correção da idade real na data de concessão da bolsa (`ANO_CONCESSAO_BOLSA - ano_nascimento`).

## Estrutura do Projeto
```text
pisi3/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── run_all.py
├── src/
│   ├── __init__.py
│   ├── 01_preprocessamento.py
│   ├── 02_clusterizacao_eda.py
│   └── 03_classificacao_shap_justica.py
├── figuras/          # Gerado automaticamente pelo pipeline (10 figuras)
└── resultados/       # Gerado automaticamente pelo pipeline (tabelas CSV e JSON)
```

## Como Executar com Docker (Recomendado)
Certifique-se de que o **Docker Desktop** esteja aberto e execute na raiz do projeto (`pisi3/`):

```bash
docker compose up --build
```

O `docker-compose.yml` monta `./figuras`, `./resultados` e reutiliza o cache local do `kagglehub` (`${USERPROFILE}/.cache/kagglehub`) para evitar novo download do CSV (~410 MB).

Para rodar sem cache prévio ou reconstruir do zero:
```bash
docker compose build --no-cache
docker compose up
```

## Etapas do Pipeline
1. **`src/01_preprocessamento.py`**: Leitura eficiente em *chunks* do CSV completo (2.692.540 registros), filtragem para 2019, remoção de bolsas complementares de 25% (alvo binário: `BOLSA INTEGRAL` vs. `BOLSA PARCIAL 50%`), correção de `idade_real` (`16 <= idade_real <= 80`), agrupamento de cursos em 7 grandes áreas (`AREA_CURSO`), remoção de colinearidade entre modalidade e turno (`EAD` / `A Distancia`) e amostragem estratificada (`n=15.000`).
2. **`src/02_clusterizacao_eda.py`**: Codificação *One-Hot*, padronização (`StandardScaler`), PCA (85% da variância para clusterização e 2D para visualização), comparação entre **K-Means** e **Clusterização Hierárquica (Ward)** em subconjunto estratificado comum (`n=10.000`) com métricas *Silhouette*, *Davies-Bouldin* e *Calinski-Harabasz*, além de EDA orientada pelos clusters.
3. **`src/03_classificacao_shap_justica.py`**: Divisão estratificada 80/20 sem vazamento de dados, treinamento e avaliação de **Regressão Logística** e **Random Forest** (com `class_weight='balanced'`), tabelas completas de Treino e Teste (Precisão, Recall, F1, Acurácia e ROC-AUC), explicabilidade global e local via **SHAP** (`TreeExplainer` e `LinearExplainer`), e auditoria de justiça (**Fairness** via `fairlearn`) para Sexo, Raça/Cor e Região.

## Figuras e Tabelas Geradas
### Figuras (`figuras/`)
- `01_pca_variancia.png` — Variância explicada individual e acumulada dos componentes principais (PCA).
- `02_cotovelo_silhueta_kmeans.png` — Método do Cotovelo (SSE) e Índice de Silhueta para `k = 2..8`.
- `03_silhouette_plot_kmeans.png` — Distribuição de silhueta por amostra e por cluster no K-Means ótimo.
- `04_comparacao_clusters_pca2d.png` — Comparação visual no espaço PCA 2D: dados originais, K-Means e Hierárquico Ward.
- `05_eda_clusters_perfis.png` — Perfis dos clusters (idade, turno, região e proporção de bolsa integral).
- `06_matriz_confusao_modelos.png` — Matrizes de confusão lado a lado no conjunto de teste.
- `07_shap_beeswarm_rf.png` — Gráfico *Beeswarm* SHAP global para o Random Forest.
- `08_shap_comparacao_modelos.png` — Comparação Top-12 de importância média `|SHAP|` entre Regressão Logística e Random Forest.
- `09_shap_waterfall_local.png` — Explicação local (*Waterfall*) para uma instância de teste.
- `10_fairness_comparacao.png` — Taxa de seleção e F1-Score por grupo sensível (Sexo, Raça, Região).

### Resultados (`resultados/`)
- `01_resumo_preprocessamento.json` — Estatísticas de limpeza e amostragem.
- `02_perfil_clusters_kmeans.csv` e `02_comparacao_clusterizacao.csv` — Perfis e métricas comparativas dos clusters.
- `03_tabela1_treino.csv` e `03_tabela2_teste.csv` — Métricas completas de classificação (Treino e Teste).
- `04_shap_importancia.csv` — Top-15 atributos por impacto SHAP médio absoluto.
- `05_fairness_resumo.csv` e `05_fairness_por_grupo.csv` — Métricas de paridade demográfica e igualdade de oportunidades (`fairlearn`).
- `resumo_geral.json` — Consolidação geral de todas as etapas.
