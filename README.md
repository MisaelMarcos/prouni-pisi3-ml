# Prouni (2005–2019) — Clusterização, EDA, Classificação, SHAP, Justiça e Dashboard Dash (PISI3)

Repositório individual da disciplina de **Projeto Interdisciplinar de Sistemas de Informação III (PISI3 — UFRPE)**.

- **Dashboard Plotly Dash + API REST (Deploy em nuvem no Render):** https://prouni-pisi3-ml.onrender.com/
- **Aplicativo Flutter integrado (DSI):** https://github.com/MisaelMarcos/prouni-dsi-crud

> **Aviso sobre o deploy gratuito (Render):** o serviço entra em suspensão automática após períodos de inatividade. Por isso, o primeiro acesso (ou a primeira chamada à API `/predict`) pode levar **até cerca de 2 minutos** para inicializar o servidor — após despertar, o dashboard e a API respondem normalmente em tempo real.

## Dataset
- **Prouni 2005–2019** (`lfarhat/brasil-students-scholarship-prouni-20052019` via `kagglehub`), recorte do ano mais recente (**2019**, 225.554 registros válidos; amostra estratificada de 15.000 bolsistas).

## Pipeline & Aplicação Implementados
1. **Pré-processamento (`src/01_preprocessamento.py`):** correção temporal da variável `idade` (`2019 - ano_nascimento`), remoção de colinearidade (`EAD` vs. `A Distancia`) e agrupamento dos cursos em 7 grandes áreas.
2. **Redução de Dimensionalidade, Clusterização e EDA (`src/02_clusterizacao_eda.py`):** padronização de `idade_real`, *One-Hot Encoding*, **PCA** (9 componentes ≥ 85% da variância), comparação entre **K-Means** (*k* = 2..20, método do cotovelo e gráficos de silhueta por cluster para *k* = 2..5) e **Clusterização Hierárquica (Ward)**, além de EDA orientada pelos perfis descobertos.
3. **Classificação, SHAP e Justiça (`src/03_classificacao_shap_justica.py`):** split estratificado 80/20 sem vazamento, validação cruzada 5-fold, comparação entre **Regressão Logística** e **Random Forest** (`class_weight='balanced'`) em treino e teste, explicabilidade **SHAP** (global e local), auditoria de **Justiça (*Fairness*)** com `Fairlearn` (sexo, raça/cor e região) e serialização do modelo em `modelos/modelo_prouni_rf.joblib`.
4. **Dashboard Interativo em Plotly Dash + API REST (`dash_app.py`):**
   - **Aba 1:** Análise Exploratória com filtros dinâmicos e comparação de Clusterização;
   - **Aba 2:** Treinamento, comparação Treino vs. Teste, Validação Cruzada 5-fold e análise de *overfitting*;
   - **Aba 3:** Explicabilidade global (SHAP) e métricas de Justiça (*Fairness*) por sexo, raça/cor e região;
   - **Aba 4:** Simulador Contrafactual ao vivo usando o modelo salvo (`modelo_prouni_rf.joblib`) + TreeSHAP local;
   - **Endpoints REST integrados (CORS liberado):** `GET /health` e `POST /predict`, consumidos diretamente pelo aplicativo Flutter em `prouni-dsi-crud`.

## Como Executar com Docker
### Subir o Dashboard Plotly Dash + API REST localmente (porta `8050`, mesma imagem usada no Render):
```bash
docker compose up --build -d pisi3-dash
```
Acesse em `http://127.0.0.1:8050` (API em `http://127.0.0.1:8050/predict`).

### Reexecutar todo o pipeline de treinamento (gera figuras em `figuras/`, tabelas em `resultados/` e modelo em `modelos/`):
```bash
docker compose run --rm pisi3-pipeline
```

## Notebooks (`notebooks/`)
Versões interativas em Jupyter Notebook (`.ipynb`) com explicações metodológicas, código executável e saídas/gráficos pré-renderizados:
1. [`notebooks/01_preprocessamento_eda.ipynb`](notebooks/01_preprocessamento_eda.ipynb) — Carregamento em chunks, recorte de 2019, correção temporal da idade (`idade_real`), verificação de colinearidade (`EAD` vs. `A Distancia`), agrupamento em 7 Grandes Áreas e amostragem estratificada ($n = 15.000$).
2. [`notebooks/02_clusterizacao_pca_eda.ipynb`](notebooks/02_clusterizacao_pca_eda.ipynb) — Padronização de `idade_real`, *One-Hot Encoding*, PCA (9D $\ge 85\%$), K-Means ($k = 2 \dots 20$, cotovelo e silhueta), comparação com Ward e EDA dos perfis descobertos.
3. [`notebooks/03_classificacao_shap_fairness.ipynb`](notebooks/03_classificacao_shap_fairness.ipynb) — Split 80/20 sem vazamento, validação cruzada 5-fold, Regressão Logística vs. Random Forest, explicabilidade SHAP (global e local), auditoria de Justiça (*Fairness*) com Fairlearn e exportação do modelo em `modelos/modelo_prouni_rf.joblib`.
