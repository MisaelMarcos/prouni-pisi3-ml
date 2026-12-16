# Prouni (2005–2019) — Clusterização, EDA, Classificação, SHAP, Justiça e API (PISI3)

Repositório individual da disciplina de **Projeto Interdisciplinar de Sistemas de Informação III (PISI3 — UFRPE)**.

## Dataset
- **Prouni 2005–2019** (`lfarhat/brasil-students-scholarship-prouni-20052019` via `kagglehub`), recorte do ano mais recente (**2019**, 225.554 registros válidos; amostra estratificada de 15.000 bolsistas).

## Pipeline Implementado
1. **Pré-processamento (`src/01_preprocessamento.py`):** correção temporal da variável `idade` (`2019 - ano_nascimento`), remoção de colinearidade (`EAD` vs. `A Distancia`) e agrupamento dos cursos em 7 grandes áreas.
2. **Redução de Dimensionalidade, Clusterização e EDA (`src/02_clusterizacao_eda.py`):** padronização de `idade_real`, *One-Hot Encoding*, **PCA** (9 componentes ≥ 85% da variância), comparação entre **K-Means** (*k* = 2..20, método do cotovelo e gráficos de silhueta por cluster para *k* = 2..5) e **Clusterização Hierárquica (Ward)**, além de EDA orientada pelos perfis descobertos.
3. **Classificação, SHAP e Justiça (`src/03_classificacao_shap_justica.py`):** split estratificado 80/20 sem vazamento, validação cruzada 5-fold, comparação entre **Regressão Logística** e **Random Forest** (`class_weight='balanced'`) em treino e teste, explicabilidade **SHAP** (global e local), auditoria de **Justiça (*Fairness*)** com `Fairlearn` (sexo, raça/cor e região) e serialização do modelo em `modelos/modelo_prouni_rf.joblib`.
4. **API FastAPI (`api.py`):** disponibiliza `GET /health` e `POST /predict` com probabilidades, resumo em linguagem natural, pesos relativos (%) e ranking global para integração com o aplicativo Flutter ([prouni-dsi-crud](https://github.com/MisaelMarcos/prouni-dsi-crud)).

## Como Executar com Docker
### Rodar todo o pipeline (gera figuras em `figuras/`, tabelas em `resultados/` e modelo em `modelos/`):
```bash
docker compose run --rm pisi3-pipeline
```

### Subir a API de previsão + explicabilidade ao vivo (porta `8000`):
```bash
docker compose up --build -d pisi3-api
```
Documentação interativa disponível em `http://127.0.0.1:8000/docs`.
