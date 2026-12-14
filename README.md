# Prouni (2005–2019) — Clusterização, EDA, Classificação, SHAP e Justiça (PISI3)

Repositório individual da disciplina de **Projeto Interdisciplinar de Sistemas de Informação III (PISI3 — UFRPE)**.

## Dataset
- **Prouni 2005–2019** (`lfarhat/brasil-students-scholarship-prouni-20052019` via `kagglehub`).

## Pipeline do Projeto
1. Pré-processamento, limpeza e engenharia de atributos (incluindo correção da idade na data de concessão).
2. Redução de dimensionalidade (PCA) seguida de **Clusterização com 2 algoritmos** e **EDA a partir dos clusters**.
3. **Classificação com 2 algoritmos** (comparando treino e teste) para previsão do tipo de bolsa (Integral vs. Parcial 50%).
4. Explicabilidade com **SHAP** e avaliação de **Justiça (*Fairness*)** entre grupos sensíveis.

## Como Executar
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
