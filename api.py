"""API FastAPI para predição de tipo de bolsa Prouni 2019 e explicabilidade local SHAP."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).resolve().parent / "modelos" / "modelo_prouni_rf.joblib"

LABELS_EXACTOS: dict[str, str] = {
    "idade_real": "Idade",
    "SEXO_BENEFICIARIO_BOLSA_F": "Sexo: Feminino",
    "SEXO_BENEFICIARIO_BOLSA_M": "Sexo: Masculino",
    "BENEFICIARIO_DEFICIENTE_FISICO_sim": "PCD: Sim",
    "BENEFICIARIO_DEFICIENTE_FISICO_nao": "PCD: Não",
    "NOME_TURNO_CURSO_BOLSA_A Distancia": "Turno: A Distância (EAD)",
    "NOME_TURNO_CURSO_BOLSA_Noturno": "Turno: Noturno",
    "NOME_TURNO_CURSO_BOLSA_Matutino": "Turno: Matutino",
    "NOME_TURNO_CURSO_BOLSA_Vespertino": "Turno: Vespertino",
    "NOME_TURNO_CURSO_BOLSA_Integral": "Turno: Integral",
    "REGIAO_BENEFICIARIO_BOLSA_SUDESTE": "Região: Sudeste",
    "REGIAO_BENEFICIARIO_BOLSA_NORDESTE": "Região: Nordeste",
    "REGIAO_BENEFICIARIO_BOLSA_SUL": "Região: Sul",
    "REGIAO_BENEFICIARIO_BOLSA_NORTE": "Região: Norte",
    "REGIAO_BENEFICIARIO_BOLSA_CENTRO-OESTE": "Região: Centro-Oeste",
    "AREA_CURSO_Gestao e Negocios": "Área: Gestão e Negócios",
    "AREA_CURSO_Saude": "Área: Saúde",
    "AREA_CURSO_Educacao e Licenciaturas": "Área: Educação e Licenciaturas",
    "AREA_CURSO_Engenharias": "Área: Engenharias",
    "AREA_CURSO_Direito": "Área: Direito",
    "AREA_CURSO_Tecnologia e TI": "Área: Tecnologia e TI",
    "AREA_CURSO_Outros": "Área: Outros",
    "RACA_BENEFICIARIO_BOLSA_Branca": "Raça/Cor: Branca",
    "RACA_BENEFICIARIO_BOLSA_Parda": "Raça/Cor: Parda",
    "RACA_BENEFICIARIO_BOLSA_Preta": "Raça/Cor: Preta",
    "RACA_BENEFICIARIO_BOLSA_Amarela": "Raça/Cor: Amarela",
    "RACA_BENEFICIARIO_BOLSA_Indigena": "Raça/Cor: Indígena",
    "RACA_BENEFICIARIO_BOLSA_Nao Informada": "Raça/Cor: Não Informada",
}

PREFIXOS_COLUNAS: tuple[tuple[str, str], ...] = (
    ("NOME_TURNO_CURSO_BOLSA_", "Turno"),
    ("REGIAO_BENEFICIARIO_BOLSA_", "Região"),
    ("AREA_CURSO_", "Área"),
    ("SEXO_BENEFICIARIO_BOLSA_", "Sexo"),
    ("RACA_BENEFICIARIO_BOLSA_", "Raça/Cor"),
    ("BENEFICIARIO_DEFICIENTE_FISICO_", "PCD"),
)


def formatar_nome_feature(feature_name: str) -> str:
    """Converte o nome bruto da feature One-Hot em um rótulo amigável em português."""
    if feature_name in LABELS_EXACTOS:
        return LABELS_EXACTOS[feature_name]
    for prefixo, titulo in PREFIXOS_COLUNAS:
        if feature_name.startswith(prefixo):
            valor = feature_name[len(prefixo) :]
            return f"{titulo}: {valor}"
    return feature_name.replace("_", " ").title()


def _extrair_shap_local_classe_positiva(
    raw_vals: Any, expected_value: Any
) -> tuple[np.ndarray, float]:
    """Extrai o vetor SHAP (1D) e expected_value da classe 1 (Bolsa Integral)."""
    if isinstance(raw_vals, list):
        vals = np.asarray(raw_vals[1], dtype=float)[0]
    else:
        arr = np.asarray(raw_vals, dtype=float)
        if arr.ndim == 3:
            vals = arr[0, :, 1]
        elif arr.ndim == 2:
            vals = arr[0]
        else:
            vals = arr.ravel()

    ev_arr = np.asarray(expected_value, dtype=float).ravel()
    base_val = float(ev_arr[1] if ev_arr.size > 1 else ev_arr[0])
    return vals, base_val


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Carrega o bundle .joblib e instancia o TreeExplainer uma única vez no startup."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Arquivo de modelo não encontrado em '{MODEL_PATH}'. "
            "Execute o pipeline de treinamento antes de iniciar a API."
        )
    bundle = joblib.load(MODEL_PATH)
    app.state.bundle = bundle
    app.state.explainer = shap.TreeExplainer(bundle["model"])
    yield


app = FastAPI(
    title="Prouni ML API — Previsão e Explicabilidade (SHAP)",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    """Dados de entrada do beneficiário/curso para previsão do tipo de bolsa."""

    idade_real: int = Field(..., ge=16, le=80)
    sexo: Literal["F", "M"]
    raca: Literal["Branca", "Parda", "Preta", "Amarela", "Indigena", "Nao Informada"]
    pcd: Literal["nao", "sim"]
    regiao: Literal["SUDESTE", "NORDESTE", "SUL", "NORTE", "CENTRO-OESTE"]
    turno: Literal["Noturno", "Matutino", "Vespertino", "Integral", "A Distancia"]
    area_curso: Literal[
        "Gestao e Negocios",
        "Saude",
        "Educacao e Licenciaturas",
        "Engenharias",
        "Direito",
        "Tecnologia e TI",
        "Outros",
    ]


class ShapItem(BaseModel):
    """Contribuição local SHAP de um fator para a previsão."""

    fator: str
    impacto: float
    direcao: Literal["integral", "parcial"]


class PredictResponse(BaseModel):
    """Resposta da previsão com probabilidades e explicação local SHAP."""

    previsao: Literal["BOLSA INTEGRAL", "BOLSA PARCIAL 50%"]
    classe_codigo: Literal[0, 1]
    probabilidade_integral: float
    probabilidade_parcial: float
    valor_base_shap: float
    explicacao_shap: list[ShapItem]


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Retorna o status da API e as métricas de teste do modelo Random Forest."""
    bundle = getattr(app.state, "bundle", None)
    if bundle is None:
        raise HTTPException(status_code=503, detail="Modelo ainda não carregado.")
    return {
        "status": "ok",
        "modelo": "Random Forest",
        "metricas_teste": bundle["metricas_teste"],
    }


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    """Executa a previsão de bolsa e retorna os 6 principais fatores SHAP locais."""
    bundle = getattr(app.state, "bundle", None)
    explainer = getattr(app.state, "explainer", None)
    if bundle is None or explainer is None:
        raise HTTPException(status_code=503, detail="Modelo ou explainer não carregado.")

    df_input = pd.DataFrame(
        [
            {
                "idade_real": payload.idade_real,
                "SEXO_BENEFICIARIO_BOLSA": payload.sexo,
                "RACA_BENEFICIARIO_BOLSA": payload.raca,
                "BENEFICIARIO_DEFICIENTE_FISICO": payload.pcd,
                "REGIAO_BENEFICIARIO_BOLSA": payload.regiao,
                "NOME_TURNO_CURSO_BOLSA": payload.turno,
                "AREA_CURSO": payload.area_curso,
            }
        ]
    )

    X_proc = bundle["preprocessador"].transform(df_input)
    probs = bundle["model"].predict_proba(X_proc)[0]
    prob_parcial = float(probs[0])
    prob_integral = float(probs[1])
    classe_codigo: Literal[0, 1] = 1 if prob_integral >= 0.5 else 0
    previsao: Literal["BOLSA INTEGRAL", "BOLSA PARCIAL 50%"] = (
        "BOLSA INTEGRAL" if classe_codigo == 1 else "BOLSA PARCIAL 50%"
    )

    raw_shap = explainer.shap_values(X_proc)
    shap_vals, base_val = _extrair_shap_local_classe_positiva(
        raw_shap, explainer.expected_value
    )

    feature_names: list[str] = bundle["feature_names"]
    fatores_ordenados = sorted(
        zip(feature_names, shap_vals),
        key=lambda item: abs(float(item[1])),
        reverse=True,
    )[:6]

    explicacao = [
        ShapItem(
            fator=formatar_nome_feature(feat),
            impacto=round(float(val), 4),
            direcao="integral" if float(val) >= 0 else "parcial",
        )
        for feat, val in fatores_ordenados
    ]

    return PredictResponse(
        previsao=previsao,
        classe_codigo=classe_codigo,
        probabilidade_integral=round(prob_integral, 4),
        probabilidade_parcial=round(prob_parcial, 4),
        valor_base_shap=round(base_val, 4),
        explicacao_shap=explicacao,
    )
