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

LABELS_INATIVOS: dict[str, str] = {
    "SEXO_BENEFICIARIO_BOLSA_F": "Sexo: Masculino",
    "SEXO_BENEFICIARIO_BOLSA_M": "Sexo: Feminino",
    "BENEFICIARIO_DEFICIENTE_FISICO_sim": "PCD: Não",
    "BENEFICIARIO_DEFICIENTE_FISICO_nao": "PCD: Sim",
    "NOME_TURNO_CURSO_BOLSA_A Distancia": "Ensino Presencial (não EAD)",
    "NOME_TURNO_CURSO_BOLSA_Noturno": "Fora do Turno Noturno",
    "NOME_TURNO_CURSO_BOLSA_Matutino": "Fora do Turno Matutino",
    "NOME_TURNO_CURSO_BOLSA_Vespertino": "Fora do Turno Vespertino",
    "NOME_TURNO_CURSO_BOLSA_Integral": "Fora do Turno Integral",
    "REGIAO_BENEFICIARIO_BOLSA_SUDESTE": "Fora da Região Sudeste",
    "REGIAO_BENEFICIARIO_BOLSA_NORDESTE": "Fora da Região Nordeste",
    "REGIAO_BENEFICIARIO_BOLSA_SUL": "Fora da Região Sul",
    "REGIAO_BENEFICIARIO_BOLSA_NORTE": "Fora da Região Norte",
    "REGIAO_BENEFICIARIO_BOLSA_CENTRO-OESTE": "Fora da Região Centro-Oeste",
}

PREFIXOS_COLUNAS: tuple[tuple[str, str], ...] = (
    ("NOME_TURNO_CURSO_BOLSA_", "Turno"),
    ("REGIAO_BENEFICIARIO_BOLSA_", "Região"),
    ("AREA_CURSO_", "Área"),
    ("SEXO_BENEFICIARIO_BOLSA_", "Sexo"),
    ("RACA_BENEFICIARIO_BOLSA_", "Raça/Cor"),
    ("BENEFICIARIO_DEFICIENTE_FISICO_", "PCD"),
)

CATEGORIAS_GLOBAIS: tuple[tuple[str, str], ...] = (
    ("NOME_TURNO_CURSO_BOLSA_", "Turno / Modalidade"),
    ("REGIAO_BENEFICIARIO_BOLSA_", "Região"),
    ("AREA_CURSO_", "Área do Curso"),
    ("RACA_BENEFICIARIO_BOLSA_", "Raça / Cor"),
    ("SEXO_BENEFICIARIO_BOLSA_", "Sexo"),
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


def formatar_nome_feature_contextual(
    feature_name: str, ativo: bool, idade_real: int | None = None
) -> str:
    """Retorna rótulo em português consciente de presença ou ausência da feature."""
    if feature_name == "idade_real":
        return f"Idade ({idade_real} anos)" if idade_real is not None else "Idade"

    label_positiva = formatar_nome_feature(feature_name)
    if ativo:
        return label_positiva

    if feature_name in LABELS_INATIVOS:
        return LABELS_INATIVOS[feature_name]
    if feature_name.startswith("AREA_CURSO_"):
        area_bonita = (
            label_positiva[len("Área: ") :]
            if label_positiva.startswith("Área: ")
            else feature_name[len("AREA_CURSO_") :]
        )
        return f"Fora da Área: {area_bonita}"
    if feature_name.startswith("NOME_TURNO_CURSO_BOLSA_"):
        return f"Fora do Turno {feature_name[len('NOME_TURNO_CURSO_BOLSA_'):]}"
    if feature_name.startswith("REGIAO_BENEFICIARIO_BOLSA_"):
        return f"Fora da Região {feature_name[len('REGIAO_BENEFICIARIO_BOLSA_'):].title()}"
    return f"Não ser {label_positiva}"


def _categoria_global_feature(feature_name: str) -> str:
    """Mapeia uma feature processada para sua categoria limpa em português."""
    if feature_name == "idade_real":
        return "Idade"
    for prefixo, categoria in CATEGORIAS_GLOBAIS:
        if feature_name.startswith(prefixo):
            return categoria
    return formatar_nome_feature(feature_name)


def _calcular_ranking_global(
    model: Any, feature_names: list[str]
) -> list[RankingGlobalItem]:
    """Agrupa importâncias globais por categoria e normaliza o top 5 para 100%."""
    importances = getattr(model, "feature_importances_", None)
    if importances is None or len(importances) == 0:
        return []

    por_categoria: dict[str, float] = {}
    for feat, imp in zip(feature_names, importances):
        cat = _categoria_global_feature(feat)
        por_categoria[cat] = por_categoria.get(cat, 0.0) + float(imp)

    top5 = sorted(por_categoria.items(), key=lambda item: item[1], reverse=True)[:5]
    soma_top5 = sum(val for _, val in top5)
    if soma_top5 <= 0:
        return [RankingGlobalItem(categoria=cat, peso_pct=0.0) for cat, _ in top5]

    return [
        RankingGlobalItem(
            categoria=cat,
            peso_pct=round(val / soma_top5 * 100.0, 1),
        )
        for cat, val in top5
    ]


def _montar_resumo_explicacao(fatores: list[ShapItem]) -> str:
    """Gera um resumo conciso em português destacando o fator #1 e o contrapeso."""
    if not fatores:
        return "Não foi possível identificar fatores de impacto relevantes para esta previsão."

    principal = fatores[0]
    direcao_txt = (
        "favorece a Bolsa Integral"
        if principal.direcao == "integral"
        else "puxa para a Bolsa Parcial 50%"
    )
    frase_principal = (
        f"O fator mais influente foi {principal.fator} "
        f"({principal.impacto_pp:+.1f} p.p., {principal.peso_relativo_pct:.1f}% do impacto), "
        f"que {direcao_txt}."
    )

    contrapeso = next(
        (item for item in fatores[1:] if item.direcao != principal.direcao),
        None,
    )
    if contrapeso is not None:
        return (
            f"{frase_principal} Em sentido oposto, {contrapeso.fator} "
            f"({contrapeso.impacto_pp:+.1f} p.p., {contrapeso.peso_relativo_pct:.1f}%) "
            "atuou como principal contrapeso."
        )
    return frase_principal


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
    impacto_pp: float
    peso_relativo_pct: float
    direcao: Literal["integral", "parcial"]
    ativo: bool


class RankingGlobalItem(BaseModel):
    """Peso percentual agregado de uma categoria no modelo global."""

    categoria: str
    peso_pct: float


class PredictResponse(BaseModel):
    """Resposta da previsão com probabilidades e explicação local SHAP."""

    previsao: Literal["BOLSA INTEGRAL", "BOLSA PARCIAL 50%"]
    classe_codigo: Literal[0, 1]
    probabilidade_integral: float
    probabilidade_parcial: float
    valor_base_shap: float
    soma_favor_integral_pp: float
    soma_favor_parcial_pp: float
    resumo_explicacao: str
    explicacao_shap: list[ShapItem]
    ranking_global: list[RankingGlobalItem]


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
    """Executa a previsão de bolsa e retorna os 8 principais fatores SHAP locais."""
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
    x_row = np.asarray(
        X_proc.toarray() if hasattr(X_proc, "toarray") else X_proc, dtype=float
    ).ravel()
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
    shap_floats = [float(v) for v in shap_vals]
    soma_abs_total = sum(abs(v) for v in shap_floats)
    soma_favor_integral_pp = round(sum(v for v in shap_floats if v > 0) * 100.0, 1)
    soma_favor_parcial_pp = round(sum(v for v in shap_floats if v < 0) * 100.0, 1)

    fatores_ordenados = sorted(
        zip(feature_names, shap_floats, x_row),
        key=lambda item: abs(item[1]),
        reverse=True,
    )

    todos_itens = [
        ShapItem(
            fator=formatar_nome_feature_contextual(
                feat,
                ativo=(True if feat == "idade_real" else bool(val_x > 0.5)),
                idade_real=payload.idade_real,
            ),
            impacto=round(val, 4),
            impacto_pp=round(val * 100.0, 1),
            peso_relativo_pct=round(
                (abs(val) / soma_abs_total * 100.0) if soma_abs_total > 0 else 0.0, 1
            ),
            direcao="integral" if val >= 0 else "parcial",
            ativo=True if feat == "idade_real" else bool(val_x > 0.5),
        )
        for feat, val, val_x in fatores_ordenados
    ]
    explicacao = todos_itens[:8]
    resumo_explicacao = _montar_resumo_explicacao(todos_itens)
    ranking_global = _calcular_ranking_global(bundle["model"], feature_names)

    return PredictResponse(
        previsao=previsao,
        classe_codigo=classe_codigo,
        probabilidade_integral=round(prob_integral, 4),
        probabilidade_parcial=round(prob_parcial, 4),
        valor_base_shap=round(base_val, 4),
        soma_favor_integral_pp=soma_favor_integral_pp,
        soma_favor_parcial_pp=soma_favor_parcial_pp,
        resumo_explicacao=resumo_explicacao,
        explicacao_shap=explicacao,
        ranking_global=ranking_global,
    )
