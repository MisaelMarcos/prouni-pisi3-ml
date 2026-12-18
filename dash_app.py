"""Dashboard Interativo Plotly Dash — Prouni 2019 (PISI3 — UFRPE)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
from dash import Dash, Input, Output, callback, dcc, html
from flask import jsonify, request
from plotly.subplots import make_subplots

BASE_DIR = Path(__file__).resolve().parent
RES_DIR = BASE_DIR / "resultados"
MODEL_PATH = BASE_DIR / "modelos" / "modelo_prouni_rf.joblib"
AMOSTRA_PATH = RES_DIR / "amostra_dashboard.csv"

# ---------------------------------------------------------------------------
# Paleta Executiva / Acadêmica & Estilos
# ---------------------------------------------------------------------------
COR_NAVY = "#0B3D91"
COR_NAVY_DARK = "#06255C"
COR_BLUE = "#2563EB"
COR_SLATE = "#475569"
COR_MUTED = "#64748B"
COR_BORDER = "#E2E8F0"
COR_BG = "#F4F6FA"
COR_CARD = "#FFFFFF"
COR_GREEN = "#16A34A"
COR_ORANGE = "#EA580C"
COR_TEAL = "#0D9488"
COR_PURPLE = "#7C3AED"

CARD_STYLE: dict[str, Any] = {
    "backgroundColor": COR_CARD,
    "borderRadius": "12px",
    "border": f"1px solid {COR_BORDER}",
    "padding": "18px 20px",
    "boxShadow": "0 1px 3px rgba(15, 23, 42, 0.05)",
}

KPI_CARD_STYLE: dict[str, Any] = {
    **CARD_STYLE,
    "padding": "16px 18px",
    "flex": "1 1 200px",
    "minWidth": "185px",
}

PLOT_CONFIG: dict[str, Any] = {"displayModeBar": False, "responsive": True}

# ---------------------------------------------------------------------------
# Mapeamento e Formatação Contextual em Português (compatível com api.py)
# ---------------------------------------------------------------------------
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


def formatar_nome_feature(feature_name: str) -> str:
    """Converte nome bruto da feature One-Hot em rótulo amigável em português."""
    if feature_name in LABELS_EXACTOS:
        return LABELS_EXACTOS[feature_name]
    for prefixo, titulo in PREFIXOS_COLUNAS:
        if feature_name.startswith(prefixo):
            return f"{titulo}: {feature_name[len(prefixo):]}"
    return feature_name.replace("_", " ").title()


def formatar_nome_feature_contextual(
    feature_name: str, ativo: bool, idade_real: int | None = None
) -> str:
    """Retorna rótulo em português consciente da presença ou ausência da feature."""
    if feature_name == "idade_real":
        return f"Idade ({idade_real} anos)" if idade_real is not None else "Idade"

    label_positiva = formatar_nome_feature(feature_name)
    if ativo:
        return label_positiva

    if feature_name in LABELS_INATIVOS:
        return LABELS_INATIVOS[feature_name]
    if feature_name.startswith("AREA_CURSO_"):
        area_bonita = (
            label_positiva[len("Área: "):]
            if label_positiva.startswith("Área: ")
            else feature_name[len("AREA_CURSO_"):]
        )
        return f"Fora da Área: {area_bonita}"
    if feature_name.startswith("NOME_TURNO_CURSO_BOLSA_"):
        return f"Fora do Turno {feature_name[len('NOME_TURNO_CURSO_BOLSA_'):]}"
    if feature_name.startswith("REGIAO_BENEFICIARIO_BOLSA_"):
        return f"Fora da Região {feature_name[len('REGIAO_BENEFICIARIO_BOLSA_'):].title()}"
    return f"Não ser {label_positiva}"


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


def _montar_resumo_explicacao(fatores: list[dict[str, Any]]) -> str:
    """Gera frase executiva explicando o fator #1 e o principal contrapeso."""
    if not fatores:
        return "Não foi possível identificar fatores de impacto relevantes para esta previsão."

    principal = fatores[0]
    direcao_txt = (
        "favorece a Bolsa Integral"
        if principal["direcao"] == "integral"
        else "puxa para a Bolsa Parcial 50%"
    )
    frase = (
        f"O fator mais influente foi {principal['fator']} "
        f"({principal['impacto_pp']:+.1f} p.p., {principal['peso_relativo_pct']:.1f}% do impacto), "
        f"que {direcao_txt}."
    )
    contrapeso = next(
        (item for item in fatores[1:] if item["direcao"] != principal["direcao"]),
        None,
    )
    if contrapeso is not None:
        return (
            f"{frase} Em sentido oposto, {contrapeso['fator']} "
            f"({contrapeso['impacto_pp']:+.1f} p.p., {contrapeso['peso_relativo_pct']:.1f}%) "
            "atuou como principal contrapeso."
        )
    return frase


# ---------------------------------------------------------------------------
# Carregamento Único no Startup (Baixo Consumo de RAM para Render 512 MB)
# ---------------------------------------------------------------------------
def _carregar_artefatos() -> dict[str, Any]:
    """Carrega amostra leve, tabelas pré-computadas e modelo Random Forest + TreeExplainer."""
    if not AMOSTRA_PATH.exists():
        raise FileNotFoundError(
            f"Arquivo '{AMOSTRA_PATH}' não encontrado. "
            "Execute 'python -m src.gerar_amostra_dash' antes de iniciar o dashboard."
        )
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Modelo '{MODEL_PATH}' não encontrado. "
            "Execute o pipeline de treinamento antes de iniciar o dashboard."
        )

    with (RES_DIR / "01_resumo_preprocessamento.json").open("r", encoding="utf-8") as f:
        resumo_prep = json.load(f)

    df_amostra = pd.read_csv(AMOSTRA_PATH)
    df_clust_comp = pd.read_csv(RES_DIR / "02_comparacao_clusterizacao.csv")
    df_clust_perfis = pd.read_csv(RES_DIR / "02_perfil_clusters_kmeans.csv")
    df_treino = pd.read_csv(RES_DIR / "03_tabela1_treino.csv")
    df_teste = pd.read_csv(RES_DIR / "03_tabela2_teste.csv")
    df_cv = pd.read_csv(RES_DIR / "03_validacao_cruzada.csv")
    df_shap_global = pd.read_csv(RES_DIR / "04_shap_importancia.csv")
    df_fair_resumo = pd.read_csv(RES_DIR / "05_fairness_resumo.csv")
    df_fair_grupo = pd.read_csv(RES_DIR / "05_fairness_por_grupo.csv")

    bundle = joblib.load(MODEL_PATH)
    explainer = shap.TreeExplainer(bundle["model"])

    return {
        "resumo_prep": resumo_prep,
        "df_amostra": df_amostra,
        "df_clust_comp": df_clust_comp,
        "df_clust_perfis": df_clust_perfis,
        "df_treino": df_treino,
        "df_teste": df_teste,
        "df_cv": df_cv,
        "df_shap_global": df_shap_global,
        "df_fair_resumo": df_fair_resumo,
        "df_fair_grupo": df_fair_grupo,
        "bundle": bundle,
        "explainer": explainer,
    }


DATA = _carregar_artefatos()
DF_AMOSTRA: pd.DataFrame = DATA["df_amostra"]
RESUMO_PREP: dict[str, Any] = DATA["resumo_prep"]


# ---------------------------------------------------------------------------
# Helpers Visuais
# ---------------------------------------------------------------------------
def _kpi_card(titulo: str, valor: str, subtitulo: str = "", cor_valor: str = COR_NAVY) -> html.Div:
    return html.Div(
        style=KPI_CARD_STYLE,
        children=[
            html.Div(
                titulo,
                style={
                    "fontSize": "12px",
                    "fontWeight": "600",
                    "color": COR_MUTED,
                    "textTransform": "uppercase",
                    "letterSpacing": "0.04em",
                    "marginBottom": "6px",
                },
            ),
            html.Div(
                valor,
                style={
                    "fontSize": "26px",
                    "fontWeight": "700",
                    "color": cor_valor,
                    "lineHeight": "1.15",
                },
            ),
            html.Div(
                subtitulo,
                style={"fontSize": "12px", "color": COR_SLATE, "marginTop": "5px"},
            )
            if subtitulo
            else None,
        ],
    )


def _figura_vazia(titulo: str, mensagem: str = "Sem dados para os filtros selecionados.") -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=mensagem,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=14, color=COR_MUTED),
    )
    fig.update_layout(
        title=dict(text=titulo, font=dict(size=15, color=COR_NAVY_DARK)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        margin=dict(l=20, r=20, t=50, b=20),
        height=340,
    )
    return fig


def _aplicar_layout_padrao(fig: go.Figure, titulo: str, height: int = 360) -> go.Figure:
    fig.update_layout(
        title=dict(text=titulo, font=dict(size=15, color=COR_NAVY_DARK)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif", color="#1E293B", size=12),
        margin=dict(l=48, r=24, t=54, b=48),
        height=height,
        hovermode="closest",
    )
    fig.update_xaxes(showgrid=False, linecolor="#CBD5E1")
    fig.update_yaxes(gridcolor="#F1F5F9", linecolor="#CBD5E1")
    return fig


def _build_static_silhueta_fig() -> go.Figure:
    df_comp = DATA["df_clust_comp"].sort_values("k")
    fig = go.Figure()
    cores = {"K-Means": COR_NAVY, "Hierarquico Ward": COR_ORANGE}
    nomes_legenda = {"K-Means": "K-Means (PCA 9D)", "Hierarquico Ward": "Hierárquico Ward (PCA 9D)"}

    for alg in ["K-Means", "Hierarquico Ward"]:
        sub = df_comp[df_comp["algoritmo"] == alg]
        fig.add_trace(
            go.Scatter(
                x=sub["k"],
                y=sub["silhouette_score"],
                mode="lines+markers",
                name=nomes_legenda[alg],
                line=dict(width=3, color=cores[alg]),
                marker=dict(size=9),
                hovertemplate=(
                    f"<b>{nomes_legenda[alg]}</b><br>"
                    "k = %{x}<br>"
                    "Silhouette = %{y:.4f}<extra></extra>"
                ),
            )
        )

    fig.add_vline(
        x=2,
        line_dash="dash",
        line_color=COR_GREEN,
        line_width=2,
        annotation_text="k ótimo = 2 (avaliado k=2..20)",
        annotation_position="top right",
        annotation_font=dict(color=COR_GREEN, size=11),
    )
    _aplicar_layout_padrao(fig, "Coeficiente de Silhueta por k (K-Means vs. Hierárquico Ward)", height=350)
    fig.update_xaxes(title_text="Número de Clusters (k)", dtick=1)
    fig.update_yaxes(title_text="Silhouette Score", range=[0.1, 0.36])
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    return fig


def _build_cluster_table() -> html.Table:
    df_comp = DATA["df_clust_comp"].sort_values(["k", "algoritmo"])
    headers = ["Algoritmo", "k", "Selecionado", "Silhouette ↑", "Davies-Bouldin ↓", "Calinski-Harabasz ↑"]
    rows = []
    for _, r in df_comp.iterrows():
        destaque = bool(r["selecionado"])
        bg = "#EFF6FF" if destaque else "#FFFFFF"
        fw = "700" if destaque else "400"
        badge = (
            html.Span(
                "Ótimo",
                style={
                    "backgroundColor": "#DCFCE7",
                    "color": "#166534",
                    "padding": "2px 8px",
                    "borderRadius": "999px",
                    "fontSize": "11px",
                    "fontWeight": "700",
                },
            )
            if destaque
            else "—"
        )
        rows.append(
            html.Tr(
                style={"backgroundColor": bg, "fontWeight": fw},
                children=[
                    html.Td(r["algoritmo"], className="tbl-td"),
                    html.Td(str(int(r["k"])), className="tbl-td num"),
                    html.Td(badge, className="tbl-td num"),
                    html.Td(f"{r['silhouette_score']:.4f}", className="tbl-td num"),
                    html.Td(f"{r['davies_bouldin_index']:.4f}", className="tbl-td num"),
                    html.Td(f"{r['calinski_harabasz_index']:,.2f}", className="tbl-td num"),
                ],
            )
        )

    return html.Table(
        className="exec-table",
        children=[
            html.Thead(html.Tr([html.Th(h, className="tbl-th") for h in headers])),
            html.Tbody(rows),
        ],
    )


def _build_shap_global_fig() -> go.Figure:
    df_shap = DATA["df_shap_global"].head(12).copy()
    df_shap["label"] = df_shap["feature"].apply(formatar_nome_feature)
    # Ordena crescente para que o #1 fique no topo do gráfico horizontal
    df_shap = df_shap.sort_values("mean_abs_shap_rf", ascending=True)

    fig = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        horizontal_spacing=0.06,
        subplot_titles=(
            "Random Forest (|SHAP| médio em Probabilidade)",
            "Regressão Logística (|SHAP| médio em Log-Odds)",
        ),
    )

    fig.add_trace(
        go.Bar(
            y=df_shap["label"],
            x=df_shap["mean_abs_shap_rf"],
            orientation="h",
            name="Random Forest",
            marker_color=COR_NAVY,
            text=[f"{v:.4f}" for v in df_shap["mean_abs_shap_rf"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>RF |SHAP| = %{x:.5f}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            y=df_shap["label"],
            x=df_shap["mean_abs_shap_lr"],
            orientation="h",
            name="Regressão Logística",
            marker_color=COR_TEAL,
            text=[f"{v:.3f}" for v in df_shap["mean_abs_shap_lr"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>LR |SHAP| = %{x:.5f}<extra></extra>",
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        title=dict(
            text="Top 12 Importância Global Média |SHAP| — Random Forest vs. Regressão Logística",
            font=dict(size=15, color=COR_NAVY_DARK),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif", color="#1E293B", size=12),
        height=470,
        margin=dict(l=210, r=45, t=78, b=42),
        showlegend=False,
    )
    fig.update_xaxes(gridcolor="#F1F5F9", linecolor="#CBD5E1", rangemode="tozero")
    fig.update_yaxes(showgrid=False, linecolor="#CBD5E1")
    fig.update_xaxes(range=[0, float(df_shap["mean_abs_shap_rf"].max()) * 1.22], row=1, col=1)
    fig.update_xaxes(range=[0, float(df_shap["mean_abs_shap_lr"].max()) * 1.22], row=1, col=2)
    return fig


# ---------------------------------------------------------------------------
# Construção das Abas
# ---------------------------------------------------------------------------
def _render_tab_eda() -> html.Div:
    regioes = sorted(DF_AMOSTRA["REGIAO_BENEFICIARIO_BOLSA"].unique())
    areas = sorted(DF_AMOSTRA["AREA_CURSO"].unique())
    turnos = sorted(DF_AMOSTRA["NOME_TURNO_CURSO_BOLSA"].unique())
    bolsas = sorted(DF_AMOSTRA["TIPO_BOLSA"].unique())

    perfis = DATA["df_clust_perfis"]
    perfil_cards = []
    for _, p in perfis.iterrows():
        cid = int(p["cluster"])
        titulo = (
            "Cluster 0 — Adultos / EAD"
            if cid == 0
            else "Cluster 1 — Jovens / Noturno"
        )
        cor_borda = COR_ORANGE if cid == 0 else COR_NAVY
        perfil_cards.append(
            html.Div(
                style={
                    **CARD_STYLE,
                    "flex": "1 1 320px",
                    "borderLeft": f"4px solid {cor_borda}",
                    "padding": "14px 18px",
                },
                children=[
                    html.Div(
                        f"{titulo} (n = {int(p['n']):,} | {p['pct_amostra']:.1f}%)",
                        style={"fontWeight": "700", "color": COR_NAVY_DARK, "marginBottom": "6px", "fontSize": "14px"},
                    ),
                    html.Div(
                        f"Idade média: {p['idade_media']:.1f} anos (mediana {p['idade_mediana']:.0f}) • "
                        f"Turno predominante: {p['turno_predominante']} • "
                        f"Área principal: {p['area_predominante']} • "
                        f"Bolsa Integral: {p['pct_bolsa_integral']:.1f}%",
                        style={"fontSize": "13px", "color": COR_SLATE, "lineHeight": "1.45"},
                    ),
                ],
            )
        )

    return html.Div(
        children=[
            # Barra de Filtros Dinâmicos
            html.Div(
                style={**CARD_STYLE, "marginBottom": "18px"},
                children=[
                    html.Div(
                        "Filtros Interativos da Amostra Estratificada (n = 5.000 bolsistas de 2019)",
                        style={"fontWeight": "700", "fontSize": "14px", "color": COR_NAVY_DARK, "marginBottom": "12px"},
                    ),
                    html.Div(
                        style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit, minmax(210px, 1fr))", "gap": "12px"},
                        children=[
                            html.Div([
                                html.Label("Região", className="filter-label"),
                                dcc.Dropdown(
                                    id="eda-filtro-regiao",
                                    options=[{"label": r.title(), "value": r} for r in regioes],
                                    multi=True,
                                    placeholder="Todas as regiões",
                                ),
                            ]),
                            html.Div([
                                html.Label("Área do Curso", className="filter-label"),
                                dcc.Dropdown(
                                    id="eda-filtro-area",
                                    options=[{"label": a, "value": a} for a in areas],
                                    multi=True,
                                    placeholder="Todas as áreas",
                                ),
                            ]),
                            html.Div([
                                html.Label("Turno / Modalidade", className="filter-label"),
                                dcc.Dropdown(
                                    id="eda-filtro-turno",
                                    options=[{"label": "A Distância (EAD)" if t == "A Distancia" else t, "value": t} for t in turnos],
                                    multi=True,
                                    placeholder="Todos os turnos",
                                ),
                            ]),
                            html.Div([
                                html.Label("Tipo de Bolsa", className="filter-label"),
                                dcc.Dropdown(
                                    id="eda-filtro-bolsa",
                                    options=[{"label": b.title(), "value": b} for b in bolsas],
                                    multi=True,
                                    placeholder="Integral e Parcial 50%",
                                ),
                            ]),
                        ],
                    ),
                ],
            ),
            # 4 KPIs Dinâmicos
            html.Div(
                id="eda-kpis",
                style={"display": "flex", "flexWrap": "wrap", "gap": "14px", "marginBottom": "18px"},
            ),
            # Gráficos dinâmicos linha 1
            html.Div(
                style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit, minmax(420px, 1fr))", "gap": "16px", "marginBottom": "16px"},
                children=[
                    html.Div(style=CARD_STYLE, children=[dcc.Graph(id="eda-graf-regiao-turno", config=PLOT_CONFIG)]),
                    html.Div(style=CARD_STYLE, children=[dcc.Graph(id="eda-graf-area", config=PLOT_CONFIG)]),
                ],
            ),
            # Gráficos linha 2: Idade por Cluster (dinâmico) + Silhueta (estático)
            html.Div(
                style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit, minmax(420px, 1fr))", "gap": "16px", "marginBottom": "16px"},
                children=[
                    html.Div(style=CARD_STYLE, children=[dcc.Graph(id="eda-graf-cluster-idade", config=PLOT_CONFIG)]),
                    html.Div(style=CARD_STYLE, children=[dcc.Graph(id="eda-graf-silhueta", figure=_build_static_silhueta_fig(), config=PLOT_CONFIG)]),
                ],
            ),
            # Resumo dos clusters (N=15.000) + Tabela de Clusterização
            html.Div(
                style={"display": "flex", "flexWrap": "wrap", "gap": "14px", "marginBottom": "16px"},
                children=perfil_cards,
            ),
            html.Div(
                style=CARD_STYLE,
                children=[
                    html.Div(
                        "Comparação Quantitativa de Clusterização (PCA 9D ≥ 85% variância, n = 10.000)",
                        style={"fontWeight": "700", "fontSize": "14px", "color": COR_NAVY_DARK, "marginBottom": "10px"},
                    ),
                    html.Div(style={"overflowX": "auto"}, children=_build_cluster_table()),
                ],
            ),
        ]
    )


def _render_tab_modelos() -> html.Div:
    df_cv = DATA["df_cv"]
    cv_cards = []
    for _, r in df_cv.iterrows():
        cor = COR_NAVY if "Random" in r["modelo"] else COR_TEAL
        cv_cards.append(
            html.Div(
                style={**CARD_STYLE, "flex": "1 1 320px", "borderTop": f"4px solid {cor}"},
                children=[
                    html.Div(
                        f"Validação Cruzada {int(r['n_folds'])}-Fold — {r['modelo']}",
                        style={"fontWeight": "700", "fontSize": "15px", "color": COR_NAVY_DARK, "marginBottom": "12px"},
                    ),
                    html.Div(
                        style={"display": "grid", "gridTemplateColumns": "repeat(3, 1fr)", "gap": "10px"},
                        children=[
                            html.Div([
                                html.Div("Acurácia", style={"fontSize": "11px", "color": COR_MUTED, "fontWeight": "600"}),
                                html.Div(f"{r['accuracy_mean']:.4f}", style={"fontSize": "20px", "fontWeight": "700", "color": cor}),
                                html.Div(f"± {r['accuracy_std']:.4f}", style={"fontSize": "12px", "color": COR_SLATE}),
                            ]),
                            html.Div([
                                html.Div("F1-Macro", style={"fontSize": "11px", "color": COR_MUTED, "fontWeight": "600"}),
                                html.Div(f"{r['f1_macro_mean']:.4f}", style={"fontSize": "20px", "fontWeight": "700", "color": cor}),
                                html.Div(f"± {r['f1_macro_std']:.4f}", style={"fontSize": "12px", "color": COR_SLATE}),
                            ]),
                            html.Div([
                                html.Div("ROC-AUC", style={"fontSize": "11px", "color": COR_MUTED, "fontWeight": "600"}),
                                html.Div(f"{r['roc_auc_mean']:.4f}", style={"fontSize": "20px", "fontWeight": "700", "color": cor}),
                                html.Div(f"± {r['roc_auc_std']:.4f}", style={"fontSize": "12px", "color": COR_SLATE}),
                            ]),
                        ],
                    ),
                ],
            )
        )

    return html.Div(
        children=[
            # Seletor Treino vs Teste + Callout Overfitting
            html.Div(
                style={
                    **CARD_STYLE,
                    "marginBottom": "16px",
                    "display": "flex",
                    "flexWrap": "wrap",
                    "alignItems": "center",
                    "justifyContent": "space-between",
                    "gap": "14px",
                },
                children=[
                    html.Div([
                        html.Div(
                            "Selecione o Conjunto de Avaliação",
                            style={"fontWeight": "700", "fontSize": "14px", "color": COR_NAVY_DARK, "marginBottom": "6px"},
                        ),
                        dcc.RadioItems(
                            id="modelos-split-radio",
                            options=[
                                {"label": " Conjunto de Teste (n = 3.000)", "value": "teste"},
                                {"label": " Conjunto de Treino (n = 12.000)", "value": "treino"},
                            ],
                            value="teste",
                            inline=True,
                            inputStyle={"marginRight": "6px"},
                            labelStyle={"marginRight": "22px", "fontWeight": "600", "fontSize": "14px", "color": "#1E293B", "cursor": "pointer"},
                        ),
                    ]),
                    html.Div(
                        style={
                            "backgroundColor": "#EFF6FF",
                            "border": "1px solid #BFDBFE",
                            "borderRadius": "10px",
                            "padding": "10px 14px",
                            "maxWidth": "580px",
                            "fontSize": "13px",
                            "color": "#1E3A8A",
                            "lineHeight": "1.45",
                        },
                        children=[
                            html.Strong("Diagnóstico de Overfitting: "),
                            "A Regressão Logística apresenta diferença mínima entre treino e teste "
                            "(ROC-AUC 0,7140 → 0,7092). O Random Forest alcança maior ajuste no treino "
                            "(ROC-AUC 0,7591 → 0,7114, Δ = 4,8 p.p.), mas converge com a validação cruzada 5-fold "
                            "(0,7173 ± 0,0080), indicando generalização controlada sem sobreajuste severo.",
                        ],
                    ),
                ],
            ),
            # Gráfico Comparativo Agrupado
            html.Div(
                style={**CARD_STYLE, "marginBottom": "16px"},
                children=[dcc.Graph(id="modelos-graf-comparacao", config=PLOT_CONFIG)],
            ),
            # Cards 5-fold CV
            html.Div(
                style={"display": "flex", "flexWrap": "wrap", "gap": "16px", "marginBottom": "16px"},
                children=cv_cards,
            ),
            # Tabela Completa Treino vs Teste
            html.Div(
                style=CARD_STYLE,
                children=[
                    html.Div(
                        id="modelos-tabela-titulo",
                        style={"fontWeight": "700", "fontSize": "14px", "color": COR_NAVY_DARK, "marginBottom": "10px"},
                    ),
                    html.Div(id="modelos-tabela-container", style={"overflowX": "auto"}),
                ],
            ),
        ]
    )


def _render_tab_shap_fairness() -> html.Div:
    return html.Div(
        children=[
            # Gráfico Global SHAP
            html.Div(
                style={**CARD_STYLE, "marginBottom": "16px"},
                children=[
                    dcc.Graph(id="shap-graf-global", figure=_build_shap_global_fig(), config=PLOT_CONFIG),
                    html.Div(
                        "Nota metodológica: Os valores |SHAP| do Random Forest estão na escala de probabilidade (0 a 1), "
                        "enquanto os da Regressão Logística estão na escala log-odds. Ambos convergem no Turno EAD (A Distância) "
                        "e na Região Sudeste como principais determinantes.",
                        style={"fontSize": "12px", "color": COR_MUTED, "marginTop": "4px"},
                    ),
                ],
            ),
            # Seletor de Atributo Sensível para Fairness
            html.Div(
                style={**CARD_STYLE, "marginBottom": "16px"},
                children=[
                    html.Div(
                        style={"display": "flex", "flexWrap": "wrap", "alignItems": "center", "justifyContent": "space-between", "gap": "14px"},
                        children=[
                            html.Div([
                                html.Div(
                                    "Auditoria de Justiça Algorítmica (Fairlearn — Conjunto de Teste, n = 3.000)",
                                    style={"fontWeight": "700", "fontSize": "15px", "color": COR_NAVY_DARK},
                                ),
                                html.Div(
                                    "Selecione o atributo sensível para inspecionar disparidades de Selection Rate e F1-Score por subgrupo.",
                                    style={"fontSize": "13px", "color": COR_MUTED, "marginTop": "2px"},
                                ),
                            ]),
                            html.Div(
                                style={"minWidth": "260px"},
                                children=[
                                    dcc.Dropdown(
                                        id="fairness-attr-dropdown",
                                        options=[
                                            {"label": "Sexo do Beneficiário", "value": "SEXO_BENEFICIARIO_BOLSA"},
                                            {"label": "Raça / Cor do Beneficiário", "value": "RACA_BENEFICIARIO_BOLSA"},
                                            {"label": "Região do Beneficiário", "value": "REGIAO_BENEFICIARIO_BOLSA"},
                                        ],
                                        value="REGIAO_BENEFICIARIO_BOLSA",
                                        clearable=False,
                                    )
                                ],
                            ),
                        ],
                    ),
                ],
            ),
            # KPIs Fairness por Modelo
            html.Div(id="fairness-kpis-container", style={"marginBottom": "16px"}),
            # Gráficos Fairness por Subgrupo
            html.Div(
                style=CARD_STYLE,
                children=[dcc.Graph(id="fairness-graf-grupos", config=PLOT_CONFIG)],
            ),
        ]
    )


def _render_tab_simulador() -> html.Div:
    return html.Div(
        style={"display": "grid", "gridTemplateColumns": "minmax(300px, 370px) 1fr", "gap": "18px", "alignItems": "start"},
        className="sim-grid",
        children=[
            # Coluna Esquerda: Controles Contrafactuais
            html.Div(
                style=CARD_STYLE,
                children=[
                    html.Div(
                        "Perfil Contrafactual do Candidato",
                        style={"fontWeight": "700", "fontSize": "15px", "color": COR_NAVY_DARK, "marginBottom": "4px"},
                    ),
                    html.Div(
                        "Altere qualquer atributo abaixo para recalcular a probabilidade e o SHAP local ao vivo.",
                        style={"fontSize": "12px", "color": COR_MUTED, "marginBottom": "14px"},
                    ),
                    html.Label("Idade Real (anos)", className="filter-label"),
                    html.Div(
                        style={"padding": "6px 6px 18px 6px"},
                        children=[
                            dcc.Slider(
                                id="sim-idade",
                                min=16,
                                max=68,
                                step=1,
                                value=22,
                                marks={16: "16", 25: "25", 35: "35", 45: "45", 55: "55", 68: "68"},
                                tooltip={"placement": "bottom", "always_visible": True},
                            )
                        ],
                    ),
                    html.Label("Região", className="filter-label"),
                    dcc.Dropdown(
                        id="sim-regiao",
                        options=[
                            {"label": "Sudeste", "value": "SUDESTE"},
                            {"label": "Nordeste", "value": "NORDESTE"},
                            {"label": "Sul", "value": "SUL"},
                            {"label": "Norte", "value": "NORTE"},
                            {"label": "Centro-Oeste", "value": "CENTRO-OESTE"},
                        ],
                        value="SUDESTE",
                        clearable=False,
                        style={"marginBottom": "12px"},
                    ),
                    html.Label("Turno / Modalidade", className="filter-label"),
                    dcc.Dropdown(
                        id="sim-turno",
                        options=[
                            {"label": "Noturno (Presencial)", "value": "Noturno"},
                            {"label": "A Distância (EAD)", "value": "A Distancia"},
                            {"label": "Matutino (Presencial)", "value": "Matutino"},
                            {"label": "Vespertino (Presencial)", "value": "Vespertino"},
                            {"label": "Integral (Presencial)", "value": "Integral"},
                        ],
                        value="Noturno",
                        clearable=False,
                        style={"marginBottom": "12px"},
                    ),
                    html.Label("Área do Curso", className="filter-label"),
                    dcc.Dropdown(
                        id="sim-area",
                        options=[
                            {"label": "Gestão e Negócios", "value": "Gestao e Negocios"},
                            {"label": "Saúde", "value": "Saude"},
                            {"label": "Educação e Licenciaturas", "value": "Educacao e Licenciaturas"},
                            {"label": "Engenharias", "value": "Engenharias"},
                            {"label": "Direito", "value": "Direito"},
                            {"label": "Tecnologia e TI", "value": "Tecnologia e TI"},
                            {"label": "Outros", "value": "Outros"},
                        ],
                        value="Tecnologia e TI",
                        clearable=False,
                        style={"marginBottom": "12px"},
                    ),
                    html.Div(
                        style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "10px", "marginBottom": "12px"},
                        children=[
                            html.Div([
                                html.Label("Sexo", className="filter-label"),
                                dcc.Dropdown(
                                    id="sim-sexo",
                                    options=[{"label": "Feminino", "value": "F"}, {"label": "Masculino", "value": "M"}],
                                    value="F",
                                    clearable=False,
                                ),
                            ]),
                            html.Div([
                                html.Label("PCD", className="filter-label"),
                                dcc.Dropdown(
                                    id="sim-pcd",
                                    options=[{"label": "Não", "value": "nao"}, {"label": "Sim", "value": "sim"}],
                                    value="nao",
                                    clearable=False,
                                ),
                            ]),
                        ],
                    ),
                    html.Label("Raça / Cor", className="filter-label"),
                    dcc.Dropdown(
                        id="sim-raca",
                        options=[
                            {"label": "Parda", "value": "Parda"},
                            {"label": "Branca", "value": "Branca"},
                            {"label": "Preta", "value": "Preta"},
                            {"label": "Amarela", "value": "Amarela"},
                            {"label": "Indígena", "value": "Indigena"},
                            {"label": "Não Informada", "value": "Nao Informada"},
                        ],
                        value="Parda",
                        clearable=False,
                    ),
                ],
            ),
            # Coluna Direita: Resultado, Veredito & SHAP Local
            html.Div(
                style={"display": "flex", "flexDirection": "column", "gap": "16px"},
                children=[
                    html.Div(
                        style=CARD_STYLE,
                        children=[
                            html.Div(
                                id="sim-veredito-header",
                                style={"display": "flex", "flexWrap": "wrap", "alignItems": "center", "justifyContent": "space-between", "gap": "12px", "marginBottom": "10px"},
                            ),
                            html.Div(
                                style={"display": "grid", "gridTemplateColumns": "minmax(240px, 320px) 1fr", "gap": "18px", "alignItems": "center"},
                                className="sim-res-grid",
                                children=[
                                    html.Div(
                                        style={"display": "flex", "flexDirection": "column", "alignItems": "center", "gap": "14px", "padding": "8px 0"},
                                        children=[
                                            html.Div(
                                                id="sim-donut-ring",
                                                className="donut-ring",
                                                style={"--integral-pct": "50.0%"},
                                                children=[
                                                    html.Div(id="sim-donut-center", className="donut-center"),
                                                ],
                                            ),
                                            html.Div(
                                                id="sim-donut-legend",
                                                style={"display": "flex", "gap": "16px", "flexWrap": "wrap", "justifyContent": "center", "fontSize": "12.5px", "color": "#334155", "fontWeight": "600"},
                                            ),
                                        ],
                                    ),
                                    html.Div(id="sim-resumo-box"),
                                ],
                            ),
                        ],
                    ),
                    html.Div(
                        style=CARD_STYLE,
                        children=[
                            dcc.Graph(id="sim-graf-shap", config=PLOT_CONFIG),
                        ],
                    ),
                ],
            ),
        ],
    )


# ---------------------------------------------------------------------------
# Inicialização do App Dash & Layout Global
# ---------------------------------------------------------------------------
app = Dash(
    __name__,
    title="Prouni 2019 — Dashboard de Ciência de Dados & ML",
    suppress_callback_exceptions=True,
)
server = app.server

app.index_string = """<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>
            * { box-sizing: border-box; }
            body {
                margin: 0;
                background-color: #F4F6FA;
                color: #1E293B;
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
            }
            .filter-label {
                display: block;
                font-size: 12px;
                font-weight: 600;
                color: #475569;
                margin-bottom: 5px;
            }
            .exec-table {
                width: 100%;
                border-collapse: collapse;
                font-size: 13px;
            }
            .tbl-th {
                text-align: left;
                padding: 10px 12px;
                background-color: #F8FAFC;
                color: #334155;
                font-weight: 700;
                border-bottom: 2px solid #E2E8F0;
                white-space: nowrap;
            }
            .tbl-td {
                padding: 9px 12px;
                border-bottom: 1px solid #E2E8F0;
                color: #1E293B;
                white-space: nowrap;
            }
            .tbl-td.num { font-variant-numeric: tabular-nums; }
            .custom-tab {
                background-color: #E8EEF7 !important;
                color: #334155 !important;
                border: 1px solid #CBD5E1 !important;
                border-bottom: none !important;
                border-radius: 10px 10px 0 0 !important;
                padding: 12px 18px !important;
                font-weight: 600 !important;
                font-size: 13.5px !important;
                margin-right: 6px !important;
            }
            .custom-tab--selected {
                background-color: #FFFFFF !important;
                color: #0B3D91 !important;
                border-top: 3px solid #0B3D91 !important;
                font-weight: 700 !important;
            }
            @property --integral-pct {
                syntax: '<percentage>';
                inherits: false;
                initial-value: 50%;
            }
            .donut-ring {
                width: 196px;
                height: 196px;
                border-radius: 50%;
                background: conic-gradient(#16A34A 0% var(--integral-pct), #EA580C var(--integral-pct) 100%);
                display: flex;
                align-items: center;
                justify-content: center;
                transition: --integral-pct 0.55s cubic-bezier(0.22, 1, 0.36, 1);
                box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08);
            }
            .donut-center {
                width: 130px;
                height: 130px;
                border-radius: 50%;
                background-color: #FFFFFF;
                display: flex;
                flex-direction: column;
                align-items: center;
                justify-content: center;
                text-align: center;
                box-shadow: inset 0 1px 3px rgba(15, 23, 42, 0.06);
            }
            @keyframes simFadeIn {
                from { opacity: 0.45; transform: translateY(3px); }
                to { opacity: 1; transform: translateY(0); }
            }
            .sim-fade {
                animation: simFadeIn 0.3s ease-out;
            }
            ._dash-loading {
                min-height: 100vh;
                display: flex;
                flex-direction: column;
                align-items: center;
                justify-content: center;
                text-align: center;
                padding: 24px;
                font-size: 0;
                color: #0B3D91;
                background-color: #F4F7FB;
            }
            ._dash-loading::before {
                content: "Carregando painel Prouni...";
                font-size: 18px;
                font-weight: 700;
                color: #0B3D91;
                margin-bottom: 10px;
            }
            ._dash-loading::after {
                content: "Este serviço está hospedado no plano gratuito do Render e entra em suspensão após inatividade. O primeiro carregamento pode levar até cerca de 2 minutos para despertar o servidor.";
                font-size: 13.5px;
                font-weight: 400;
                color: #475569;
                max-width: 520px;
                line-height: 1.5;
            }
            @media (max-width: 900px) {
                .sim-grid, .sim-res-grid {
                    grid-template-columns: 1fr !important;
                }
            }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>"""

app.layout = html.Div(
    style={"minHeight": "100vh", "display": "flex", "flexDirection": "column"},
    children=[
        # Header Navy Executivo
        html.Header(
            style={
                "background": f"linear-gradient(135deg, {COR_NAVY_DARK} 0%, {COR_NAVY} 60%, #1D4ED8 100%)",
                "color": "#FFFFFF",
                "padding": "22px 28px",
                "boxShadow": "0 4px 12px rgba(11, 61, 145, 0.18)",
            },
            children=[
                html.Div(
                    style={"maxWidth": "1340px", "margin": "0 auto", "display": "flex", "flexWrap": "wrap", "justifyContent": "space-between", "alignItems": "center", "gap": "14px"},
                    children=[
                        html.Div([
                            html.Div(
                                "PROJETO INTERDISCIPLINAR DE SISTEMAS DE INFORMAÇÃO III • UFRPE",
                                style={"fontSize": "11px", "fontWeight": "700", "letterSpacing": "0.08em", "color": "#BFDBFE", "marginBottom": "4px"},
                            ),
                            html.H1(
                                "Prouni 2019 — Analytics, Clusterização, ML Explicável (SHAP) & Justiça",
                                style={"margin": 0, "fontSize": "22px", "fontWeight": "700", "lineHeight": "1.25"},
                            ),
                            html.Div(
                                f"Base 2019: {RESUMO_PREP['registros_apos_dropna']:,} bolsas válidas "
                                f"(de {RESUMO_PREP['total_registros_dataset']:,} no Prouni 2005–2019) • "
                                f"Amostra EDA do painel: {len(DF_AMOSTRA):,} • Modelo: Random Forest + TreeSHAP",
                                style={"fontSize": "13px", "color": "#DBEAFE", "marginTop": "5px"},
                            ),
                        ]),
                    ],
                )
            ],
        ),
        # Conteúdo Principal
        html.Main(
            style={"maxWidth": "1340px", "width": "100%", "margin": "20px auto", "padding": "0 20px 32px 20px", "flex": "1"},
            children=[
                dcc.Tabs(
                    id="main-tabs",
                    value="tab-eda",
                    style={"borderBottom": f"1px solid {COR_BORDER}", "marginBottom": "18px"},
                    children=[
                        dcc.Tab(label="1. Análise Exploratória & Clusterização", value="tab-eda", className="custom-tab", selected_className="custom-tab--selected"),
                        dcc.Tab(label="2. Treinamento & Comparação dos Modelos", value="tab-modelos", className="custom-tab", selected_className="custom-tab--selected"),
                        dcc.Tab(label="3. Explicabilidade (SHAP) & Justiça", value="tab-shap-fairness", className="custom-tab", selected_className="custom-tab--selected"),
                        dcc.Tab(label="4. Simulador Contrafactual (Ao Vivo)", value="tab-simulador", className="custom-tab", selected_className="custom-tab--selected"),
                    ],
                ),
                html.Div(id="tab-content"),
            ],
        ),
    ],
)


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------
@callback(Output("tab-content", "children"), Input("main-tabs", "value"))
def renderizar_aba(tab_value: str) -> html.Div:
    if tab_value == "tab-eda":
        return _render_tab_eda()
    if tab_value == "tab-modelos":
        return _render_tab_modelos()
    if tab_value == "tab-shap-fairness":
        return _render_tab_shap_fairness()
    return _render_tab_simulador()


@callback(
    Output("eda-kpis", "children"),
    Output("eda-graf-regiao-turno", "figure"),
    Output("eda-graf-area", "figure"),
    Output("eda-graf-cluster-idade", "figure"),
    Input("eda-filtro-regiao", "value"),
    Input("eda-filtro-area", "value"),
    Input("eda-filtro-turno", "value"),
    Input("eda-filtro-bolsa", "value"),
)
def atualizar_aba_eda(
    regioes: list[str] | None,
    areas: list[str] | None,
    turnos: list[str] | None,
    bolsas: list[str] | None,
) -> tuple[list[html.Div], go.Figure, go.Figure, go.Figure]:
    dff = DF_AMOSTRA
    if regioes:
        dff = dff[dff["REGIAO_BENEFICIARIO_BOLSA"].isin(regioes)]
    if areas:
        dff = dff[dff["AREA_CURSO"].isin(areas)]
    if turnos:
        dff = dff[dff["NOME_TURNO_CURSO_BOLSA"].isin(turnos)]
    if bolsas:
        dff = dff[dff["TIPO_BOLSA"].isin(bolsas)]

    n_total = len(dff)
    if n_total == 0:
        kpis = [
            _kpi_card("Registros Filtrados", "0", "0,0% da amostra", COR_NAVY),
            _kpi_card("% Bolsa Integral", "—", "Sem registros", COR_GREEN),
            _kpi_card("Idade Média Real", "—", "Sem registros", COR_BLUE),
            _kpi_card("% Ensino EAD", "—", "Sem registros", COR_ORANGE),
        ]
        return (
            kpis,
            _figura_vazia("Taxa de Bolsa Integral (%) por Região e Turno"),
            _figura_vazia("Distribuição por Área do Curso"),
            _figura_vazia("Distribuição de Idade Real por Cluster K-Means"),
        )

    pct_amostra = 100.0 * n_total / len(DF_AMOSTRA)
    pct_integral = 100.0 * float((dff["TIPO_BOLSA"] == "BOLSA INTEGRAL").mean())
    idade_media = float(dff["idade_real"].mean())
    idade_mediana = float(dff["idade_real"].median())
    pct_ead = 100.0 * float((dff["MODALIDADE_ENSINO_BOLSA"] == "EAD").mean())

    kpis = [
        _kpi_card("Registros Filtrados", f"{n_total:,}", f"{pct_amostra:.1f}% da amostra de 5.000", COR_NAVY),
        _kpi_card("% Bolsa Integral", f"{pct_integral:.1f}%", f"{100.0 - pct_integral:.1f}% Parcial 50%", COR_GREEN),
        _kpi_card("Idade Média Real", f"{idade_media:.1f} anos", f"Mediana: {idade_mediana:.0f} anos", COR_BLUE),
        _kpi_card("% Ensino EAD", f"{pct_ead:.1f}%", "Equivalente ao turno A Distância", COR_ORANGE),
    ]

    # 1. Taxa de Bolsa Integral (%) por Região e Turno
    agg_rt = (
        dff.assign(is_integral=(dff["TIPO_BOLSA"] == "BOLSA INTEGRAL").astype(float) * 100.0)
        .groupby(["REGIAO_BENEFICIARIO_BOLSA", "NOME_TURNO_CURSO_BOLSA"], as_index=False)
        .agg(taxa_integral=("is_integral", "mean"), n=("is_integral", "count"))
    )
    cores_turno = {
        "Noturno": COR_NAVY,
        "A Distancia": COR_ORANGE,
        "Matutino": COR_BLUE,
        "Vespertino": COR_TEAL,
        "Integral": COR_PURPLE,
    }
    fig_rt = go.Figure()
    for turno in sorted(agg_rt["NOME_TURNO_CURSO_BOLSA"].unique()):
        sub = agg_rt[agg_rt["NOME_TURNO_CURSO_BOLSA"] == turno]
        rotulo_turno = "A Distância (EAD)" if turno == "A Distancia" else turno
        fig_rt.add_trace(
            go.Bar(
                x=sub["REGIAO_BENEFICIARIO_BOLSA"],
                y=sub["taxa_integral"],
                name=rotulo_turno,
                marker_color=cores_turno.get(turno, COR_SLATE),
                customdata=sub["n"],
                hovertemplate=(
                    f"<b>{rotulo_turno}</b><br>"
                    "Região: %{x}<br>"
                    "Bolsa Integral: %{y:.1f}% (n=%{customdata})<extra></extra>"
                ),
            )
        )
    _aplicar_layout_padrao(fig_rt, "Taxa de Bolsa Integral (%) por Região e Turno", height=360)
    fig_rt.update_layout(barmode="group", legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    fig_rt.update_yaxes(title_text="% Bolsa Integral", range=[0, 105])

    # 2. Distribuição por Área do Curso (empilhada por Tipo de Bolsa)
    ct_area = (
        dff.groupby(["AREA_CURSO", "TIPO_BOLSA"], as_index=False)
        .size()
        .rename(columns={"size": "n"})
    )
    ordem_areas = (
        ct_area.groupby("AREA_CURSO")["n"].sum().sort_values(ascending=True).index.tolist()
    )
    fig_area = go.Figure()
    for bolsa, cor in [("BOLSA INTEGRAL", COR_NAVY), ("BOLSA PARCIAL 50%", COR_ORANGE)]:
        sub_n = (
            ct_area[ct_area["TIPO_BOLSA"] == bolsa]
            .set_index("AREA_CURSO")["n"]
            .reindex(ordem_areas, fill_value=0)
        )
        fig_area.add_trace(
            go.Bar(
                y=ordem_areas,
                x=sub_n,
                name=bolsa.title(),
                orientation="h",
                marker_color=cor,
                hovertemplate="<b>%{y}</b><br>" + bolsa.title() + ": %{x:,} bolsas<extra></extra>",
            )
        )
    _aplicar_layout_padrao(fig_area, "Distribuição por Área do Curso e Tipo de Bolsa", height=360)
    fig_area.update_layout(
        barmode="stack",
        margin=dict(l=175, r=24, t=58, b=42),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig_area.update_xaxes(title_text="Número de Bolsistas")

    # 3. Distribuição de Idade Real por Cluster K-Means
    fig_clust = go.Figure()
    cores_cluster = {
        "Cluster 0 (Adultos / EAD)": COR_ORANGE,
        "Cluster 1 (Jovens / Noturno)": COR_NAVY,
    }
    for cname in sorted(dff["cluster_kmeans"].unique()):
        sub_idade = dff.loc[dff["cluster_kmeans"] == cname, "idade_real"]
        fig_clust.add_trace(
            go.Histogram(
                x=sub_idade,
                name=f"{cname} (n={len(sub_idade):,})",
                opacity=0.68,
                nbinsx=28,
                marker_color=cores_cluster.get(cname, COR_BLUE),
                hovertemplate=f"<b>{cname}</b><br>Idade: %{{x}} anos<br>Qtd: %{{y}}<extra></extra>",
            )
        )
    _aplicar_layout_padrao(fig_clust, "Distribuição de Idade Real por Cluster K-Means", height=350)
    fig_clust.update_layout(
        barmode="overlay",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig_clust.update_xaxes(title_text="Idade Real (anos)")
    fig_clust.update_yaxes(title_text="Frequência")

    return kpis, fig_rt, fig_area, fig_clust


@callback(
    Output("modelos-graf-comparacao", "figure"),
    Output("modelos-tabela-titulo", "children"),
    Output("modelos-tabela-container", "children"),
    Input("modelos-split-radio", "value"),
)
def atualizar_aba_modelos(split_val: str) -> tuple[go.Figure, str, html.Table]:
    is_teste = split_val == "teste"
    df_sel = DATA["df_teste"] if is_teste else DATA["df_treino"]
    subtitulo_n = "Teste (n = 3.000)" if is_teste else "Treino (n = 12.000)"

    metricas_nomes = [
        "Acurácia",
        "F1-Macro",
        "Precisão Integral",
        "Recall Parcial 50%",
        "ROC-AUC",
    ]
    fig = go.Figure()
    cores = {"Regressão Logística": COR_TEAL, "Random Forest": COR_NAVY}

    for modelo in ["Regressão Logística", "Random Forest"]:
        sub = df_sel[df_sel["modelo"] == modelo].set_index("classe_ou_agregado")
        vals = [
            float(sub.loc["Macro Avg", "accuracy"]) * 100.0,
            float(sub.loc["Macro Avg", "f1_score"]) * 100.0,
            float(sub.loc["Classe 1 (Integral)", "precision"]) * 100.0,
            float(sub.loc["Classe 0 (Parcial 50%)", "recall"]) * 100.0,
            float(sub.loc["Macro Avg", "roc_auc"]) * 100.0,
        ]
        fig.add_trace(
            go.Bar(
                x=metricas_nomes,
                y=vals,
                name=modelo,
                marker_color=cores[modelo],
                text=[f"{v:.1f}%" for v in vals],
                textposition="outside",
                hovertemplate=f"<b>{modelo}</b><br>%{{x}}: %{{y:.2f}}%<extra></extra>",
            )
        )

    _aplicar_layout_padrao(fig, f"Comparação Regressão Logística vs. Random Forest — {subtitulo_n}", height=380)
    fig.update_layout(
        barmode="group",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_yaxes(title_text="Desempenho (%)", range=[0, 102])

    # Tabela completa combinada (Treino + Teste para inspeção direta)
    df_t1 = DATA["df_treino"].copy()
    df_t1.insert(0, "Conjunto", "Treino (12.000)")
    df_t2 = DATA["df_teste"].copy()
    df_t2.insert(0, "Conjunto", "Teste (3.000)")
    df_full = pd.concat([df_t2, df_t1], ignore_index=True) if is_teste else pd.concat([df_t1, df_t2], ignore_index=True)

    headers = ["Conjunto", "Modelo", "Classe / Agregado", "Precision", "Recall", "F1-Score", "Support", "Accuracy", "ROC-AUC"]
    rows = []
    for _, r in df_full.iterrows():
        destaque = "Macro Avg" in str(r["classe_ou_agregado"])
        bg = "#F8FAFC" if destaque else "#FFFFFF"
        fw = "700" if destaque else "400"
        rows.append(
            html.Tr(
                style={"backgroundColor": bg, "fontWeight": fw},
                children=[
                    html.Td(r["Conjunto"], className="tbl-td"),
                    html.Td(r["modelo"], className="tbl-td"),
                    html.Td(r["classe_ou_agregado"], className="tbl-td"),
                    html.Td(f"{r['precision']:.4f}", className="tbl-td num"),
                    html.Td(f"{r['recall']:.4f}", className="tbl-td num"),
                    html.Td(f"{r['f1_score']:.4f}", className="tbl-td num"),
                    html.Td(f"{int(r['support']):,}", className="tbl-td num"),
                    html.Td(f"{r['accuracy']:.4f}", className="tbl-td num"),
                    html.Td(f"{r['roc_auc']:.4f}", className="tbl-td num"),
                ],
            )
        )

    tabela = html.Table(
        className="exec-table",
        children=[
            html.Thead(html.Tr([html.Th(h, className="tbl-th") for h in headers])),
            html.Tbody(rows),
        ],
    )
    titulo_tbl = f"Métricas Detalhadas por Classe (Prioridade: {subtitulo_n})"
    return fig, titulo_tbl, tabela


@callback(
    Output("fairness-kpis-container", "children"),
    Output("fairness-graf-grupos", "figure"),
    Input("fairness-attr-dropdown", "value"),
)
def atualizar_aba_fairness(attr: str) -> tuple[html.Div, go.Figure]:
    df_res = DATA["df_fair_resumo"]
    df_grp = DATA["df_fair_grupo"]

    sub_res = df_res[df_res["atributo_sensivel"] == attr]
    sub_grp = df_grp[df_grp["atributo_sensivel"] == attr]

    blocos_modelo = []
    for modelo in ["Regressão Logística", "Random Forest"]:
        row_df = sub_res[sub_res["modelo"] == modelo]
        if row_df.empty:
            continue
        r = row_df.iloc[0]
        cor = COR_NAVY if "Random" in modelo else COR_TEAL
        blocos_modelo.append(
            html.Div(
                style={**CARD_STYLE, "flex": "1 1 420px", "borderTop": f"4px solid {cor}"},
                children=[
                    html.Div(
                        f"{modelo} • Avaliados: n={int(r['n_avaliado']):,} | Excluídos (<30): {r['grupos_excluidos_lt30']}",
                        style={"fontWeight": "700", "fontSize": "14px", "color": COR_NAVY_DARK, "marginBottom": "12px"},
                    ),
                    html.Div(
                        style={"display": "grid", "gridTemplateColumns": "repeat(3, 1fr)", "gap": "10px"},
                        children=[
                            html.Div([
                                html.Div("Demographic Parity Diff ↓", style={"fontSize": "11px", "color": COR_MUTED, "fontWeight": "600"}),
                                html.Div(f"{r['demographic_parity_difference']:.4f}", style={"fontSize": "21px", "fontWeight": "700", "color": cor}),
                                html.Div("Ideal: 0,0000", style={"fontSize": "11px", "color": COR_SLATE}),
                            ]),
                            html.Div([
                                html.Div("Demographic Parity Ratio ↑", style={"fontSize": "11px", "color": COR_MUTED, "fontWeight": "600"}),
                                html.Div(f"{r['demographic_parity_ratio']:.4f}", style={"fontSize": "21px", "fontWeight": "700", "color": cor}),
                                html.Div("Regra 80%: ≥ 0,80", style={"fontSize": "11px", "color": COR_SLATE}),
                            ]),
                            html.Div([
                                html.Div("Equalized Odds Diff ↓", style={"fontSize": "11px", "color": COR_MUTED, "fontWeight": "600"}),
                                html.Div(f"{r['equalized_odds_difference']:.4f}", style={"fontSize": "21px", "fontWeight": "700", "color": cor}),
                                html.Div("Ideal: 0,0000", style={"fontSize": "11px", "color": COR_SLATE}),
                            ]),
                        ],
                    ),
                ],
            )
        )

    kpis_div = html.Div(style={"display": "flex", "flexWrap": "wrap", "gap": "16px"}, children=blocos_modelo)

    fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.08,
        subplot_titles=(
            "Taxa de Previsão de Bolsa Integral (Selection Rate)",
            "F1-Score por Subgrupo",
        ),
    )
    cores = {"Regressão Logística": COR_TEAL, "Random Forest": COR_NAVY}

    for idx_m, modelo in enumerate(["Regressão Logística", "Random Forest"]):
        m_sub = sub_grp[sub_grp["modelo"] == modelo]
        grupos_label = [f"{g} (n={int(n)})" for g, n in zip(m_sub["grupo"], m_sub["n_grupo"])]
        fig.add_trace(
            go.Bar(
                x=grupos_label,
                y=m_sub["selection_rate"] * 100.0,
                name=modelo,
                legendgroup=modelo,
                showlegend=True,
                marker_color=cores[modelo],
                text=[f"{v * 100:.1f}%" for v in m_sub["selection_rate"]],
                textposition="outside",
                hovertemplate=f"<b>{modelo}</b><br>%{{x}}<br>Selection Rate: %{{y:.1f}}%<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Bar(
                x=grupos_label,
                y=m_sub["f1_score"] * 100.0,
                name=modelo,
                legendgroup=modelo,
                showlegend=False,
                marker_color=cores[modelo],
                text=[f"{v * 100:.1f}%" for v in m_sub["f1_score"]],
                textposition="outside",
                hovertemplate=f"<b>{modelo}</b><br>%{{x}}<br>F1-Score: %{{y:.1f}}%<extra></extra>",
            ),
            row=1,
            col=2,
        )

    nomes_attr = {
        "SEXO_BENEFICIARIO_BOLSA": "Sexo",
        "RACA_BENEFICIARIO_BOLSA": "Raça / Cor",
        "REGIAO_BENEFICIARIO_BOLSA": "Região",
    }
    fig.update_layout(
        title=dict(
            text=f"Desempenho e Taxa de Seleção por Subgrupo — {nomes_attr.get(attr, attr)}",
            font=dict(size=15, color=COR_NAVY_DARK),
        ),
        barmode="group",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif", color="#1E293B", size=12),
        height=400,
        margin=dict(l=48, r=24, t=82, b=52),
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=False, linecolor="#CBD5E1")
    fig.update_yaxes(gridcolor="#F1F5F9", linecolor="#CBD5E1", range=[0, 105])
    fig.update_yaxes(title_text="% Previsto Integral", row=1, col=1)
    fig.update_yaxes(title_text="F1-Score (%)", row=1, col=2)

    return kpis_div, fig


@callback(
    Output("sim-veredito-header", "children"),
    Output("sim-donut-ring", "style"),
    Output("sim-donut-center", "children"),
    Output("sim-donut-legend", "children"),
    Output("sim-resumo-box", "children"),
    Output("sim-graf-shap", "figure"),
    Input("sim-idade", "value"),
    Input("sim-regiao", "value"),
    Input("sim-turno", "value"),
    Input("sim-area", "value"),
    Input("sim-sexo", "value"),
    Input("sim-raca", "value"),
    Input("sim-pcd", "value"),
)
def atualizar_simulador(
    idade: int,
    regiao: str,
    turno: str,
    area: str,
    sexo: str,
    raca: str,
    pcd: str,
) -> tuple[list[Any], dict[str, Any], list[Any], list[Any], html.Div, go.Figure]:
    bundle = DATA["bundle"]
    explainer = DATA["explainer"]

    idade_int = int(idade) if idade is not None else 22
    df_input = pd.DataFrame(
        [
            {
                "idade_real": idade_int,
                "SEXO_BENEFICIARIO_BOLSA": sexo,
                "RACA_BENEFICIARIO_BOLSA": raca,
                "BENEFICIARIO_DEFICIENTE_FISICO": pcd,
                "REGIAO_BENEFICIARIO_BOLSA": regiao,
                "NOME_TURNO_CURSO_BOLSA": turno,
                "AREA_CURSO": area,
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
    is_integral = prob_integral >= 0.5
    veredito = "BOLSA INTEGRAL (100%)" if is_integral else "BOLSA PARCIAL (50%)"

    raw_shap = explainer.shap_values(X_proc)
    shap_vals, base_val = _extrair_shap_local_classe_positiva(
        raw_shap, explainer.expected_value
    )

    feature_names: list[str] = bundle["feature_names"]
    shap_floats = [float(v) for v in shap_vals]
    soma_abs_total = sum(abs(v) for v in shap_floats)
    soma_integral_pp = sum(v for v in shap_floats if v > 0) * 100.0
    soma_parcial_pp = sum(v for v in shap_floats if v < 0) * 100.0

    fatores_ordenados = sorted(
        zip(feature_names, shap_floats, x_row),
        key=lambda item: abs(item[1]),
        reverse=True,
    )
    todos_itens = [
        {
            "fator": formatar_nome_feature_contextual(
                feat,
                ativo=(True if feat == "idade_real" else bool(val_x > 0.5)),
                idade_real=idade_int,
            ),
            "impacto": val,
            "impacto_pp": val * 100.0,
            "peso_relativo_pct": (abs(val) / soma_abs_total * 100.0) if soma_abs_total > 0 else 0.0,
            "direcao": "integral" if val >= 0 else "parcial",
        }
        for feat, val, val_x in fatores_ordenados
    ]
    top8 = todos_itens[:8]
    resumo_texto = _montar_resumo_explicacao(todos_itens)

    # Cabeçalho do veredito
    badge_style = {
        "backgroundColor": "#DCFCE7" if is_integral else "#FFEDD5",
        "color": "#166534" if is_integral else "#9A3412",
        "border": f"1px solid {'#86EFAC' if is_integral else '#FDBA74'}",
        "padding": "6px 14px",
        "borderRadius": "999px",
        "fontWeight": "700",
        "fontSize": "14px",
    }
    header_children = [
        html.Div(
            "Resultado da Predição ao Vivo (Random Forest)",
            style={"fontWeight": "700", "fontSize": "15px", "color": COR_NAVY_DARK},
        ),
        html.Span(veredito, style=badge_style),
    ]

    # Donut Animado via CSS (@property --integral-pct)
    prob_vencedora = prob_integral if is_integral else prob_parcial
    rotulo_vencedor = "Bolsa Integral" if is_integral else "Parcial 50%"
    cor_vencedora = COR_GREEN if is_integral else COR_ORANGE

    donut_style = {"--integral-pct": f"{prob_integral * 100:.2f}%"}
    donut_center = [
        html.Div(
            f"{prob_vencedora * 100:.1f}%",
            style={"fontSize": "26px", "fontWeight": "800", "color": cor_vencedora, "lineHeight": "1.1"},
        ),
        html.Div(
            rotulo_vencedor,
            style={"fontSize": "12px", "fontWeight": "700", "color": COR_SLATE, "marginTop": "4px"},
        ),
    ]
    donut_legend = [
        html.Span(
            style={"display": "inline-flex", "alignItems": "center", "gap": "6px"},
            children=[
                html.Span(style={"width": "11px", "height": "11px", "borderRadius": "3px", "backgroundColor": COR_GREEN, "display": "inline-block"}),
                f"Integral ({prob_integral * 100:.1f}%)",
            ],
        ),
        html.Span(
            style={"display": "inline-flex", "alignItems": "center", "gap": "6px"},
            children=[
                html.Span(style={"width": "11px", "height": "11px", "borderRadius": "3px", "backgroundColor": COR_ORANGE, "display": "inline-block"}),
                f"Parcial 50% ({prob_parcial * 100:.1f}%)",
            ],
        ),
    ]

    # Caixa de Resumo em Português
    resumo_box = html.Div(
        className="sim-fade",
        children=[
            html.Div(
                resumo_texto,
                style={
                    "backgroundColor": "#F8FAFC",
                    "borderLeft": f"4px solid {COR_GREEN if is_integral else COR_ORANGE}",
                    "padding": "12px 14px",
                    "borderRadius": "8px",
                    "fontSize": "14px",
                    "lineHeight": "1.55",
                    "color": "#1E293B",
                    "marginBottom": "12px",
                },
            ),
            html.Div(
                style={"display": "grid", "gridTemplateColumns": "repeat(3, 1fr)", "gap": "10px"},
                children=[
                    html.Div(
                        style={"backgroundColor": "#F8FAFC", "padding": "10px", "borderRadius": "8px", "border": f"1px solid {COR_BORDER}"},
                        children=[
                            html.Div("Base SHAP (E[f(x)])", style={"fontSize": "11px", "color": COR_MUTED, "fontWeight": "600"}),
                            html.Div(f"{base_val * 100:.1f}%", style={"fontSize": "17px", "fontWeight": "700", "color": COR_NAVY_DARK}),
                        ],
                    ),
                    html.Div(
                        style={"backgroundColor": "#F0FDF4", "padding": "10px", "borderRadius": "8px", "border": "1px solid #BBF7D0"},
                        children=[
                            html.Div("Força pró-Integral", style={"fontSize": "11px", "color": "#166534", "fontWeight": "600"}),
                            html.Div(f"{soma_integral_pp:+.1f} p.p.", style={"fontSize": "17px", "fontWeight": "700", "color": COR_GREEN}),
                        ],
                    ),
                    html.Div(
                        style={"backgroundColor": "#FFF7ED", "padding": "10px", "borderRadius": "8px", "border": "1px solid #FED7AA"},
                        children=[
                            html.Div("Força pró-Parcial", style={"fontSize": "11px", "color": "#9A3412", "fontWeight": "600"}),
                            html.Div(f"{soma_parcial_pp:+.1f} p.p.", style={"fontSize": "17px", "fontWeight": "700", "color": COR_ORANGE}),
                        ],
                    ),
                ],
            ),
        ]
    )

    # Gráfico Divergente Horizontal Top 8 SHAP Local
    top8_rev = list(reversed(top8))
    nomes = [item["fator"] for item in top8_rev]
    pps = [item["impacto_pp"] for item in top8_rev]
    pesos = [item["peso_relativo_pct"] for item in top8_rev]
    cores_bar = [COR_GREEN if v >= 0 else COR_ORANGE for v in pps]
    textos = [f"{v:+.1f} p.p. ({w:.1f}%)" for v, w in zip(pps, pesos)]

    fig_shap = go.Figure(
        go.Bar(
            y=nomes,
            x=pps,
            orientation="h",
            marker_color=cores_bar,
            text=textos,
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Impacto: %{x:+.2f} p.p.<extra></extra>",
        )
    )
    fig_shap.add_vline(x=0, line_color="#64748B", line_width=1.5)
    max_abs = max((abs(v) for v in pps), default=5.0)
    lim = max(max_abs * 1.45, 4.0)
    _aplicar_layout_padrao(
        fig_shap,
        "Top 8 Contribuições Locais SHAP (Verde = Favorece Integral | Laranja = Favorece Parcial 50%)",
        height=370,
    )
    fig_shap.update_layout(margin=dict(l=225, r=60, t=54, b=42))
    fig_shap.update_xaxes(
        title_text="Impacto na Probabilidade de Bolsa Integral (pontos percentuais)",
        range=[-lim, lim],
        zeroline=True,
    )

    return header_children, donut_style, donut_center, donut_legend, resumo_box, fig_shap


# ---------------------------------------------------------------------------
# Endpoints REST (/health e /predict) integrados ao mesmo servidor Flask/Dash
# Permite que o aplicativo Flutter consuma o mesmo deploy do Render!
# ---------------------------------------------------------------------------
@server.after_request
def _add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


def _calcular_ranking_global_api(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    importancias = getattr(bundle["model"], "feature_importances_", None)
    feature_names = list(bundle["feature_names"])
    if importancias is None or len(importancias) != len(feature_names):
        return []
    agrupado: dict[str, float] = {}
    for feat, imp in zip(feature_names, importancias):
        if feat == "idade_real":
            cat = "Idade"
        elif feat.startswith("NOME_TURNO_CURSO_BOLSA_"):
            cat = "Turno / Modalidade"
        elif feat.startswith("REGIAO_BENEFICIARIO_BOLSA_"):
            cat = "Região"
        elif feat.startswith("AREA_CURSO_"):
            cat = "Área do Curso"
        elif feat.startswith("RACA_BENEFICIARIO_BOLSA_"):
            cat = "Raça / Cor"
        elif feat.startswith("SEXO_BENEFICIARIO_BOLSA_"):
            cat = "Sexo"
        else:
            cat = "PCD"
        agrupado[cat] = agrupado.get(cat, 0.0) + float(imp)
    top5 = sorted(agrupado.items(), key=lambda x: x[1], reverse=True)[:5]
    soma_top5 = sum(v for _, v in top5) or 1.0
    return [{"categoria": k, "peso_pct": round(v / soma_top5 * 100.0, 1)} for k, v in top5]


@server.route("/health", methods=["GET"])
def api_health():
    bundle = DATA["bundle"]
    return jsonify({
        "status": "ok",
        "modelo": "Random Forest",
        "metricas_teste": bundle.get("metricas_teste", {}),
    })


@server.route("/predict", methods=["POST", "OPTIONS"])
def api_predict():
    if request.method == "OPTIONS":
        return ("", 204)
    payload = request.get_json(silent=True) or {}
    bundle = DATA["bundle"]
    explainer = DATA["explainer"]

    idade_int = int(payload.get("idade_real", 22))
    df_input = pd.DataFrame([{
        "idade_real": idade_int,
        "SEXO_BENEFICIARIO_BOLSA": payload.get("sexo", "F"),
        "RACA_BENEFICIARIO_BOLSA": payload.get("raca", "Parda"),
        "BENEFICIARIO_DEFICIENTE_FISICO": payload.get("pcd", "nao"),
        "REGIAO_BENEFICIARIO_BOLSA": payload.get("regiao", "SUDESTE"),
        "NOME_TURNO_CURSO_BOLSA": payload.get("turno", "Noturno"),
        "AREA_CURSO": payload.get("area_curso", "Gestao e Negocios"),
    }])
    X_proc = bundle["preprocessador"].transform(df_input)
    probs = bundle["model"].predict_proba(X_proc)[0]
    prob_parcial = float(probs[0])
    prob_integral = float(probs[1])
    classe_codigo = 1 if prob_integral >= 0.5 else 0
    previsao = "BOLSA INTEGRAL" if classe_codigo == 1 else "BOLSA PARCIAL 50%"

    shap_vals, base_val = _extrair_shap_local_classe_positiva(
        explainer.shap_values(X_proc),
        explainer.expected_value,
    )
    feature_names = list(bundle["feature_names"])
    valores_x = np.asarray(X_proc)[0]

    soma_abs_total = float(sum(abs(float(v)) for v in shap_vals))
    soma_integral_pp = round(float(sum(float(v) for v in shap_vals if float(v) > 0)) * 100.0, 1)
    soma_parcial_pp = round(float(sum(float(v) for v in shap_vals if float(v) < 0)) * 100.0, 1)

    fatores_ord = sorted(
        zip(feature_names, shap_vals, valores_x),
        key=lambda item: abs(float(item[1])),
        reverse=True,
    )
    todos_itens = [
        {
            "fator": formatar_nome_feature_contextual(feat, float(val_x), idade_real=idade_int),
            "impacto": round(float(val), 4),
            "impacto_pp": round(float(val) * 100.0, 1),
            "peso_relativo_pct": round((abs(float(val)) / soma_abs_total * 100.0) if soma_abs_total > 0 else 0.0, 1),
            "direcao": "integral" if float(val) >= 0 else "parcial",
            "ativo": True if feat == "idade_real" else bool(float(val_x) > 0.5),
        }
        for feat, val, val_x in fatores_ord
    ]

    return jsonify({
        "previsao": previsao,
        "classe_codigo": classe_codigo,
        "probabilidade_integral": round(prob_integral, 4),
        "probabilidade_parcial": round(prob_parcial, 4),
        "valor_base_shap": round(base_val, 4),
        "soma_favor_integral_pp": soma_integral_pp,
        "soma_favor_parcial_pp": soma_parcial_pp,
        "resumo_explicacao": _montar_resumo_explicacao(todos_itens),
        "explicacao_shap": todos_itens[:8],
        "ranking_global": _calcular_ranking_global_api(bundle),
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8050"))
    app.run(debug=False, host="0.0.0.0", port=port)
