"""Etapa 1: Pré-processamento, limpeza, correção temporal da idade e engenharia de atributos."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import kagglehub
import pandas as pd
from sklearn.model_selection import train_test_split

DATASET_SLUG = "lfarhat/brasil-students-scholarship-prouni-20052019"
CSV_FILENAME = "prouni_2005_2019.csv"

COLUNAS_RELEVANTES = [
    "ANO_CONCESSAO_BOLSA",
    "TIPO_BOLSA",
    "MODALIDADE_ENSINO_BOLSA",
    "NOME_CURSO_BOLSA",
    "NOME_TURNO_CURSO_BOLSA",
    "SEXO_BENEFICIARIO_BOLSA",
    "RACA_BENEFICIARIO_BOLSA",
    "DT_NASCIMENTO_BENEFICIARIO",
    "BENEFICIARIO_DEFICIENTE_FISICO",
    "REGIAO_BENEFICIARIO_BOLSA",
    "idade",
]

COLUNAS_MODELO = [
    "idade_real",
    "SEXO_BENEFICIARIO_BOLSA",
    "RACA_BENEFICIARIO_BOLSA",
    "BENEFICIARIO_DEFICIENTE_FISICO",
    "REGIAO_BENEFICIARIO_BOLSA",
    "NOME_TURNO_CURSO_BOLSA",
    "AREA_CURSO",
]

COLUNAS_OBRIGATORIAS = [
    "idade_real",
    "SEXO_BENEFICIARIO_BOLSA",
    "RACA_BENEFICIARIO_BOLSA",
    "BENEFICIARIO_DEFICIENTE_FISICO",
    "REGIAO_BENEFICIARIO_BOLSA",
    "MODALIDADE_ENSINO_BOLSA",
    "NOME_TURNO_CURSO_BOLSA",
    "AREA_CURSO",
    "TIPO_BOLSA",
]

# Regras ordenadas de mapeamento de cursos para Grandes Áreas.
# Padrões toleram tanto acentuação normalizada quanto artefatos de codificação do CSV original
# (ex.: "AdministraAAo", "EducaAAo FAsica", "CiAancias ContAbeis", "HistA3ria", "LogAstica").
REGRAS_AREA_CURSO: list[tuple[str, tuple[str, ...]]] = [
    (
        "Saude",
        (
            r"ENFERMAG",
            r"MEDICIN",
            r"FARMAC",
            r"PSICOLOG",
            r"FISIOTERAP",
            r"ODONTOLOG",
            r"NUTRIC",
            r"NUTRIAAO",
            r"BIOMEDIC",
            r"EDUCA.{0,4}\s+F.{0,2}SIC",
            r"VETERIN",
        ),
    ),
    (
        "Direito",
        (r"\bDIREIT",),
    ),
    (
        "Gestao e Negocios",
        (
            r"ADMINISTR",
            r"CONT.{0,2}BE",
            r"GEST.{0,2}O",
            r"MARKETING",
            r"LOG.{0,2}STIC",
            r"ECONOM",
            r"RECURSOS\s+HUMANOS",
            r"PROCESSOS\s+GERENC",
        ),
    ),
    (
        "Tecnologia e TI",
        (
            r"COMPUTA",
            r"SISTEMA",
            r"AN.{0,2}LISE\s+E\s+DESENVOLVIMENTO",
            r"INFORMATIC",
            r"\bREDES\b",
            r"\bDADOS\b",
            r"SOFTWARE",
        ),
    ),
    (
        "Engenharias",
        (
            r"ENGENHAR",
            r"ARQUITET",
        ),
    ),
    (
        "Educacao e Licenciaturas",
        (
            r"PEDAGOG",
            r"\bLETRAS\b",
            r"HIST.{0,2}RI",
            r"MATEM.{0,2}T",
            r"GEOGRAF",
            r"BIOLOG",
            r"CI.{0,3}NCIAS\s+BIOL",
            r"LICENCIAT",
        ),
    ),
]


def _normalizar_texto_ascii(texto: Any) -> str:
    """Converte texto para maiúsculas sem acentos para comparação robusta."""
    if pd.isna(texto):
        return ""
    normalizado = unicodedata.normalize("NFKD", str(texto))
    ascii_str = normalizado.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", ascii_str.upper()).strip()


def classificar_area_curso(nome_curso: Any) -> str:
    """Mapeia o nome do curso do Prouni em uma das 7 Grandes Áreas."""
    texto = _normalizar_texto_ascii(nome_curso)
    if not texto:
        return "Outros"
    for area, padroes in REGRAS_AREA_CURSO:
        for padrao in padroes:
            if re.search(padrao, texto):
                return area
    return "Outros"


def _localizar_csv(dataset_dir: Path) -> Path:
    """Localiza o arquivo CSV do Prouni dentro do diretório baixado pelo kagglehub."""
    candidato = dataset_dir / CSV_FILENAME
    if candidato.exists():
        return candidato
    csvs = list(dataset_dir.rglob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"Nenhum arquivo CSV encontrado em {dataset_dir}")
    return csvs[0]


def carregar_e_preparar_dados(
    sample_size: int = 15000,
    random_state: int = 42,
    output_res_dir: str | Path = "resultados",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Carrega o Prouni (2005–2019), filtra 2019, corrige idade e retorna amostra estratificada."""
    print("[Etapa 1] Localizando/baixando dataset via kagglehub...")
    dataset_dir = Path(kagglehub.dataset_download(DATASET_SLUG))
    csv_path = _localizar_csv(dataset_dir)
    print(f"[Etapa 1] CSV localizado: {csv_path}")

    total_registros_dataset = 0
    chunks_2019: list[pd.DataFrame] = []

    for chunk in pd.read_csv(
        csv_path,
        usecols=COLUNAS_RELEVANTES,
        chunksize=200_000,
        low_memory=False,
    ):
        total_registros_dataset += len(chunk)
        chunk_2019 = chunk[chunk["ANO_CONCESSAO_BOLSA"] == 2019]
        if not chunk_2019.empty:
            chunks_2019.append(chunk_2019.copy())

    if not chunks_2019:
        raise ValueError("Nenhum registro encontrado para ANO_CONCESSAO_BOLSA == 2019.")

    df = pd.concat(chunks_2019, ignore_index=True)
    registros_2019_bruto = int(len(df))

    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype("string").str.strip()
        df.loc[df[col] == "", col] = pd.NA

    # Garantir alvo estritamente binário (Integral vs. Parcial 50%)
    n_antes_bolsa = len(df)
    df = df[df["TIPO_BOLSA"].isin(["BOLSA INTEGRAL", "BOLSA PARCIAL 50%"])].copy()
    bolsas_complementares_removidas = int(n_antes_bolsa - len(df))

    # Correção temporal da idade (idade original no dataset refere-se a um ano fixo posterior)
    idade_original_media = (
        float(pd.to_numeric(df["idade"], errors="coerce").mean())
        if "idade" in df.columns
        else None
    )
    dt_nascimento = pd.to_datetime(df["DT_NASCIMENTO_BENEFICIARIO"], errors="coerce")
    df["idade_real"] = df["ANO_CONCESSAO_BOLSA"].astype(int) - dt_nascimento.dt.year

    if "idade" in df.columns:
        df = df.drop(columns=["idade"])

    n_antes_idade = len(df)
    df = df[df["idade_real"].between(16, 80, inclusive="both")].copy()
    df["idade_real"] = df["idade_real"].astype(int)
    registros_apos_filtro_idade = int(len(df))
    idade_fora_faixa_ou_invalida = int(n_antes_idade - registros_apos_filtro_idade)

    # Mapeamento eficiente de cursos únicos para Grandes Áreas
    cursos_unicos = df["NOME_CURSO_BOLSA"].dropna().unique()
    mapa_cursos = {curso: classificar_area_curso(curso) for curso in cursos_unicos}
    df["AREA_CURSO"] = df["NOME_CURSO_BOLSA"].map(mapa_cursos).fillna("Outros")

    # Remoção de valores ausentes nas colunas de análise e modelagem
    df = df.dropna(subset=COLUNAS_OBRIGATORIAS).copy()
    registros_apos_dropna = int(len(df))

    # Converter strings para object padrão para compatibilidade plena com scikit-learn/shap/fairlearn
    for col in df.select_dtypes(include=["string"]).columns:
        df[col] = df[col].astype(str)

    # Verificação de colinearidade entre MODALIDADE_ENSINO_BOLSA e NOME_TURNO_CURSO_BOLSA
    ead_mask = df["MODALIDADE_ENSINO_BOLSA"] == "EAD"
    distancia_mask = df["NOME_TURNO_CURSO_BOLSA"] == "A Distancia"
    equivalencia_ead_distancia = float((ead_mask == distancia_mask).mean())

    # Amostragem estratificada por TIPO_BOLSA
    if sample_size and len(df) > sample_size:
        df_amostra, _ = train_test_split(
            df,
            train_size=sample_size,
            stratify=df["TIPO_BOLSA"],
            random_state=random_state,
        )
        df_amostra = df_amostra.reset_index(drop=True)
    else:
        df_amostra = df.reset_index(drop=True)

    stats_dict: dict[str, Any] = {
        "dataset_slug": DATASET_SLUG,
        "csv_path": str(csv_path),
        "ano_filtrado": 2019,
        "total_registros_dataset": int(total_registros_dataset),
        "registros_2019_bruto": registros_2019_bruto,
        "bolsas_complementares_removidas": bolsas_complementares_removidas,
        "idade_fora_faixa_ou_invalida": idade_fora_faixa_ou_invalida,
        "registros_apos_filtro_idade": registros_apos_filtro_idade,
        "registros_apos_dropna": registros_apos_dropna,
        "amostra_estratificada_n": int(len(df_amostra)),
        "idade_original_media_2019": (
            round(idade_original_media, 2) if idade_original_media is not None else None
        ),
        "idade_real_stats_amostra": {
            "media": round(float(df_amostra["idade_real"].mean()), 2),
            "mediana": float(df_amostra["idade_real"].median()),
            "desvio_padrao": round(float(df_amostra["idade_real"].std()), 2),
            "min": int(df_amostra["idade_real"].min()),
            "max": int(df_amostra["idade_real"].max()),
        },
        "equivalencia_ead_vs_turno_a_distancia": round(equivalencia_ead_distancia, 6),
        "nota_colinearidade": (
            "MODALIDADE_ENSINO_BOLSA foi mantida no DataFrame apenas para EDA/relatório e "
            "excluída das features dos modelos, pois NOME_TURNO_CURSO_BOLSA == 'A Distancia' "
            "codifica integralmente a modalidade EAD."
        ),
        "distribuicao_tipo_bolsa_2019_limpo": {
            k: int(v) for k, v in df["TIPO_BOLSA"].value_counts().to_dict().items()
        },
        "distribuicao_tipo_bolsa_amostra": {
            k: int(v)
            for k, v in df_amostra["TIPO_BOLSA"].value_counts().to_dict().items()
        },
        "distribuicao_area_curso_amostra": {
            k: int(v)
            for k, v in df_amostra["AREA_CURSO"].value_counts().to_dict().items()
        },
        "colunas_modelo": COLUNAS_MODELO,
    }

    res_dir = Path(output_res_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    resumo_path = res_dir / "01_resumo_preprocessamento.json"
    with resumo_path.open("w", encoding="utf-8") as f:
        json.dump(stats_dict, f, ensure_ascii=False, indent=2)

    print(
        f"[Etapa 1] Concluída: {total_registros_dataset:,} linhas totais -> "
        f"{registros_2019_bruto:,} em 2019 -> {registros_apos_dropna:,} válidas -> "
        f"amostra n={len(df_amostra):,}."
    )
    return df_amostra, stats_dict
