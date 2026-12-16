"""Gera uma amostra estratificada leve (5.000 linhas) com rótulos K-Means para o Dashboard Dash."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

NUMERIC_COLS = ["idade_real"]
CATEGORICAL_COLS = [
    "SEXO_BENEFICIARIO_BOLSA",
    "RACA_BENEFICIARIO_BOLSA",
    "BENEFICIARIO_DEFICIENTE_FISICO",
    "REGIAO_BENEFICIARIO_BOLSA",
    "NOME_TURNO_CURSO_BOLSA",
    "AREA_CURSO",
]
COLUNAS_DASHBOARD = [
    "idade_real",
    "SEXO_BENEFICIARIO_BOLSA",
    "RACA_BENEFICIARIO_BOLSA",
    "BENEFICIARIO_DEFICIENTE_FISICO",
    "REGIAO_BENEFICIARIO_BOLSA",
    "MODALIDADE_ENSINO_BOLSA",
    "NOME_TURNO_CURSO_BOLSA",
    "AREA_CURSO",
    "TIPO_BOLSA",
    "cluster_kmeans",
]


def gerar_amostra_dashboard(
    sample_base: int = 15000,
    sample_dash: int = 5000,
    random_state: int = 42,
    output_path: Path | None = None,
) -> Path:
    """Carrega dados limpos, aplica PCA + K-Means (k=2) e salva amostra estratificada para o Dash."""
    mod_prep = importlib.import_module("src.01_preprocessamento")
    res_dir = ROOT_DIR / "resultados"
    res_dir.mkdir(parents=True, exist_ok=True)
    destino = output_path or (res_dir / "amostra_dashboard.csv")

    df, _ = mod_prep.carregar_e_preparar_dados(
        sample_size=sample_base,
        random_state=random_state,
        output_res_dir=res_dir,
    )

    preprocessador = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLS),
            (
                "cat",
                OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"),
                CATEGORICAL_COLS,
            ),
        ],
        verbose_feature_names_out=False,
    )
    X_scaled = preprocessador.fit_transform(df[NUMERIC_COLS + CATEGORICAL_COLS])
    X_pca = PCA(n_components=0.85, random_state=random_state).fit_transform(X_scaled)

    kmeans = KMeans(n_clusters=2, n_init=10, random_state=random_state)
    raw_labels = kmeans.fit_predict(X_pca)

    # Atribui rótulo semanticamente pela idade média (evita inversão arbitrária de IDs do K-Means)
    media_c0 = float(df.loc[raw_labels == 0, "idade_real"].mean())
    media_c1 = float(df.loc[raw_labels == 1, "idade_real"].mean())
    cluster_adultos = 0 if media_c0 >= media_c1 else 1
    mapa_rotulos = {
        cluster_adultos: "Cluster 0 (Adultos / EAD)",
        1 - cluster_adultos: "Cluster 1 (Jovens / Noturno)",
    }

    df = df.copy()
    df["cluster_kmeans"] = [mapa_rotulos[int(lbl)] for lbl in raw_labels]

    if len(df) > sample_dash:
        df_dash, _ = train_test_split(
            df[COLUNAS_DASHBOARD],
            train_size=sample_dash,
            stratify=df["TIPO_BOLSA"],
            random_state=random_state,
        )
        df_dash = df_dash.reset_index(drop=True)
    else:
        df_dash = df[COLUNAS_DASHBOARD].reset_index(drop=True)

    df_dash.to_csv(destino, index=False, encoding="utf-8")
    print(
        f"[Dashboard] Amostra salva em '{destino}' ({len(df_dash):,} linhas, "
        f"{destino.stat().st_size / 1024:.1f} KB)."
    )
    return destino


if __name__ == "__main__":
    gerar_amostra_dashboard()
