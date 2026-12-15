"""Etapa 2: Redução de dimensionalidade (PCA), Clusterização (K-Means vs. Ward) e EDA."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_COLS = ["idade_real"]
CATEGORICAL_COLS = [
    "SEXO_BENEFICIARIO_BOLSA",
    "RACA_BENEFICIARIO_BOLSA",
    "BENEFICIARIO_DEFICIENTE_FISICO",
    "REGIAO_BENEFICIARIO_BOLSA",
    "NOME_TURNO_CURSO_BOLSA",
    "AREA_CURSO",
]


def _preparar_matriz_clusterizacao(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Padroniza atributos numéricos (idade_real) e aplica One-Hot nos categóricos (0/1).

    Evita padronizar dummies binárias raras (o que explodiria distâncias euclidianas
    e geraria clusters unitários de outliers).
    """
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
    feature_names = list(preprocessador.get_feature_names_out())
    return X_scaled, feature_names


def _plotar_variancia_pca(pca_full: PCA, n_comp_85: int, out_path: Path) -> None:
    """Plota variância explicada individual e acumulada dos componentes principais."""
    var_ind = pca_full.explained_variance_ratio_ * 100
    var_acum = np.cumsum(var_ind)
    componentes = np.arange(1, len(var_ind) + 1)

    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
    ax.bar(componentes, var_ind, alpha=0.65, color="#2b6cb0", label="Variância Individual (%)")
    ax.plot(
        componentes,
        var_acum,
        color="#c53030",
        marker="o",
        markersize=4,
        linewidth=2,
        label="Variância Acumulada (%)",
    )
    ax.axhline(85, color="#2f855a", linestyle="--", linewidth=1.4, label="Limite 85% da Variância")
    ax.axvline(
        n_comp_85,
        color="#2f855a",
        linestyle=":",
        linewidth=1.4,
        label=f"{n_comp_85} componentes (>=85%)",
    )
    ax.set_title("Análise de Componentes Principais (PCA) — Variância Explicada", fontsize=12, fontweight="bold")
    ax.set_xlabel("Componente Principal")
    ax.set_ylabel("Variância Explicada (%)")
    ax.set_xticks(componentes)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="center right", frameon=True)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plotar_cotovelo_e_silhueta(
    k_values: list[int],
    inertias: list[float],
    silhouettes: list[float],
    best_k: int,
    out_path: Path,
) -> None:
    """Plota método do cotovelo (SSE) e índice de silhueta por k."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)

    axes[0].plot(k_values, inertias, marker="o", color="#2b6cb0", linewidth=2)
    axes[0].axvline(best_k, color="#c53030", linestyle="--", alpha=0.8, label=f"k escolhido = {best_k}")
    axes[0].set_title("Método do Cotovelo (SSE) — K-Means", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Número de Clusters (k)")
    axes[0].set_ylabel("Inércia (SSE)")
    xticks_display = k_values[::2] if len(k_values) > 12 else k_values
    if best_k not in xticks_display:
        xticks_display = sorted(set(xticks_display) | {best_k})
    axes[0].set_xticks(xticks_display)
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    axes[1].plot(k_values, silhouettes, marker="s", color="#2f855a", linewidth=2)
    axes[1].axvline(
        best_k,
        color="#c53030",
        linestyle="--",
        alpha=0.8,
        label=f"Melhor k ({min(k_values)}..{max(k_values)}) = {best_k}",
    )
    axes[1].set_title("Índice de Silhueta Médio — K-Means", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Número de Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].set_xticks(xticks_display)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plotar_silhouette_samples(
    X: np.ndarray,
    modelos_kmeans: dict[int, KMeans],
    silhouettes_por_k: dict[int, float],
    ks_plot: list[int],
    out_path: Path,
) -> None:
    """Gera grade 2x2 de distribuição do coeficiente de silhueta por cluster para múltiplos k."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=150)
    axes_flat = axes.ravel()
    cmap = plt.colormaps["tab10"]

    for ax, k in zip(axes_flat, ks_plot):
        labels = modelos_kmeans[k].labels_
        sil_avg = silhouettes_por_k[k]
        sample_sil = silhouette_samples(X, labels)

        y_lower = 10
        for cluster_id in range(k):
            ith_vals = np.sort(sample_sil[labels == cluster_id])
            size_i = ith_vals.shape[0]
            y_upper = y_lower + size_i
            color = cmap(cluster_id % 10)
            ax.fill_betweenx(
                np.arange(y_lower, y_upper),
                0,
                ith_vals,
                facecolor=color,
                edgecolor=color,
                alpha=0.8,
            )
            ax.text(
                -0.02,
                y_lower + 0.5 * size_i,
                f"C{cluster_id} (n={size_i:,})",
                fontsize=8,
                fontweight="bold",
                va="center",
                ha="right",
            )
            y_lower = y_upper + 10

        ax.axvline(0, color="#718096", linewidth=0.8)
        ax.axvline(
            x=sil_avg,
            color="#c53030",
            linestyle="--",
            linewidth=1.6,
            label=f"Média = {sil_avg:.3f}",
        )
        ax.set_title(f"k = {k} (Silhueta Média = {sil_avg:.3f})", fontsize=11, fontweight="bold")
        ax.set_xlabel("Coeficiente de Silhueta")
        ax.set_ylabel("Amostras por Cluster")
        ax.set_yticks([])
        ax.set_xlim(-0.28, max(0.65, float(sample_sil.max()) + 0.05))
        ax.legend(loc="upper right", frameon=True, fontsize=9)
        ax.grid(axis="x", linestyle="--", alpha=0.35)

    plt.suptitle(
        f"Distribuição de Silhueta por Cluster — K-Means (k = {', '.join(map(str, ks_plot))})",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plotar_comparacao_pca2d(
    X_pca_2d: np.ndarray,
    labels_kmeans: np.ndarray,
    labels_ward: np.ndarray,
    k: int,
    out_path: Path,
) -> None:
    """Compara dados originais, K-Means e Hierárquico Ward no espaço PCA 2D."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=150, sharex=True, sharey=True)

    axes[0].scatter(X_pca_2d[:, 0], X_pca_2d[:, 1], s=10, alpha=0.35, color="#4a5568")
    axes[0].set_title("Dados Originais (PCA 2D)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")

    sc_km = axes[1].scatter(
        X_pca_2d[:, 0],
        X_pca_2d[:, 1],
        c=labels_kmeans,
        cmap="tab10",
        s=10,
        alpha=0.5,
    )
    for cid in range(k):
        centro = X_pca_2d[labels_kmeans == cid].mean(axis=0)
        axes[1].scatter(
            centro[0],
            centro[1],
            marker="X",
            s=140,
            color="black",
            edgecolor="white",
            linewidth=1.2,
        )
    axes[1].set_title(f"K-Means (k = {k})", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("PC1")
    axes[1].legend(*sc_km.legend_elements(), title="Cluster", loc="best", fontsize=8)

    sc_wd = axes[2].scatter(
        X_pca_2d[:, 0],
        X_pca_2d[:, 1],
        c=labels_ward,
        cmap="tab10",
        s=10,
        alpha=0.5,
    )
    axes[2].set_title(f"Hierárquico Ward (k = {k})", fontsize=11, fontweight="bold")
    axes[2].set_xlabel("PC1")
    axes[2].legend(*sc_wd.legend_elements(), title="Cluster", loc="best", fontsize=8)

    for ax in axes:
        ax.grid(True, linestyle="--", alpha=0.3)

    plt.suptitle(
        f"Comparação de Clusterização no Espaço PCA 2D (n = {len(X_pca_2d):,})",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _construir_perfil_clusters(df_clustered: pd.DataFrame) -> pd.DataFrame:
    """Resume características sociodemográficas e acadêmicas por cluster K-Means."""
    total = len(df_clustered)
    linhas: list[dict[str, Any]] = []

    for cid in sorted(df_clustered["cluster_kmeans"].unique()):
        sub = df_clustered[df_clustered["cluster_kmeans"] == cid]
        n = len(sub)
        linhas.append(
            {
                "cluster": int(cid),
                "n": int(n),
                "pct_amostra": round(100.0 * n / total, 2),
                "idade_media": round(float(sub["idade_real"].mean()), 2),
                "idade_mediana": float(sub["idade_real"].median()),
                "turno_predominante": str(sub["NOME_TURNO_CURSO_BOLSA"].mode().iloc[0]),
                "regiao_predominante": str(sub["REGIAO_BENEFICIARIO_BOLSA"].mode().iloc[0]),
                "area_predominante": str(sub["AREA_CURSO"].mode().iloc[0]),
                "pct_feminino": round(100.0 * (sub["SEXO_BENEFICIARIO_BOLSA"] == "F").mean(), 2),
                "pct_pretos_pardos": round(
                    100.0 * sub["RACA_BENEFICIARIO_BOLSA"].isin(["Parda", "Preta"]).mean(),
                    2,
                ),
                "pct_pcd": round(
                    100.0 * (sub["BENEFICIARIO_DEFICIENTE_FISICO"] == "sim").mean(),
                    2,
                ),
                "pct_bolsa_integral": round(
                    100.0 * (sub["TIPO_BOLSA"] == "BOLSA INTEGRAL").mean(),
                    2,
                ),
            }
        )
    return pd.DataFrame(linhas)


def _plotar_eda_clusters(df_clustered: pd.DataFrame, out_path: Path) -> None:
    """Gera gráficos exploratórios (idade, turno, região e % Bolsa Integral) por cluster."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), dpi=150)
    clusters_ord = sorted(df_clustered["cluster_kmeans"].unique())

    # 1. Idade por cluster
    sns.boxplot(
        data=df_clustered,
        x="cluster_kmeans",
        y="idade_real",
        hue="cluster_kmeans",
        palette="tab10",
        legend=False,
        ax=axes[0, 0],
    )
    axes[0, 0].set_title("Distribuição de Idade Real por Cluster", fontweight="bold")
    axes[0, 0].set_xlabel("Cluster K-Means")
    axes[0, 0].set_ylabel("Idade na Concessão (anos)")
    axes[0, 0].grid(axis="y", linestyle="--", alpha=0.35)

    # 2. Turno por cluster (%)
    ct_turno = (
        pd.crosstab(df_clustered["cluster_kmeans"], df_clustered["NOME_TURNO_CURSO_BOLSA"], normalize="index")
        * 100
    )
    ct_turno.loc[clusters_ord].plot(kind="bar", stacked=True, colormap="Set2", ax=axes[0, 1])
    axes[0, 1].set_title("Composição de Turno do Curso por Cluster (%)", fontweight="bold")
    axes[0, 1].set_xlabel("Cluster K-Means")
    axes[0, 1].set_ylabel("Percentual (%)")
    axes[0, 1].tick_params(axis="x", rotation=0)
    axes[0, 1].legend(title="Turno", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)

    # 3. Região por cluster (%)
    ct_regiao = (
        pd.crosstab(df_clustered["cluster_kmeans"], df_clustered["REGIAO_BENEFICIARIO_BOLSA"], normalize="index")
        * 100
    )
    ct_regiao.loc[clusters_ord].plot(kind="bar", stacked=True, colormap="Paired", ax=axes[1, 0])
    axes[1, 0].set_title("Distribuição Regional por Cluster (%)", fontweight="bold")
    axes[1, 0].set_xlabel("Cluster K-Means")
    axes[1, 0].set_ylabel("Percentual (%)")
    axes[1, 0].tick_params(axis="x", rotation=0)
    axes[1, 0].legend(title="Região", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)

    # 4. % Bolsa Integral (pós-hoc) por cluster
    taxa_integral = (
        df_clustered.groupby("cluster_kmeans")["TIPO_BOLSA"]
        .apply(lambda s: 100.0 * (s == "BOLSA INTEGRAL").mean())
        .loc[clusters_ord]
    )
    media_geral = 100.0 * (df_clustered["TIPO_BOLSA"] == "BOLSA INTEGRAL").mean()
    bars = axes[1, 1].bar(
        [str(c) for c in clusters_ord],
        taxa_integral.values,
        color=sns.color_palette("tab10", len(clusters_ord)),
        alpha=0.88,
    )
    axes[1, 1].axhline(
        media_geral,
        color="#c53030",
        linestyle="--",
        linewidth=1.5,
        label=f"Média global ({media_geral:.1f}%)",
    )
    for bar, val in zip(bars, taxa_integral.values):
        axes[1, 1].text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.2,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    axes[1, 1].set_title("Proporção Pós-Hoc de Bolsa Integral por Cluster", fontweight="bold")
    axes[1, 1].set_xlabel("Cluster K-Means")
    axes[1, 1].set_ylabel("% Bolsa Integral")
    axes[1, 1].set_ylim(0, 105)
    axes[1, 1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1, 1].legend()

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def executar_clusterizacao_e_eda(
    df: pd.DataFrame,
    output_fig_dir: str | Path,
    output_res_dir: str | Path,
    random_state: int = 42,
) -> dict[str, Any]:
    """Executa PCA, compara K-Means e Hierárquico Ward e realiza EDA baseada nos clusters."""
    fig_dir = Path(output_fig_dir)
    res_dir = Path(output_res_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    print("[Etapa 2] Preparando matriz padronizada e PCA...")
    X_scaled, feature_names = _preparar_matriz_clusterizacao(df)

    pca_full = PCA(random_state=random_state).fit(X_scaled)
    pca_85 = PCA(n_components=0.85, random_state=random_state)
    X_pca = pca_85.fit_transform(X_scaled)
    X_pca_2d = PCA(n_components=2, random_state=random_state).fit_transform(X_scaled)
    n_comp_85 = int(pca_85.n_components_)

    _plotar_variancia_pca(pca_full, n_comp_85, fig_dir / "01_pca_variancia.png")

    # Subconjunto estratificado fixo (N=10.000) para comparação justa K-Means vs. Ward em RAM segura
    if len(df) > 10_000:
        strat_col = df["TIPO_BOLSA"] if "TIPO_BOLSA" in df.columns else df["AREA_CURSO"]
        idx_eval, _ = train_test_split(
            np.arange(len(df)),
            train_size=10_000,
            stratify=strat_col,
            random_state=random_state,
        )
        idx_eval = np.sort(idx_eval)
    else:
        idx_eval = np.arange(len(df))

    X_pca_eval = X_pca[idx_eval]
    X_pca_2d_eval = X_pca_2d[idx_eval]

    print(f"[Etapa 2] Avaliando K-Means (k=2..20) em n={len(X_pca_eval):,} amostras (PCA {n_comp_85}D)...")
    k_values = list(range(2, 21))
    inertias: list[float] = []
    silhouettes: list[float] = []
    modelos_kmeans: dict[int, KMeans] = {}

    for k in k_values:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels_k = km.fit_predict(X_pca_eval)
        inertias.append(float(km.inertia_))
        silhouettes.append(float(silhouette_score(X_pca_eval, labels_k)))
        modelos_kmeans[k] = km

    # Melhor k em 2..20 pelo maior Índice de Silhueta
    silhouettes_por_k = dict(zip(k_values, silhouettes))
    best_k = max(k_values, key=lambda k: silhouettes_por_k[k])
    best_kmeans = modelos_kmeans[best_k]
    labels_km_eval = best_kmeans.labels_

    _plotar_cotovelo_e_silhueta(
        k_values,
        inertias,
        silhouettes,
        best_k,
        fig_dir / "02_cotovelo_silhueta_kmeans.png",
    )
    _plotar_silhouette_samples(
        X_pca_eval,
        modelos_kmeans,
        silhouettes_por_k,
        [2, 3, 4, 5],
        fig_dir / "03_silhouette_plot_kmeans.png",
    )

    candidatos_ward_k = sorted(set(range(2, 7)) | {best_k})
    print(
        f"[Etapa 2] Avaliando Hierárquico Ward (k={candidatos_ward_k}) "
        f"no mesmo subconjunto n={len(X_pca_eval):,}..."
    )
    linhas_comparacao: list[dict[str, Any]] = []
    labels_ward_best: np.ndarray | None = None

    for k in candidatos_ward_k:
        labels_km_k = modelos_kmeans[k].labels_
        linhas_comparacao.append(
            {
                "algoritmo": "K-Means",
                "k": int(k),
                "selecionado": bool(k == best_k),
                "n_amostras": int(len(X_pca_eval)),
                "silhouette_score": round(float(silhouette_score(X_pca_eval, labels_km_k)), 4),
                "davies_bouldin_index": round(float(davies_bouldin_score(X_pca_eval, labels_km_k)), 4),
                "calinski_harabasz_index": round(float(calinski_harabasz_score(X_pca_eval, labels_km_k)), 2),
            }
        )

        ward = AgglomerativeClustering(n_clusters=k, linkage="ward")
        labels_wd_k = ward.fit_predict(X_pca_eval)
        if k == best_k:
            labels_ward_best = labels_wd_k
        linhas_comparacao.append(
            {
                "algoritmo": "Hierarquico Ward",
                "k": int(k),
                "selecionado": bool(k == best_k),
                "n_amostras": int(len(X_pca_eval)),
                "silhouette_score": round(float(silhouette_score(X_pca_eval, labels_wd_k)), 4),
                "davies_bouldin_index": round(float(davies_bouldin_score(X_pca_eval, labels_wd_k)), 4),
                "calinski_harabasz_index": round(float(calinski_harabasz_score(X_pca_eval, labels_wd_k)), 2),
            }
        )

    assert labels_ward_best is not None
    df_comp = pd.DataFrame(linhas_comparacao)
    df_comp.to_csv(res_dir / "02_comparacao_clusterizacao.csv", index=False)

    _plotar_comparacao_pca2d(
        X_pca_2d_eval,
        labels_km_eval,
        labels_ward_best,
        best_k,
        fig_dir / "04_comparacao_clusters_pca2d.png",
    )

    # Perfil completo dos clusters K-Means em toda a amostra
    df_clustered = df.copy()
    df_clustered["cluster_kmeans"] = best_kmeans.predict(X_pca)
    df_perfil = _construir_perfil_clusters(df_clustered)
    df_perfil.to_csv(res_dir / "02_perfil_clusters_kmeans.csv", index=False)
    _plotar_eda_clusters(df_clustered, fig_dir / "05_eda_clusters_perfis.png")

    comp_best = df_comp[df_comp["selecionado"]].set_index("algoritmo").to_dict(orient="index")

    resumo = {
        "n_amostra_total": int(len(df)),
        "n_subconjunto_comparacao": int(len(X_pca_eval)),
        "n_features_onehot": int(len(feature_names)),
        "pca_componentes_85pct": n_comp_85,
        "pca_variancia_explicada_85pct": round(float(pca_85.explained_variance_ratio_.sum()), 4),
        "pca_2d_variancia_explicada": round(
            float(pca_full.explained_variance_ratio_[:2].sum()), 4
        ),
        "melhor_k": int(best_k),
        "comparacao_melhor_k": comp_best,
        "perfis_clusters_kmeans": df_perfil.to_dict(orient="records"),
    }

    print(
        f"[Etapa 2] Concluída: PCA {n_comp_85}D (>=85%), melhor k={best_k} "
        f"(Silhouette K-Means={comp_best['K-Means']['silhouette_score']:.4f} vs. "
        f"Ward={comp_best['Hierarquico Ward']['silhouette_score']:.4f})."
    )
    return resumo
