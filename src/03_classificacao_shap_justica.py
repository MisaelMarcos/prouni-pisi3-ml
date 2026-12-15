"""Etapa 3: Classificação (Treino/Teste), Explicabilidade (SHAP) e Justiça (Fairlearn)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    demographic_parity_ratio,
    equalized_odds_difference,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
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
ATRIBUTOS_SENSIVEIS = [
    "SEXO_BENEFICIARIO_BOLSA",
    "RACA_BENEFICIARIO_BOLSA",
    "REGIAO_BENEFICIARIO_BOLSA",
]
MIN_AMOSTRAS_GRUPO_FAIRNESS = 30


def _avaliar_modelo_tabela(
    nome_modelo: str,
    modelo: Any,
    X_mat: np.ndarray,
    y_true: pd.Series,
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    """Calcula métricas completas por classe e agregados (formato Tabela UFRPE)."""
    y_pred = modelo.predict(X_mat)
    y_proba = modelo.predict_proba(X_mat)[:, 1]
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    acc = float(accuracy_score(y_true, y_pred))
    auc = float(roc_auc_score(y_true, y_proba))

    mapa_chaves = [
        ("0", "Classe 0 (Parcial 50%)"),
        ("1", "Classe 1 (Integral)"),
        ("macro avg", "Macro Avg"),
        ("weighted avg", "Weighted Avg"),
    ]
    linhas: list[dict[str, Any]] = []
    for chave, rotulo in mapa_chaves:
        bloco = report[chave]
        linhas.append(
            {
                "modelo": nome_modelo,
                "classe_ou_agregado": rotulo,
                "precision": round(float(bloco["precision"]), 4),
                "recall": round(float(bloco["recall"]), 4),
                "f1_score": round(float(bloco["f1-score"]), 4),
                "support": int(bloco["support"]),
                "accuracy": round(acc, 4),
                "roc_auc": round(auc, 4),
            }
        )
    return linhas, y_pred, y_proba


def _plotar_matrizes_confusao(
    y_test: pd.Series,
    predicoes: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Plota matrizes de confusão lado a lado no conjunto de teste."""
    fig, axes = plt.subplots(1, len(predicoes), figsize=(11.5, 4.8), dpi=150)
    if len(predicoes) == 1:
        axes = [axes]

    for ax, (nome_modelo, y_pred) in zip(axes, predicoes.items()):
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["Parcial 50% (0)", "Integral (1)"],
        )
        disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set_title(f"Matriz de Confusão (Teste)\n{nome_modelo}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Classe Predita")
        ax.set_ylabel("Classe Real")

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _extrair_shap_classe_positiva(raw_vals: Any, expected_value: Any) -> tuple[np.ndarray, float]:
    """Normaliza saída SHAP (2D, 3D ou lista) para a classe positiva (Integral = 1)."""
    if isinstance(raw_vals, list):
        vals = np.asarray(raw_vals[1], dtype=float)
    else:
        arr = np.asarray(raw_vals, dtype=float)
        vals = arr[:, :, 1] if arr.ndim == 3 else arr

    ev_arr = np.asarray(expected_value, dtype=float).ravel()
    base_val = float(ev_arr[1] if ev_arr.size > 1 else ev_arr[0])
    return vals, base_val


def _executar_shap(
    modelos: dict[str, Any],
    X_train_proc: np.ndarray,
    X_test_proc: np.ndarray,
    y_test: pd.Series,
    feature_names: list[str],
    fig_dir: Path,
    res_dir: Path,
    random_state: int,
) -> dict[str, Any]:
    """Calcula SHAP global/local para Random Forest e Regressão Logística."""
    print("[Etapa 3] Calculando explicabilidade SHAP (subconjunto n=500 do teste)...")
    if len(X_test_proc) > 500:
        idx_shap, _ = train_test_split(
            np.arange(len(X_test_proc)),
            train_size=500,
            stratify=y_test.to_numpy(),
            random_state=random_state,
        )
        idx_shap = np.sort(idx_shap)
    else:
        idx_shap = np.arange(len(X_test_proc))

    X_shap = X_test_proc[idx_shap]
    rng = np.random.default_rng(random_state)
    bg_size = min(200, len(X_train_proc))
    idx_bg = rng.choice(len(X_train_proc), size=bg_size, replace=False)
    X_bg = X_train_proc[idx_bg]

    # Random Forest (TreeExplainer)
    rf_model = modelos["Random Forest"]
    rf_explainer = shap.TreeExplainer(rf_model)
    rf_vals, rf_base = _extrair_shap_classe_positiva(
        rf_explainer.shap_values(X_shap),
        rf_explainer.expected_value,
    )
    rf_exp = shap.Explanation(
        values=rf_vals,
        base_values=np.full(len(X_shap), rf_base, dtype=float),
        data=X_shap,
        feature_names=feature_names,
    )

    # Regressão Logística (LinearExplainer)
    lr_model = modelos["Regressão Logística"]
    lr_explainer = shap.LinearExplainer(lr_model, X_bg)
    lr_vals, lr_base = _extrair_shap_classe_positiva(
        lr_explainer.shap_values(X_shap),
        lr_explainer.expected_value,
    )

    # 1. Beeswarm global Random Forest
    plt.figure(figsize=(10, 6.5), dpi=150)
    shap.plots.beeswarm(rf_exp, max_display=15, show=False)
    plt.title("SHAP Beeswarm Global — Random Forest (Classe: Bolsa Integral)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fig_dir / "07_shap_beeswarm_rf.png", bbox_inches="tight")
    plt.close()

    # 2. Tabela de importância média |SHAP|
    mean_abs_rf = np.abs(rf_vals).mean(axis=0)
    mean_abs_lr = np.abs(lr_vals).mean(axis=0)
    df_imp = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap_rf": np.round(mean_abs_rf, 5),
            "mean_abs_shap_lr": np.round(mean_abs_lr, 5),
        }
    ).sort_values("mean_abs_shap_rf", ascending=False)
    df_top15 = df_imp.head(15).reset_index(drop=True)
    df_top15.to_csv(res_dir / "04_shap_importancia.csv", index=False)

    # 3. Comparação lado a lado Top-12 mean |SHAP|
    top_lr = df_imp.sort_values("mean_abs_shap_lr", ascending=True).tail(12)
    top_rf = df_imp.sort_values("mean_abs_shap_rf", ascending=True).tail(12)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=150)
    axes[0].barh(top_lr["feature"], top_lr["mean_abs_shap_lr"], color="#2b6cb0", alpha=0.88)
    axes[0].set_title("Top-12 |SHAP| Médio — Regressão Logística", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Média |SHAP value|")
    axes[0].grid(axis="x", linestyle="--", alpha=0.35)

    axes[1].barh(top_rf["feature"], top_rf["mean_abs_shap_rf"], color="#2f855a", alpha=0.88)
    axes[1].set_title("Top-12 |SHAP| Médio — Random Forest", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Média |SHAP value|")
    axes[1].grid(axis="x", linestyle="--", alpha=0.35)

    plt.tight_layout()
    fig.savefig(fig_dir / "08_shap_comparacao_modelos.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Waterfall local para 1 instância de teste representativa (maior confiança positiva no RF)
    rf_probs_shap = rf_model.predict_proba(X_shap)[:, 1]
    idx_local = int(np.argmax(rf_probs_shap))
    plt.figure(figsize=(10, 6), dpi=150)
    shap.plots.waterfall(rf_exp[idx_local], max_display=12, show=False)
    plt.title(
        f"Explicação Local SHAP (Waterfall) — Amostra Teste #{int(idx_shap[idx_local])} "
        f"(P(Integral)={rf_probs_shap[idx_local]:.3f})",
        fontsize=11,
        fontweight="bold",
    )
    plt.gcf().savefig(fig_dir / "09_shap_waterfall_local.png", bbox_inches="tight", dpi=150)
    plt.close("all")

    return {
        "n_amostras_shap": int(len(X_shap)),
        "top5_rf": df_top15[["feature", "mean_abs_shap_rf"]].head(5).to_dict(orient="records"),
        "top5_lr": df_imp.sort_values("mean_abs_shap_lr", ascending=False)[
            ["feature", "mean_abs_shap_lr"]
        ]
        .head(5)
        .to_dict(orient="records"),
    }


def _f1_seguro(y_true: Any, y_pred: Any) -> float:
    """Wrapper seguro para F1 evitando erro em subgrupos sem predições positivas."""
    return float(f1_score(y_true, y_pred, zero_division=0))


def _executar_fairness(
    X_test_raw: pd.DataFrame,
    y_test: pd.Series,
    predicoes: dict[str, np.ndarray],
    fig_dir: Path,
    res_dir: Path,
) -> dict[str, Any]:
    """Avalia justiça (Fairlearn) por Sexo, Raça/Cor (n>=30) e Região."""
    print("[Etapa 3] Avaliando métricas de Justiça (Fairness) com Fairlearn...")
    linhas_resumo: list[dict[str, Any]] = []
    linhas_grupo: list[dict[str, Any]] = []

    metricas_dict = {
        "selection_rate": selection_rate,
        "accuracy": accuracy_score,
        "f1_score": _f1_seguro,
        "true_positive_rate": true_positive_rate,
        "false_positive_rate": false_positive_rate,
    }

    for attr in ATRIBUTOS_SENSIVEIS:
        serie_attr = X_test_raw[attr].astype(str)
        contagens = serie_attr.value_counts()
        grupos_validos = contagens[contagens >= MIN_AMOSTRAS_GRUPO_FAIRNESS].index.tolist()
        grupos_excluidos = contagens[contagens < MIN_AMOSTRAS_GRUPO_FAIRNESS].to_dict()

        mask = serie_attr.isin(grupos_validos).to_numpy()
        y_true_sub = y_test.to_numpy()[mask]
        sf_sub = serie_attr.to_numpy()[mask]

        for nome_modelo, y_pred_all in predicoes.items():
            y_pred_sub = y_pred_all[mask]
            mf = MetricFrame(
                metrics=metricas_dict,
                y_true=y_true_sub,
                y_pred=y_pred_sub,
                sensitive_features=sf_sub,
            )
            dp_diff = float(
                demographic_parity_difference(y_true_sub, y_pred_sub, sensitive_features=sf_sub)
            )
            dp_ratio = float(
                demographic_parity_ratio(y_true_sub, y_pred_sub, sensitive_features=sf_sub)
            )
            eo_diff = float(
                equalized_odds_difference(y_true_sub, y_pred_sub, sensitive_features=sf_sub)
            )

            linhas_resumo.append(
                {
                    "atributo_sensivel": attr,
                    "modelo": nome_modelo,
                    "n_avaliado": int(mask.sum()),
                    "grupos_avaliados": ", ".join(sorted(grupos_validos)),
                    "grupos_excluidos_lt30": (
                        "; ".join(f"{k} (n={v})" for k, v in grupos_excluidos.items())
                        if grupos_excluidos
                        else "Nenhum"
                    ),
                    "demographic_parity_difference": round(dp_diff, 4),
                    "demographic_parity_ratio": round(dp_ratio, 4),
                    "equalized_odds_difference": round(eo_diff, 4),
                }
            )

            for grupo, row in mf.by_group.iterrows():
                n_grupo = int((sf_sub == grupo).sum())
                linhas_grupo.append(
                    {
                        "atributo_sensivel": attr,
                        "grupo": str(grupo),
                        "n_grupo": n_grupo,
                        "modelo": nome_modelo,
                        "selection_rate": round(float(row["selection_rate"]), 4),
                        "accuracy": round(float(row["accuracy"]), 4),
                        "f1_score": round(float(row["f1_score"]), 4),
                        "true_positive_rate": round(float(row["true_positive_rate"]), 4),
                        "false_positive_rate": round(float(row["false_positive_rate"]), 4),
                    }
                )

    df_resumo = pd.DataFrame(linhas_resumo)
    df_grupo = pd.DataFrame(linhas_grupo)
    df_resumo.to_csv(res_dir / "05_fairness_resumo.csv", index=False)
    df_grupo.to_csv(res_dir / "05_fairness_por_grupo.csv", index=False)

    # Gráfico comparativo: 3 linhas (atributos) x 2 colunas (Selection Rate e F1-Score)
    fig, axes = plt.subplots(len(ATRIBUTOS_SENSIVEIS), 2, figsize=(13.5, 11.5), dpi=150)
    titulos_attr = {
        "SEXO_BENEFICIARIO_BOLSA": "Sexo",
        "RACA_BENEFICIARIO_BOLSA": "Raça/Cor (grupos com n >= 30)",
        "REGIAO_BENEFICIARIO_BOLSA": "Região",
    }

    for row_idx, attr in enumerate(ATRIBUTOS_SENSIVEIS):
        sub = df_grupo[df_grupo["atributo_sensivel"] == attr]
        piv_sr = sub.pivot(index="grupo", columns="modelo", values="selection_rate")
        piv_f1 = sub.pivot(index="grupo", columns="modelo", values="f1_score")

        piv_sr.plot(kind="bar", ax=axes[row_idx, 0], color=["#2b6cb0", "#2f855a"], alpha=0.88)
        axes[row_idx, 0].set_title(f"Taxa de Seleção (Bolsa Integral) — {titulos_attr[attr]}", fontweight="bold")
        axes[row_idx, 0].set_ylabel("Selection Rate")
        axes[row_idx, 0].set_xlabel("")
        axes[row_idx, 0].set_ylim(0, 1.0)
        axes[row_idx, 0].tick_params(axis="x", rotation=15)
        axes[row_idx, 0].grid(axis="y", linestyle="--", alpha=0.35)
        axes[row_idx, 0].legend(title="Modelo", fontsize=8)

        piv_f1.plot(kind="bar", ax=axes[row_idx, 1], color=["#2b6cb0", "#2f855a"], alpha=0.88)
        axes[row_idx, 1].set_title(f"F1-Score por Grupo — {titulos_attr[attr]}", fontweight="bold")
        axes[row_idx, 1].set_ylabel("F1-Score")
        axes[row_idx, 1].set_xlabel("")
        axes[row_idx, 1].set_ylim(0, 1.0)
        axes[row_idx, 1].tick_params(axis="x", rotation=15)
        axes[row_idx, 1].grid(axis="y", linestyle="--", alpha=0.35)
        axes[row_idx, 1].legend(title="Modelo", fontsize=8)

    plt.tight_layout()
    fig.savefig(fig_dir / "10_fairness_comparacao.png", bbox_inches="tight")
    plt.close(fig)

    return {
        "filtro_minimo_amostras_grupo": MIN_AMOSTRAS_GRUPO_FAIRNESS,
        "resumo_fairness": df_resumo.to_dict(orient="records"),
    }


def _executar_validacao_cruzada(
    X_train_raw: pd.DataFrame,
    y_train: pd.Series,
    preprocessador_base: ColumnTransformer,
    modelos_base: dict[str, Any],
    res_dir: Path,
    random_state: int,
    n_splits: int = 5,
) -> list[dict[str, Any]]:
    """Executa validação cruzada estratificada (5-fold) com Pipeline sem vazamento."""
    print(f"[Etapa 3] Executando Validação Cruzada Estratificada ({n_splits}-fold) no treino...")
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scoring = {
        "accuracy": "accuracy",
        "f1_macro": "f1_macro",
        "roc_auc": "roc_auc",
    }

    linhas_cv: list[dict[str, Any]] = []
    for nome_modelo, clf_base in modelos_base.items():
        pipe = Pipeline([
            ("prep", clone(preprocessador_base)),
            ("clf", clone(clf_base)),
        ])
        scores = cross_validate(
            pipe,
            X_train_raw,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
        )
        linhas_cv.append(
            {
                "modelo": nome_modelo,
                "n_folds": n_splits,
                "accuracy_mean": round(float(np.mean(scores["test_accuracy"])), 4),
                "accuracy_std": round(float(np.std(scores["test_accuracy"])), 4),
                "f1_macro_mean": round(float(np.mean(scores["test_f1_macro"])), 4),
                "f1_macro_std": round(float(np.std(scores["test_f1_macro"])), 4),
                "roc_auc_mean": round(float(np.mean(scores["test_roc_auc"])), 4),
                "roc_auc_std": round(float(np.std(scores["test_roc_auc"])), 4),
            }
        )

    df_cv = pd.DataFrame(linhas_cv)
    df_cv.to_csv(res_dir / "03_validacao_cruzada.csv", index=False)
    return linhas_cv


def executar_classificacao_shap_justica(
    df: pd.DataFrame,
    output_fig_dir: str | Path,
    output_res_dir: str | Path,
    random_state: int = 42,
    output_model_dir: Path | None = None,
) -> dict[str, Any]:
    """Treina classificadores, gera tabelas Treino/Teste, explicabilidade SHAP e Fairness."""
    fig_dir = Path(output_fig_dir)
    res_dir = Path(output_res_dir)
    model_dir = Path(output_model_dir) if output_model_dir is not None else res_dir.parent / "modelos"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    X = df[NUMERIC_COLS + CATEGORICAL_COLS].copy()
    y = (df["TIPO_BOLSA"] == "BOLSA INTEGRAL").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=random_state,
    )

    preprocessador = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLS),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_COLS,
            ),
        ],
        verbose_feature_names_out=False,
    )

    # Ajuste estritamente no conjunto de treino (zero vazamento de dados)
    X_train_proc = preprocessador.fit_transform(X_train)
    X_test_proc = preprocessador.transform(X_test)
    feature_names = list(preprocessador.get_feature_names_out())

    modelos: dict[str, Any] = {
        "Regressão Logística": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
    }

    cv_resumo = _executar_validacao_cruzada(
        X_train_raw=X_train,
        y_train=y_train,
        preprocessador_base=preprocessador,
        modelos_base=modelos,
        res_dir=res_dir,
        random_state=random_state,
        n_splits=5,
    )

    linhas_treino: list[dict[str, Any]] = []
    linhas_teste: list[dict[str, Any]] = []
    predicoes_teste: dict[str, np.ndarray] = {}

    for nome_modelo, modelo in modelos.items():
        print(f"[Etapa 3] Treinando {nome_modelo}...")
        modelo.fit(X_train_proc, y_train)
        linhas_tr, _, _ = _avaliar_modelo_tabela(nome_modelo, modelo, X_train_proc, y_train)
        linhas_te, y_pred_te, _ = _avaliar_modelo_tabela(nome_modelo, modelo, X_test_proc, y_test)
        linhas_treino.extend(linhas_tr)
        linhas_teste.extend(linhas_te)
        predicoes_teste[nome_modelo] = y_pred_te

    df_tab1 = pd.DataFrame(linhas_treino)
    df_tab2 = pd.DataFrame(linhas_teste)
    df_tab1.to_csv(res_dir / "03_tabela1_treino.csv", index=False)
    df_tab2.to_csv(res_dir / "03_tabela2_teste.csv", index=False)

    rf_macro = df_tab2[
        (df_tab2["modelo"] == "Random Forest")
        & (df_tab2["classe_ou_agregado"] == "Macro Avg")
    ].iloc[0]
    bundle_modelo = {
        "preprocessador": preprocessador,
        "model": modelos["Random Forest"],
        "feature_names": feature_names,
        "numeric_cols": NUMERIC_COLS,
        "categorical_cols": CATEGORICAL_COLS,
        "classes": ["BOLSA PARCIAL 50%", "BOLSA INTEGRAL"],
        "metricas_teste": {
            "accuracy": float(rf_macro["accuracy"]),
            "f1_macro": float(rf_macro["f1_score"]),
            "roc_auc": float(rf_macro["roc_auc"]),
        },
    }
    model_path = model_dir / "modelo_prouni_rf.joblib"
    joblib.dump(bundle_modelo, model_path)
    print(f"[Etapa 3] Modelo Random Forest salvo em: {model_path}")

    _plotar_matrizes_confusao(y_test, predicoes_teste, fig_dir / "06_matriz_confusao_modelos.png")

    shap_resumo = _executar_shap(
        modelos=modelos,
        X_train_proc=X_train_proc,
        X_test_proc=X_test_proc,
        y_test=y_test,
        feature_names=feature_names,
        fig_dir=fig_dir,
        res_dir=res_dir,
        random_state=random_state,
    )

    fairness_resumo = _executar_fairness(
        X_test_raw=X_test,
        y_test=y_test,
        predicoes=predicoes_teste,
        fig_dir=fig_dir,
        res_dir=res_dir,
    )

    resumo = {
        "n_treino": int(len(X_train)),
        "n_teste": int(len(X_test)),
        "n_features_processadas": int(len(feature_names)),
        "metricas_treino": df_tab1[df_tab1["classe_ou_agregado"] == "Macro Avg"].to_dict(
            orient="records"
        ),
        "metricas_teste": df_tab2[df_tab2["classe_ou_agregado"] == "Macro Avg"].to_dict(
            orient="records"
        ),
        "validacao_cruzada_5fold": cv_resumo,
        "shap": shap_resumo,
        "fairness": fairness_resumo,
    }
    print("[Etapa 3] Concluída: tabelas Treino/Teste, SHAP e Fairness salvos com sucesso.")
    return resumo
