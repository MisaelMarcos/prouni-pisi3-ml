"""Orquestrador principal do pipeline PISI3 (Prouni 2019)."""

from __future__ import annotations

import importlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np


def _json_default(obj: Any) -> Any:
    """Converte tipos NumPy/Path para serialização JSON segura."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Objeto não serializável em JSON: {type(obj)}")


def main() -> None:
    inicio_total = time.perf_counter()
    base_dir = Path(__file__).resolve().parent
    fig_dir = base_dir / "figuras"
    res_dir = base_dir / "resultados"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    mod_prep = importlib.import_module("src.01_preprocessamento")
    mod_clust = importlib.import_module("src.02_clusterizacao_eda")
    mod_clf = importlib.import_module("src.03_classificacao_shap_justica")

    print("=" * 70)
    print("PIPELINE PISI3 — PROUNI 2019 (CLUSTERIZAÇÃO, CLASSIFICAÇÃO, SHAP E JUSTIÇA)")
    print("=" * 70)

    t0 = time.perf_counter()
    df_amostra, resumo_prep = mod_prep.carregar_e_preparar_dados(
        sample_size=15000,
        random_state=42,
        output_res_dir=res_dir,
    )
    t_prep = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    resumo_clust = mod_clust.executar_clusterizacao_e_eda(
        df=df_amostra,
        output_fig_dir=fig_dir,
        output_res_dir=res_dir,
        random_state=42,
    )
    t_clust = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    resumo_clf = mod_clf.executar_classificacao_shap_justica(
        df=df_amostra,
        output_fig_dir=fig_dir,
        output_res_dir=res_dir,
        random_state=42,
    )
    t_clf = round(time.perf_counter() - t0, 2)

    tempo_total = round(time.perf_counter() - inicio_total, 2)

    consolidado = {
        "tempos_execucao_segundos": {
            "etapa_1_preprocessamento": t_prep,
            "etapa_2_clusterizacao_eda": t_clust,
            "etapa_3_classificacao_shap_fairness": t_clf,
            "total": tempo_total,
        },
        "etapa_1_preprocessamento": resumo_prep,
        "etapa_2_clusterizacao_eda": resumo_clust,
        "etapa_3_classificacao_shap_fairness": resumo_clf,
    }

    resumo_path = res_dir / "resumo_geral.json"
    with resumo_path.open("w", encoding="utf-8") as f:
        json.dump(consolidado, f, ensure_ascii=False, indent=2, default=_json_default)

    print("=" * 70)
    print(f"PIPELINE CONCLUÍDO EM {tempo_total:.2f}s")
    print(f"Figuras geradas em:    {fig_dir}")
    print(f"Resultados salvos em:  {res_dir}")
    print("Resumo Classificação (Teste - Macro Avg):")
    for m in resumo_clf["metricas_teste"]:
        print(
            f"  - {m['modelo']}: Acc={m['accuracy']:.4f} | "
            f"F1-Macro={m['f1_score']:.4f} | ROC-AUC={m['roc_auc']:.4f}"
        )
    print("=" * 70)


if __name__ == "__main__":
    main()
