from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

MetricFn = Callable[[np.ndarray, np.ndarray], float]

MIN_EXAMPLES_PER_CLASS_RELIABLE = 2


def classification_metrics(y_true: Any, y_pred: Any) -> dict[str, Any]:
    """Calcula metricas de clasificacion binaria y marca si son fiables.

    Una metrica se marca como no fiable cuando alguna de las dos clases tiene
    menos de MIN_EXAMPLES_PER_CLASS_RELIABLE ejemplos en y_true, porque con
    tan pocos casos precision/recall/F1 pueden variar por completo al cambiar
    un unico ejemplo.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n_total = int(y_true.shape[0])
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    fiable = n_pos >= MIN_EXAMPLES_PER_CLASS_RELIABLE and n_neg >= MIN_EXAMPLES_PER_CLASS_RELIABLE

    return {
        "n_observaciones": n_total,
        "n_positivos": n_pos,
        "n_negativos": n_neg,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 3),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 3),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 3),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 3),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 3),
        "fiable": bool(fiable),
        "motivo_fiabilidad": (
            "suficientes ejemplos de ambas clases"
            if fiable
            else (
                f"menos de {MIN_EXAMPLES_PER_CLASS_RELIABLE} ejemplos en alguna clase "
                f"(positivos={n_pos}, negativos={n_neg}); metricas exploratorias, no concluyentes"
            )
        ),
    }


def bootstrap_ci_by_group(
    y_true: Any,
    y_pred: Any,
    groups: Any,
    metric_fn: MetricFn,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Intervalo de confianza bootstrap remuestreando grupos (alumnos), no filas sueltas.

    Como varias filas (sesiones) pertenecen al mismo alumno, remuestrear fila a
    fila trataria observaciones dependientes como independientes y subestimaria
    el intervalo. Aqui se remuestrean alumnos completos con reemplazo y se
    reconstruye la muestra bootstrap con todas sus sesiones.
    """
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    groups_arr = np.asarray(groups)
    unique_groups = np.unique(groups_arr)
    group_indices = {g: np.where(groups_arr == g)[0] for g in unique_groups}

    rng = np.random.default_rng(seed)
    boot_stats: list[float] = []
    for _ in range(n_boot):
        sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        idx = np.concatenate([group_indices[g] for g in sampled_groups])
        y_t = y_true_arr[idx]
        y_p = y_pred_arr[idx]
        if len(np.unique(y_t)) < 2:
            continue
        boot_stats.append(metric_fn(y_t, y_p))

    if not boot_stats:
        return {
            "punto": round(float(metric_fn(y_true_arr, y_pred_arr)), 3),
            "ci_low": None,
            "ci_high": None,
            "n_boot_validas": 0,
            "n_boot_total": n_boot,
        }

    boot_array = np.array(boot_stats)
    return {
        "punto": round(float(metric_fn(y_true_arr, y_pred_arr)), 3),
        "ci_low": round(float(np.quantile(boot_array, alpha / 2)), 3),
        "ci_high": round(float(np.quantile(boot_array, 1 - alpha / 2)), 3),
        "n_boot_validas": int(len(boot_stats)),
        "n_boot_total": n_boot,
    }


def permutation_pvalue(observed: float, null_distribution: Any, alternative: str = "greater") -> dict[str, Any]:
    """p-valor empirico comparando un estadistico observado contra una distribucion nula.

    Se usa la correccion +1 habitual (Davison & Hinkley) para evitar p-valores
    de 0 exacto con un numero finito de permutaciones.
    """
    null_array = np.asarray(null_distribution, dtype=float)
    if null_array.size == 0:
        return {"p_valor": None, "n_permutaciones": 0}

    if alternative == "greater":
        count = int(np.sum(null_array >= observed))
    else:
        count = int(np.sum(null_array <= observed))

    p_valor = (count + 1) / (null_array.size + 1)
    return {
        "p_valor": round(float(p_valor), 4),
        "n_permutaciones": int(null_array.size),
        "metrica_nula_media": round(float(np.mean(null_array)), 3),
        "metrica_nula_std": round(float(np.std(null_array)), 3),
    }


def metrics_table_rows(model_results: list[dict[str, Any]]) -> pd.DataFrame:
    """Aplana una lista de resultados de modelos (con metricas e IC) a una tabla."""
    rows = []
    for result in model_results:
        metrics = result.get("metricas") or {}
        ci_acc = result.get("ic_accuracy") or {}
        ci_f1 = result.get("ic_f1") or {}
        permutacion = result.get("permutacion") or {}
        rows.append(
            {
                "modelo": result.get("modelo"),
                "n_alumnos": result.get("n_alumnos"),
                "n_sesiones": result.get("n_sesiones"),
                "n_pliegues_evaluados": result.get("n_pliegues_evaluados"),
                "accuracy": metrics.get("accuracy"),
                "accuracy_ci_low": ci_acc.get("ci_low"),
                "accuracy_ci_high": ci_acc.get("ci_high"),
                "balanced_accuracy": metrics.get("balanced_accuracy"),
                "precision": metrics.get("precision"),
                "recall": metrics.get("recall"),
                "f1": metrics.get("f1"),
                "f1_ci_low": ci_f1.get("ci_low"),
                "f1_ci_high": ci_f1.get("ci_high"),
                "fiable": metrics.get("fiable"),
                "p_valor_permutacion": permutacion.get("p_valor"),
                "n_permutaciones": permutacion.get("n_permutaciones"),
                "semilla": result.get("semilla"),
            }
        )
    return pd.DataFrame(rows)
