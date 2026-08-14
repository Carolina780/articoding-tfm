"""Genera los artefactos del analisis de sensibilidad y robustez (fase P1.2):
pesos de la senal de apoyo, umbral de activacion y estabilidad del
clustering de alumnos.

Es un analisis EXPLORATORIO: comprueba cuanto dependen las conclusiones
actuales de decisiones que ya eran conocidas como potencialmente arbitrarias
(pesos AHP, umbral 0.50, numero de clusters). No busca ni selecciona una
configuracion "mejor" -no hay una etiqueta docente externa contra la que
optimizar- y no debe leerse como validacion ni como evidencia de
generalizacion.

Toda la logica de calculo vive en src/sensitivity.py; este script solo la
ejecuta con los datos reales y escribe los artefactos en outputs/.

Uso:
    python scripts/run_sensitivity_analysis.py [ruta_al_archivo_de_trazas]
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import DEFAULT_CONFIG  # noqa: E402
from src.sensitivity import (  # noqa: E402
    run_clustering_robustness_analysis,
    run_threshold_sensitivity_analysis,
    run_weight_sensitivity_analysis,
)
from src.xapi_report import (  # noqa: E402
    build_attempts,
    build_per_level,
    build_student_summary,
    load_xapi_jsonl,
    prepare_events,
)

# Reexportados desde src/config.py::DEFAULT_CONFIG (fuente unica de verdad).
DEFAULT_DATA_PATH = DEFAULT_CONFIG.input_path
OUTPUT_DIR = DEFAULT_CONFIG.output_dir
SEED = DEFAULT_CONFIG.seed
N_MONTE_CARLO = DEFAULT_CONFIG.n_monte_carlo
CONCENTRATION = DEFAULT_CONFIG.mc_concentration
N_PERTURBATIONS = DEFAULT_CONFIG.n_clustering_perturbations
N_SEEDS = DEFAULT_CONFIG.n_clustering_seeds
NOISE_SD = DEFAULT_CONFIG.clustering_noise_sd
WEIGHT_DELTAS = DEFAULT_CONFIG.weight_deltas
THRESHOLD_LOW = DEFAULT_CONFIG.threshold_low
THRESHOLD_HIGH = DEFAULT_CONFIG.threshold_high


def _dataframe_to_markdown_table(df: pd.DataFrame) -> str:
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    separator = "| " + " | ".join("---" for _ in df.columns) + " |"
    rows = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in df.itertuples(index=False)
    ]
    return "\n".join([header, separator, *rows])


def _flatten_assignments(resumen: pd.DataFrame, asignaciones: list[pd.Series], id_column: str, origen: str) -> pd.DataFrame:
    """Convierte (tabla resumen de repeticiones, lista de asignaciones por
    repeticion) en filas largas (una por alumno y repeticion), alineando por
    orden: solo las filas con estado == "evaluado" tienen asignacion.
    """
    evaluadas = resumen[resumen["estado"] == "evaluado"].reset_index(drop=True)
    rows = []
    for (_, fila), asignacion in zip(evaluadas.iterrows(), asignaciones):
        for student_id, cluster in asignacion.items():
            rows.append(
                {
                    "origen": origen,
                    "id_repeticion": fila[id_column],
                    "student_id": student_id,
                    "cluster": int(cluster),
                }
            )
    return pd.DataFrame(rows)


def build_load_resumen_alumno(data_path: Path):
    df_raw = load_xapi_jsonl(data_path)
    df = prepare_events(df_raw)
    attempts, df_levels = build_attempts(df)
    per_level = build_per_level(attempts, df_levels)
    return build_student_summary(per_level)


def run_weight_and_threshold_sections(resumen_alumno: pd.DataFrame) -> tuple[dict, dict]:
    weight_result = run_weight_sensitivity_analysis(
        resumen_alumno,
        deltas=WEIGHT_DELTAS,
        n_monte_carlo=N_MONTE_CARLO,
        concentration=CONCENTRATION,
        seed=SEED,
    )
    threshold_result = run_threshold_sensitivity_analysis(
        resumen_alumno, low=THRESHOLD_LOW, high=THRESHOLD_HIGH
    )
    return weight_result, threshold_result


def write_weight_sensitivity_artifacts(weight_result: dict, output_dir: Path = OUTPUT_DIR) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    grid = weight_result["grid"]
    grid.to_csv(output_dir / "sensibilidad_pesos_grid.csv", index=False)

    mc_resumen = weight_result["monte_carlo"]["resumen_por_alumno"]
    mc_resumen.to_csv(output_dir / "sensibilidad_pesos_monte_carlo.csv", index=False)

    n_sensibles = int((mc_resumen["categoria_estabilidad"] == "sensible_a_los_pesos").sum())
    n_estables = int((mc_resumen["categoria_estabilidad"] == "estable").sum())

    md_lines = [
        "# Sensibilidad de la señal de apoyo a los pesos AHP",
        "",
        "Analisis EXPLORATORIO: comprueba cuanto cambia la clasificacion de "
        "apoyo (senal_apoyo_score >= 0.50) si se usan pesos distintos a los "
        "AHP actuales. No selecciona ni recomienda un esquema de pesos.",
        "",
        f"- Pesos AHP base: {weight_result['base_weights']}",
        f"- Umbral usado en este analisis: {weight_result['threshold']}",
        f"- Muestras Monte Carlo: {N_MONTE_CARLO} (concentracion Dirichlet={CONCENTRATION}, semilla={SEED})",
        "",
        "## Grid uno-a-uno (± 10% / ± 20% por criterio) y pesos iguales",
        "",
        _dataframe_to_markdown_table(grid),
        "",
        "`alumnos_que_cambian_clasificacion` cuenta, para cada configuracion, "
        "cuantos alumnos pasan de tener senal de apoyo a no tenerla (o "
        "viceversa) respecto a los pesos AHP originales. "
        "`correlacion_spearman_vs_ahp` compara el orden completo de "
        "puntuaciones, no solo la clasificacion binaria.",
        "",
        "## Perturbacion Monte Carlo alrededor de los pesos AHP",
        "",
        f"De {mc_resumen.shape[0]} alumnos: {n_estables} con clasificacion estable "
        f"(frecuencia de señal <=5% o >=95% en las {N_MONTE_CARLO} muestras), "
        f"{n_sensibles} sensibles a los pesos (frecuencia entre 20% y 80%).",
        "",
        _dataframe_to_markdown_table(mc_resumen),
        "",
    ]
    (output_dir / "sensibilidad_pesos.md").write_text("\n".join(md_lines), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ordenado = mc_resumen.sort_values("frecuencia_senal_apoyo", ascending=True)
    colores = ordenado["categoria_estabilidad"].map(
        {"estable": "#2f6f73", "mayormente_estable": "#a5b567", "sensible_a_los_pesos": "#a65f3f"}
    )
    ax.barh(ordenado["student_id"], ordenado["frecuencia_senal_apoyo"], color=colores)
    ax.axvline(0.5, color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("Frecuencia de señal de apoyo en perturbaciones Monte Carlo")
    ax.set_xlim(0, 1)
    ax.set_title("Sensibilidad de la señal de apoyo a los pesos (Monte Carlo)")
    fig.tight_layout()
    fig.savefig(output_dir / "sensibilidad_pesos_monte_carlo.png", dpi=110)
    plt.close(fig)


def write_threshold_sensitivity_artifacts(threshold_result: dict, output_dir: Path = OUTPUT_DIR) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    grid = threshold_result["grid"]
    grid.to_csv(output_dir / "sensibilidad_umbral_grid.csv", index=False)

    breakpoints = threshold_result["breakpoints"]
    intervals = threshold_result["intervalos_estables"]

    md_lines = [
        "# Sensibilidad de la señal de apoyo al umbral de activación",
        "",
        "Analisis de escenarios, no una busqueda de umbral optimo: no existe "
        "una etiqueta docente externa validada contra la que optimizar el "
        f"umbral. Rango explorado: [{threshold_result['low']}, {threshold_result['high']}].",
        "",
        "## Alumnos con señal de apoyo por umbral (rejilla de 0.02)",
        "",
        _dataframe_to_markdown_table(grid),
        "",
        "## Umbral exacto en el que cada alumno cambia de clasificación",
        "",
        _dataframe_to_markdown_table(breakpoints),
        "",
        "## Intervalos de umbral con clasificación conjunta estable",
        "",
        "Los límites son las puntuaciones reales de los alumnos, no una "
        "rejilla arbitraria más fina que los propios datos.",
        "",
        _dataframe_to_markdown_table(intervals),
        "",
    ]
    (output_dir / "sensibilidad_umbral.md").write_text("\n".join(md_lines), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.step(grid["umbral"], grid["n_con_senal"], where="post", color="#2f6f73")
    ax.axvline(0.50, color="gray", linestyle="--", linewidth=1, label="Umbral actual (0.50)")
    ax.set_xlabel("Umbral de senal_apoyo_score")
    ax.set_ylabel("Nº de alumnos con señal de apoyo")
    ax.set_title("Sensibilidad al umbral de activación")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "sensibilidad_umbral.png", dpi=110)
    plt.close(fig)


def write_clustering_artifacts(clustering_result: dict, output_dir: Path = OUTPUT_DIR) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    asignaciones_largas = pd.concat(
        [
            _flatten_assignments(clustering_result["semillas"]["resumen"], clustering_result["semillas"]["asignaciones"], "semilla", "semillas"),
            _flatten_assignments(clustering_result["perturbaciones"]["resumen"], clustering_result["perturbaciones"]["asignaciones"], "repeticion", "perturbaciones"),
            _flatten_assignments(clustering_result["loso"]["resumen"], clustering_result["loso"]["asignaciones"], "alumno_excluido", "loso"),
        ],
        ignore_index=True,
    )
    asignaciones_largas.to_csv(output_dir / "clustering_asignaciones.csv", index=False)

    coasignacion = clustering_result["coasignacion"]
    coasignacion.to_csv(output_dir / "clustering_coasignacion.csv")

    baseline = clustering_result["baseline"]
    k_base = baseline["numero_clusters_modelo"] if baseline else None
    silhouette_base = baseline["silhouette_global_modelo"] if baseline else None

    md_lines = [
        "# Robustez del clustering de alumnos",
        "",
        clustering_result["silhouette_caveat"],
        "",
        f"- Solucion base: k={k_base}, silhouette={silhouette_base}",
        f"- Semillas probadas: {clustering_result['n_seeds']} (sin perturbar los datos)",
        f"- Perturbaciones probadas: {clustering_result['n_perturbations']} "
        f"(ruido gaussiano, sd={clustering_result['noise_sd']} en unidades estandarizadas)",
        f"- Leave-One-Student-Out: {clustering_result['loso']['resumen'].shape[0]} repeticiones (una por alumno)",
        "",
        "## Correlacion entre las variables del clustering",
        "",
        _dataframe_to_markdown_table(clustering_result["correlacion_variables"].reset_index().rename(columns={"index": "variable"})),
        "",
        "## Varianza explicada por componente principal (PCA)",
        "",
        _dataframe_to_markdown_table(clustering_result["varianza_explicada_pca"]),
        "",
        "Si el primer componente concentra la mayor parte de la varianza, el "
        "clustering separa principalmente un unico eje de rendimiento "
        "general, no varias dimensiones independientes.",
        "",
        "## Distribución de k elegido en las repeticiones",
        "",
        _dataframe_to_markdown_table(clustering_result["distribucion_k"]),
        "",
        "## Leave-One-Student-Out (ARI frente a la solución base, resto de alumnos)",
        "",
        _dataframe_to_markdown_table(clustering_result["loso"]["resumen"]),
        "",
        "## Comparación con clustering jerárquico aglomerativo (mismo k)",
        "",
        f"ARI (KMeans vs. jerárquico, enlace de Ward): {clustering_result['jerarquico_vs_kmeans'].get('ari')}",
        "",
        "## Estabilidad individual (coasignación media con los compañeros de su cluster base)",
        "",
        _dataframe_to_markdown_table(clustering_result["estabilidad_individual"]),
        "",
    ]
    (output_dir / "clustering_robustez.md").write_text("\n".join(md_lines), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(coasignacion.values, vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(len(coasignacion.columns)))
    ax.set_xticklabels(coasignacion.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(coasignacion.index)))
    ax.set_yticklabels(coasignacion.index)
    ax.set_title("Matriz de coasignación (frecuencia en el mismo cluster)")
    fig.colorbar(im, ax=ax, label="Frecuencia")
    fig.tight_layout()
    fig.savefig(output_dir / "clustering_coasignacion.png", dpi=110)
    plt.close(fig)


def write_combined_summary(
    weight_result: dict,
    threshold_result: dict,
    clustering_result: dict,
    resumen_alumno: pd.DataFrame,
    output_dir: Path = OUTPUT_DIR,
) -> dict:
    baseline = clustering_result["baseline"]
    resumen = {
        "generado": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "n_alumnos": int(resumen_alumno.shape[0]),
        "parametros": {
            "seed": SEED,
            "n_monte_carlo": N_MONTE_CARLO,
            "concentration": CONCENTRATION,
            "weight_deltas": list(WEIGHT_DELTAS),
            "n_perturbations": N_PERTURBATIONS,
            "n_seeds": N_SEEDS,
            "noise_sd": NOISE_SD,
            "threshold_low": THRESHOLD_LOW,
            "threshold_high": THRESHOLD_HIGH,
        },
        "pesos": {
            "n_alumnos_sensibles_monte_carlo": int(
                (weight_result["monte_carlo"]["resumen_por_alumno"]["categoria_estabilidad"] == "sensible_a_los_pesos").sum()
            ),
            "max_alumnos_que_cambian_en_grid": int(weight_result["grid"]["alumnos_que_cambian_clasificacion"].max()),
            "correlacion_spearman_min_en_grid": float(weight_result["grid"]["correlacion_spearman_vs_ahp"].min()),
        },
        "umbral": {
            "n_con_senal_umbral_actual_050": int(
                threshold_result["grid"].loc[threshold_result["grid"]["umbral"].sub(0.50).abs().idxmin(), "n_con_senal"]
            ),
            "n_intervalos_estables": int(threshold_result["intervalos_estables"].shape[0]),
        },
        "clustering": {
            "k_base": baseline["numero_clusters_modelo"] if baseline else None,
            "silhouette_base": baseline["silhouette_global_modelo"] if baseline else None,
            "varianza_pc1": float(clustering_result["varianza_explicada_pca"]["varianza_explicada"].iloc[0])
            if not clustering_result["varianza_explicada_pca"].empty
            else None,
            "ari_vs_jerarquico": clustering_result["jerarquico_vs_kmeans"].get("ari"),
            "ari_loso_min": float(clustering_result["loso"]["resumen"]["ari_vs_base_resto_alumnos"].min())
            if not clustering_result["loso"]["resumen"].empty
            else None,
            "k_estable_en_repeticiones": bool(clustering_result["distribucion_k"].shape[0] <= 1),
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "sensibilidad_resumen.json").write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    return resumen


def main() -> None:
    data_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DATA_PATH
    if not data_path.exists():
        raise SystemExit(f"No se ha encontrado el archivo de trazas: {data_path}.")

    OUTPUT_DIR.mkdir(exist_ok=True)
    resumen_alumno = build_load_resumen_alumno(data_path)

    print("Ejecutando sensibilidad de pesos y umbral...")
    weight_result, threshold_result = run_weight_and_threshold_sections(resumen_alumno)
    write_weight_sensitivity_artifacts(weight_result)
    write_threshold_sensitivity_artifacts(threshold_result)

    print("Ejecutando robustez del clustering (semillas + perturbaciones + LOSO)...")
    clustering_result = run_clustering_robustness_analysis(
        resumen_alumno,
        seed=SEED,
        n_perturbations=N_PERTURBATIONS,
        n_seeds=N_SEEDS,
        noise_sd=NOISE_SD,
    )
    write_clustering_artifacts(clustering_result)

    resumen_final = write_combined_summary(weight_result, threshold_result, clustering_result, resumen_alumno)

    print()
    print(json.dumps(resumen_final, indent=2, ensure_ascii=False, default=str))
    print()
    print(f"Artefactos guardados en {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
