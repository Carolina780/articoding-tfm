"""Analisis de sensibilidad y robustez (fase P1.2).

Todo lo que hay aqui es analisis EXPLORATORIO sobre decisiones que ya eran
conocidas como potencialmente arbitrarias: los pesos AHP de la senal de
apoyo, su umbral de activacion (0.50) y el clustering de alumnos. El
objetivo no es mejorar ninguna cifra ni encontrar una configuracion
"optima" -no existe una etiqueta docente externa contra la que optimizar-,
sino comprobar cuanto cambian las conclusiones actuales ante variaciones
pequenas y razonables de esas decisiones.

Reutiliza siempre las funciones ya validadas en src/xapi_report.py
(`build_support_signal_dataset`, `build_student_clustering`, ...): este
modulo nunca reimplementa esa logica, solo la ejecuta muchas veces con
parametros distintos y agrega los resultados.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from src.xapi_report import (
    build_student_clustering,
    build_support_ahp_weights,
    build_support_signal_dataset,
    normalize_support_weights,
)

DEFAULT_THRESHOLD = 0.50
SUPPORT_CRITERIA = ["bajo_progreso", "muchos_intentos", "baja_fluidez", "tiene_pendientes"]
CLUSTERING_VARIABLES = ["pct_superados", "pct_superados_a_la_primera", "intentos_por_nivel"]

SILHOUETTE_CAVEAT = (
    "Con el numero de alumnos disponible (n=8), el coeficiente silhouette es "
    "una medida muy inestable: se reporta con caracter orientativo, no como "
    "evidencia concluyente de la calidad del agrupamiento."
)


# ---------------------------------------------------------------------------
# 1. Sensibilidad de los pesos de la senal de apoyo
# ---------------------------------------------------------------------------


def equal_support_weights() -> dict[str, float]:
    """Pesos iguales entre los cuatro criterios, como referencia neutra."""
    return {criterion: 1.0 / len(SUPPORT_CRITERIA) for criterion in SUPPORT_CRITERIA}


def score_students(
    resumen_alumno: pd.DataFrame,
    weights: dict[str, float],
    threshold: float = DEFAULT_THRESHOLD,
) -> pd.DataFrame:
    """Puntua a los alumnos con unos pesos y un umbral dados.

    Reutiliza `build_support_signal_dataset` para el calculo de
    `senal_apoyo_score` (que ya normaliza los pesos), y aplica aqui el
    umbral de forma independiente porque `build_support_signal_dataset` usa
    un umbral fijo (0.50) para su propia columna `senal_apoyo`, pensada para
    el uso normal de la app, no para el analisis de sensibilidad del umbral.
    """
    dataset = build_support_signal_dataset(resumen_alumno, weights=weights)
    result = dataset[["student_id", "senal_apoyo_score"]].copy()
    result["senal_apoyo"] = result["senal_apoyo_score"] >= threshold
    result["margen_umbral"] = (result["senal_apoyo_score"] - threshold).round(3)
    return result.sort_values("senal_apoyo_score", ascending=False).reset_index(drop=True)


def perturb_single_weight(base_weights: dict[str, float], criterion: str, delta: float) -> dict[str, float]:
    """Aumenta/disminuye un unico criterio un `delta` relativo (p.ej. +0.10 = +10%)
    y renormaliza todo el vector para que la suma vuelva a ser 1.
    """
    if criterion not in base_weights:
        raise ValueError(f"Criterio desconocido: {criterion}")
    raw = dict(base_weights)
    raw[criterion] = max(raw[criterion] * (1.0 + delta), 0.0)
    total = sum(raw.values())
    if total <= 0:
        raise ValueError("La perturbacion ha anulado todos los pesos; reduce el delta.")
    return {key: value / total for key, value in raw.items()}


def build_weight_grid(
    base_weights: dict[str, float] | None = None,
    deltas: tuple[float, ...] = (-0.20, -0.10, 0.10, 0.20),
) -> list[dict[str, Any]]:
    """Configuraciones de pesos a evaluar: AHP base, pesos iguales, y una
    perturbacion "uno a uno" por cada criterio y cada delta (aumentando o
    disminuyendo un unico criterio cada vez, con el resto renormalizado).
    """
    base_weights = normalize_support_weights(base_weights or build_support_ahp_weights()["pesos"])
    configuraciones: list[dict[str, Any]] = [
        {"nombre": "AHP (base)", "tipo": "base", "criterio_perturbado": None, "delta": None, "pesos": base_weights},
        {"nombre": "Pesos iguales", "tipo": "referencia", "criterio_perturbado": None, "delta": None, "pesos": equal_support_weights()},
    ]
    for criterion in SUPPORT_CRITERIA:
        for delta in deltas:
            configuraciones.append(
                {
                    "nombre": f"{criterion} {delta:+.0%}",
                    "tipo": "grid_uno_a_uno",
                    "criterio_perturbado": criterion,
                    "delta": delta,
                    "pesos": perturb_single_weight(base_weights, criterion, delta),
                }
            )
    return configuraciones


def evaluate_weight_configurations(
    resumen_alumno: pd.DataFrame,
    configuraciones: list[dict[str, Any]],
    threshold: float = DEFAULT_THRESHOLD,
    base_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Puntua a los alumnos con cada configuracion y la compara frente a la
    configuracion AHP base: numero de alumnos cuya clasificacion cambia y
    correlacion de Spearman entre las puntuaciones (equivalente a la
    correlacion entre los rankings).
    """
    base_weights = normalize_support_weights(base_weights or build_support_ahp_weights()["pesos"])
    baseline_scores = score_students(resumen_alumno, base_weights, threshold)
    baseline_indexed = baseline_scores.set_index("student_id")

    filas = []
    puntuaciones_por_config: dict[str, pd.DataFrame] = {}
    for config in configuraciones:
        scored = score_students(resumen_alumno, config["pesos"], threshold)
        puntuaciones_por_config[config["nombre"]] = scored
        aligned = scored.set_index("student_id").reindex(baseline_indexed.index)
        cambios = int((aligned["senal_apoyo"] != baseline_indexed["senal_apoyo"]).sum())
        correlacion, _p_valor = spearmanr(
            baseline_indexed["senal_apoyo_score"].to_numpy(),
            aligned["senal_apoyo_score"].to_numpy(),
        )
        filas.append(
            {
                "configuracion": config["nombre"],
                "tipo": config.get("tipo"),
                "criterio_perturbado": config.get("criterio_perturbado"),
                "delta": config.get("delta"),
                "alumnos_que_cambian_clasificacion": cambios,
                "correlacion_spearman_vs_ahp": round(float(correlacion), 3) if correlacion is not None else None,
            }
        )

    return {
        "resumen": pd.DataFrame(filas),
        "puntuaciones_por_configuracion": puntuaciones_por_config,
        "puntuaciones_base": baseline_scores,
    }


def monte_carlo_weight_samples(
    base_weights: dict[str, float] | None = None,
    n_samples: int = 2000,
    concentration: float = 50.0,
    seed: int = 42,
) -> list[dict[str, float]]:
    """Genera pesos validos (no negativos, suma 1) con una distribucion de
    Dirichlet centrada en los pesos AHP.

    `concentration` controla la dispersion: cuanto mayor, mas concentradas
    quedan las muestras alrededor de los pesos originales (perturbacion mas
    pequena). Con concentration=50 la desviacion tipica de cada peso ronda
    0.05-0.07 en estos datos, del orden de una perturbacion pequena y no de
    un barrido exhaustivo del simplex.
    """
    base_weights = normalize_support_weights(base_weights or build_support_ahp_weights()["pesos"])
    criteria = list(base_weights.keys())
    base = np.array([base_weights[c] for c in criteria], dtype=float)
    alpha = np.clip(base * concentration, 1e-3, None)
    rng = np.random.default_rng(seed)
    samples = rng.dirichlet(alpha, size=n_samples)
    return [dict(zip(criteria, row)) for row in samples]


def run_monte_carlo_weight_sensitivity(
    resumen_alumno: pd.DataFrame,
    base_weights: dict[str, float] | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    n_samples: int = 2000,
    concentration: float = 50.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Para cada muestra Monte Carlo de pesos (perturbacion pequena alrededor
    del AHP), calcula la puntuacion y clasificacion de cada alumno. Agrega,
    por alumno: frecuencia con la que recibe senal de apoyo, puntuacion
    media y desviacion, y margen medio respecto al umbral.
    """
    base_weights = normalize_support_weights(base_weights or build_support_ahp_weights()["pesos"])
    samples = monte_carlo_weight_samples(base_weights, n_samples=n_samples, concentration=concentration, seed=seed)
    student_ids = resumen_alumno["student_id"].tolist()

    filas_score: list[np.ndarray] = []
    filas_clasificacion: list[np.ndarray] = []
    for weights in samples:
        scored = score_students(resumen_alumno, weights, threshold).set_index("student_id")
        filas_score.append(scored.loc[student_ids, "senal_apoyo_score"].to_numpy())
        filas_clasificacion.append(scored.loc[student_ids, "senal_apoyo"].to_numpy())

    score_matrix = pd.DataFrame(filas_score, columns=student_ids)
    classification_matrix = pd.DataFrame(filas_clasificacion, columns=student_ids)

    frecuencia = classification_matrix.mean(axis=0)
    media = score_matrix.mean(axis=0)
    std = score_matrix.std(axis=0)

    resumen_alumno_mc = pd.DataFrame(
        {
            "student_id": student_ids,
            "frecuencia_senal_apoyo": frecuencia.values,
            "score_medio": media.values,
            "score_std": std.values,
            "margen_medio_umbral": (media.values - threshold),
        }
    )

    def categorize(freq: float) -> str:
        if freq <= 0.05 or freq >= 0.95:
            return "estable"
        if freq <= 0.20 or freq >= 0.80:
            return "mayormente_estable"
        return "sensible_a_los_pesos"

    resumen_alumno_mc["categoria_estabilidad"] = resumen_alumno_mc["frecuencia_senal_apoyo"].apply(categorize)
    resumen_alumno_mc = resumen_alumno_mc.round(3).sort_values("frecuencia_senal_apoyo", ascending=False).reset_index(drop=True)

    return {
        "n_samples": n_samples,
        "concentration": concentration,
        "seed": seed,
        "resumen_por_alumno": resumen_alumno_mc,
        "score_matrix": score_matrix,
    }


def run_weight_sensitivity_analysis(
    resumen_alumno: pd.DataFrame,
    base_weights: dict[str, float] | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    deltas: tuple[float, ...] = (-0.20, -0.10, 0.10, 0.20),
    n_monte_carlo: int = 2000,
    concentration: float = 50.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Orquesta el analisis de sensibilidad de pesos completo (grid uno-a-uno
    + pesos iguales + Monte Carlo) para usarlo desde el script, el notebook
    y la app con una unica llamada.
    """
    base_weights = normalize_support_weights(base_weights or build_support_ahp_weights()["pesos"])
    grid = build_weight_grid(base_weights, deltas=deltas)
    grid_eval = evaluate_weight_configurations(resumen_alumno, grid, threshold=threshold, base_weights=base_weights)
    monte_carlo = run_monte_carlo_weight_sensitivity(
        resumen_alumno,
        base_weights=base_weights,
        threshold=threshold,
        n_samples=n_monte_carlo,
        concentration=concentration,
        seed=seed,
    )
    return {
        "base_weights": base_weights,
        "threshold": threshold,
        "grid": grid_eval["resumen"],
        "puntuaciones_base": grid_eval["puntuaciones_base"],
        "monte_carlo": monte_carlo,
    }


# ---------------------------------------------------------------------------
# 2. Sensibilidad del umbral de activacion
# ---------------------------------------------------------------------------


def score_with_ahp_baseline(resumen_alumno: pd.DataFrame, base_weights: dict[str, float] | None = None) -> pd.DataFrame:
    base_weights = normalize_support_weights(base_weights or build_support_ahp_weights()["pesos"])
    dataset = build_support_signal_dataset(resumen_alumno, weights=base_weights)
    return (
        dataset[["student_id", "senal_apoyo_score"]]
        .sort_values("senal_apoyo_score", ascending=False)
        .reset_index(drop=True)
    )


def threshold_grid_summary(scored_baseline: pd.DataFrame, thresholds: np.ndarray | None = None) -> pd.DataFrame:
    """Numero y porcentaje de alumnos con senal de apoyo para cada umbral de
    una rejilla. La rejilla es solo para el grafico/tabla resumen: los
    puntos exactos de cambio de clasificacion se calculan aparte en
    `threshold_breakpoints`, sin depender de la resolucion de la rejilla.
    """
    if thresholds is None:
        thresholds = np.round(np.arange(0.30, 0.701, 0.02), 3)
    n_total = scored_baseline.shape[0]
    filas = []
    for umbral in thresholds:
        clasificados = scored_baseline["senal_apoyo_score"] >= umbral
        filas.append(
            {
                "umbral": round(float(umbral), 3),
                "n_con_senal": int(clasificados.sum()),
                "pct_con_senal": round(100 * clasificados.mean(), 1) if n_total else None,
            }
        )
    return pd.DataFrame(filas)


def threshold_breakpoints(scored_baseline: pd.DataFrame) -> pd.DataFrame:
    """El umbral exacto en el que cada alumno deja de tener senal de apoyo es
    su propio senal_apoyo_score (por diseño: senal_apoyo = score >= umbral).
    Es un valor exacto, no una aproximacion de rejilla.
    """
    return (
        scored_baseline[["student_id", "senal_apoyo_score"]]
        .rename(columns={"senal_apoyo_score": "umbral_de_cambio"})
        .sort_values("umbral_de_cambio", ascending=False)
        .reset_index(drop=True)
    )


def threshold_stability_intervals(scored_baseline: pd.DataFrame, low: float = 0.30, high: float = 0.70) -> pd.DataFrame:
    """Intervalos de umbral, dentro de [low, high], en los que la
    clasificacion conjunta de todos los alumnos permanece exactamente igual
    (los limites son las propias puntuaciones de los alumnos, no una rejilla
    arbitraria: evita la falsa precision de una rejilla mas fina que los
    datos disponibles).
    """
    scores_en_rango = sorted(s for s in scored_baseline["senal_apoyo_score"].unique() if low < s < high)
    limites = sorted({round(low, 6), *[round(s, 6) for s in scores_en_rango], round(high, 6)})
    filas = []
    for a, b in zip(limites[:-1], limites[1:]):
        punto_medio = (a + b) / 2
        con_senal = scored_baseline.loc[scored_baseline["senal_apoyo_score"] >= punto_medio, "student_id"]
        filas.append(
            {
                "umbral_desde": round(a, 3),
                "umbral_hasta": round(b, 3),
                "n_con_senal": int(con_senal.shape[0]),
                "alumnos_con_senal": ", ".join(sorted(con_senal)),
            }
        )
    return pd.DataFrame(filas)


def run_threshold_sensitivity_analysis(
    resumen_alumno: pd.DataFrame,
    base_weights: dict[str, float] | None = None,
    thresholds: np.ndarray | None = None,
    low: float = 0.30,
    high: float = 0.70,
) -> dict[str, Any]:
    base_weights = normalize_support_weights(base_weights or build_support_ahp_weights()["pesos"])
    scored = score_with_ahp_baseline(resumen_alumno, base_weights)
    return {
        "puntuaciones": scored,
        "grid": threshold_grid_summary(scored, thresholds=thresholds),
        "breakpoints": threshold_breakpoints(scored),
        "intervalos_estables": threshold_stability_intervals(scored, low=low, high=high),
        "low": low,
        "high": high,
    }


# ---------------------------------------------------------------------------
# 3. Robustez del clustering
# ---------------------------------------------------------------------------


def clustering_variable_correlation(resumen_alumno: pd.DataFrame) -> pd.DataFrame:
    """Correlacion de Pearson entre las 3 variables usadas en el clustering.
    Ayuda a comprobar si realmente aportan informacion distinta o si estan
    muy correlacionadas entre si (ver tambien `clustering_pca_variance_ratio`).
    """
    return resumen_alumno[CLUSTERING_VARIABLES].corr(method="pearson").round(3)


def clustering_pca_variance_ratio(resumen_alumno: pd.DataFrame) -> pd.DataFrame:
    """Varianza explicada por componente principal sobre las variables
    estandarizadas del clustering. Si el primer componente explica la
    mayoria de la varianza, el clustering esta separando principalmente un
    unico eje (rendimiento general), no varias dimensiones independientes.
    """
    data = resumen_alumno[CLUSTERING_VARIABLES].dropna()
    n_components = min(len(CLUSTERING_VARIABLES), data.shape[0])
    if n_components < 1:
        return pd.DataFrame(columns=["componente", "varianza_explicada", "varianza_explicada_acumulada"])

    X_scaled = StandardScaler().fit_transform(data.astype(float))
    pca = PCA(n_components=n_components, random_state=0)
    pca.fit(X_scaled)
    return pd.DataFrame(
        {
            "componente": [f"PC{i + 1}" for i in range(n_components)],
            "varianza_explicada": np.round(pca.explained_variance_ratio_, 3),
            "varianza_explicada_acumulada": np.round(np.cumsum(pca.explained_variance_ratio_), 3),
        }
    )


def _perturb_students(resumen_alumno: pd.DataFrame, noise_sd: float, rng: np.random.Generator) -> pd.DataFrame:
    """Anade ruido gaussiano a las variables del clustering, con desviacion
    tipica = noise_sd * (desviacion tipica original de cada variable).

    Esto equivale a perturbar `noise_sd` unidades en la escala estandarizada
    que usa `build_student_clustering` internamente, sin tener que
    reimplementar su escalado: build_student_clustering reescala de nuevo
    los datos perturbados por su cuenta.
    """
    perturbado = resumen_alumno.copy()
    for variable in CLUSTERING_VARIABLES:
        std = perturbado[variable].std(ddof=0)
        if not std or np.isnan(std):
            continue
        ruido = rng.normal(loc=0.0, scale=noise_sd * std, size=len(perturbado))
        perturbado[variable] = perturbado[variable] + ruido
    return perturbado


def run_seed_sensitivity(resumen_alumno: pd.DataFrame, seeds: range = range(42, 72)) -> dict[str, Any]:
    """Repite el clustering completo (incluida su seleccion interna de k)
    variando unicamente la semilla de KMeans, sin perturbar los datos. Con
    n_init=20 ya usado dentro de build_student_clustering, se espera que
    esto sea bastante estable; sirve para confirmarlo.
    """
    filas = []
    asignaciones: list[pd.Series] = []
    for seed in seeds:
        resultado = build_student_clustering(resumen_alumno, random_state=seed)
        if resultado is None:
            filas.append({"semilla": seed, "estado": "no_evaluable", "k_elegido": None, "silhouette": None})
            continue
        asignacion = resultado["resultado_clustering"].set_index("student_id")["cluster"]
        asignaciones.append(asignacion)
        filas.append(
            {
                "semilla": seed,
                "estado": "evaluado",
                "k_elegido": resultado["numero_clusters_modelo"],
                "silhouette": resultado["silhouette_global_modelo"],
            }
        )
    return {"resumen": pd.DataFrame(filas), "asignaciones": asignaciones}


def run_perturbation_sensitivity(
    resumen_alumno: pd.DataFrame, n_repeats: int = 200, noise_sd: float = 0.10, seed: int = 42
) -> dict[str, Any]:
    """Repite el clustering completo sobre versiones ligeramente perturbadas
    de los datos (ver `_perturb_students`), con una semilla de KMeans
    distinta y reproducible en cada repeticion.
    """
    rng = np.random.default_rng(seed)
    filas = []
    asignaciones: list[pd.Series] = []
    for i in range(n_repeats):
        perturbado = _perturb_students(resumen_alumno, noise_sd=noise_sd, rng=rng)
        resultado = build_student_clustering(perturbado, random_state=seed + i)
        if resultado is None:
            filas.append({"repeticion": i, "estado": "no_evaluable", "k_elegido": None, "silhouette": None})
            continue
        asignacion = resultado["resultado_clustering"].set_index("student_id")["cluster"]
        asignaciones.append(asignacion)
        filas.append(
            {
                "repeticion": i,
                "estado": "evaluado",
                "k_elegido": resultado["numero_clusters_modelo"],
                "silhouette": resultado["silhouette_global_modelo"],
            }
        )
    return {
        "resumen": pd.DataFrame(filas),
        "asignaciones": asignaciones,
        "noise_sd": noise_sd,
        "n_repeats": n_repeats,
        "seed": seed,
    }


def run_loso_clustering(resumen_alumno: pd.DataFrame, random_state: int = 42) -> dict[str, Any]:
    """Repite el clustering excluyendo, cada vez, a un unico alumno, y
    compara (con ARI, invariante a la numeracion de clusters) la asignacion
    del resto de alumnos frente a la solucion con todos los alumnos.
    """
    baseline = build_student_clustering(resumen_alumno, random_state=random_state)
    baseline_asignacion = (
        baseline["resultado_clustering"].set_index("student_id")["cluster"] if baseline is not None else None
    )

    filas = []
    asignaciones: list[pd.Series] = []
    for student_id in resumen_alumno["student_id"]:
        subset = resumen_alumno[resumen_alumno["student_id"] != student_id].reset_index(drop=True)
        resultado = build_student_clustering(subset, random_state=random_state)
        if resultado is None:
            filas.append({"alumno_excluido": student_id, "estado": "no_evaluable", "k_elegido": None, "silhouette": None, "ari_vs_base_resto_alumnos": None})
            continue
        asignacion = resultado["resultado_clustering"].set_index("student_id")["cluster"]
        asignaciones.append(asignacion)

        ari_vs_base = None
        if baseline_asignacion is not None:
            comunes = asignacion.index.intersection(baseline_asignacion.index)
            if len(comunes) >= 2:
                ari_vs_base = round(
                    float(adjusted_rand_score(baseline_asignacion.loc[comunes], asignacion.loc[comunes])), 3
                )

        filas.append(
            {
                "alumno_excluido": student_id,
                "estado": "evaluado",
                "k_elegido": resultado["numero_clusters_modelo"],
                "silhouette": resultado["silhouette_global_modelo"],
                "ari_vs_base_resto_alumnos": ari_vs_base,
            }
        )
    return {"baseline": baseline, "resumen": pd.DataFrame(filas), "asignaciones": asignaciones}


def compare_with_hierarchical(resumen_alumno: pd.DataFrame, k: int | None, random_state: int = 42) -> dict[str, Any]:
    """Compara la solucion KMeans elegida con clustering jerarquico
    aglomerativo (enlace de Ward) usando el mismo numero de grupos k: un
    algoritmo con un principio distinto (sin centroides ni inicializacion
    aleatoria), como contraste exploratorio, no como alternativa mejor.
    """
    data = resumen_alumno[["student_id", *CLUSTERING_VARIABLES]].dropna().reset_index(drop=True)
    if k is None or k < 2 or data.shape[0] < 2:
        return {"ari": None, "motivo": "Datos insuficientes para comparar con clustering jerarquico.", "k": k}

    kmeans_resultado = build_student_clustering(resumen_alumno, random_state=random_state)
    if kmeans_resultado is None:
        return {"ari": None, "motivo": "No hay solucion KMeans base con la que comparar.", "k": k}

    X_scaled = StandardScaler().fit_transform(data[CLUSTERING_VARIABLES].astype(float))
    jerarquico = AgglomerativeClustering(n_clusters=k, linkage="ward")
    etiquetas_jerarquico = jerarquico.fit_predict(X_scaled)

    kmeans_asignacion = kmeans_resultado["resultado_clustering"].set_index("student_id")["cluster"]
    jerarquico_asignacion = pd.Series(etiquetas_jerarquico, index=data["student_id"], name="cluster")
    comunes = kmeans_asignacion.index.intersection(jerarquico_asignacion.index)

    ari = adjusted_rand_score(kmeans_asignacion.loc[comunes], jerarquico_asignacion.loc[comunes])
    return {
        "ari": round(float(ari), 3),
        "k": k,
        "asignacion_jerarquico": jerarquico_asignacion,
        "asignacion_kmeans": kmeans_asignacion,
    }


def coassignment_matrix(asignaciones: list[pd.Series]) -> pd.DataFrame:
    """Frecuencia con la que cada pareja de alumnos queda en el mismo
    cluster, contando solo las repeticiones en las que ambos estan
    presentes (relevante para LOSO, donde falta un alumno en cada
    repeticion). Compara "misma asignacion dentro de cada repeticion", nunca
    numeros de cluster entre repeticiones distintas: por construccion es
    invariante a la permutacion de etiquetas.
    """
    if not asignaciones:
        return pd.DataFrame()

    estudiantes = sorted(set().union(*(set(a.index) for a in asignaciones)))
    juntos = pd.DataFrame(0.0, index=estudiantes, columns=estudiantes)
    contados = pd.DataFrame(0.0, index=estudiantes, columns=estudiantes)
    for asignacion in asignaciones:
        presentes = list(asignacion.index)
        for i in presentes:
            for j in presentes:
                contados.loc[i, j] += 1
                if asignacion.loc[i] == asignacion.loc[j]:
                    juntos.loc[i, j] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        matriz = juntos / contados
    return matriz.fillna(0.0).round(3)


def individual_cluster_stability(baseline_result: dict[str, Any] | None, coassignment: pd.DataFrame) -> pd.DataFrame:
    """Para cada alumno, coasignacion media con sus companeros de cluster en
    la solucion base (todos los alumnos, sin perturbar). Valores altos: se
    agrupa de forma consistente con esos companeros a traves de las
    repeticiones. Valores bajos: su agrupacion depende de la semilla, la
    perturbacion o de que alumno se ha excluido -candidato a caso frontera-.
    """
    if baseline_result is None or coassignment.empty:
        return pd.DataFrame(columns=["student_id", "cluster_base", "companeros_cluster_base", "estabilidad_individual"])

    asignacion_base = baseline_result["resultado_clustering"].set_index("student_id")["cluster"]
    filas = []
    for alumno, cluster in asignacion_base.items():
        companeros = [otro for otro, c in asignacion_base.items() if c == cluster and otro != alumno]
        validos = [c for c in companeros if c in coassignment.columns] if alumno in coassignment.index else []
        estabilidad = round(float(coassignment.loc[alumno, validos].mean()), 3) if validos else None
        filas.append(
            {
                "student_id": alumno,
                "cluster_base": int(cluster),
                "companeros_cluster_base": ", ".join(companeros) if companeros else "(cluster de 1 alumno)",
                "estabilidad_individual": estabilidad,
            }
        )
    return pd.DataFrame(filas).sort_values("estabilidad_individual", ascending=True, na_position="last").reset_index(drop=True)


def run_clustering_robustness_analysis(
    resumen_alumno: pd.DataFrame,
    seed: int = 42,
    n_perturbations: int = 200,
    n_seeds: int = 30,
    noise_sd: float = 0.10,
) -> dict[str, Any]:
    """Orquesta todo el analisis de robustez del clustering: correlacion y
    PCA de las variables, clustering base, sensibilidad a semilla,
    sensibilidad a perturbaciones pequenas, Leave-One-Student-Out,
    comparacion con clustering jerarquico, matriz de coasignacion,
    estabilidad individual y distribucion de k elegido.
    """
    correlacion = clustering_variable_correlation(resumen_alumno)
    varianza_pca = clustering_pca_variance_ratio(resumen_alumno)
    baseline = build_student_clustering(resumen_alumno, random_state=seed)

    semillas = run_seed_sensitivity(resumen_alumno, seeds=range(seed, seed + n_seeds))
    perturbaciones = run_perturbation_sensitivity(resumen_alumno, n_repeats=n_perturbations, noise_sd=noise_sd, seed=seed)
    loso = run_loso_clustering(resumen_alumno, random_state=seed)

    k_para_jerarquico = baseline["numero_clusters_modelo"] if baseline is not None else None
    jerarquico = compare_with_hierarchical(resumen_alumno, k=k_para_jerarquico, random_state=seed)

    todas_las_asignaciones = semillas["asignaciones"] + perturbaciones["asignaciones"] + loso["asignaciones"]
    coasignacion = coassignment_matrix(todas_las_asignaciones)
    estabilidad_individual = individual_cluster_stability(baseline, coasignacion)

    resumen_repeticiones = pd.concat(
        [
            semillas["resumen"].assign(origen="semillas"),
            perturbaciones["resumen"].assign(origen="perturbaciones"),
            loso["resumen"].assign(origen="loso"),
        ],
        ignore_index=True,
    )
    evaluadas = resumen_repeticiones[resumen_repeticiones["estado"] == "evaluado"]
    distribucion_k = (
        evaluadas.groupby("k_elegido").size().rename("repeticiones").reset_index()
        if not evaluadas.empty
        else pd.DataFrame(columns=["k_elegido", "repeticiones"])
    )

    return {
        "seed": seed,
        "n_perturbations": n_perturbations,
        "n_seeds": n_seeds,
        "noise_sd": noise_sd,
        "correlacion_variables": correlacion,
        "varianza_explicada_pca": varianza_pca,
        "baseline": baseline,
        "semillas": semillas,
        "perturbaciones": perturbaciones,
        "loso": loso,
        "jerarquico_vs_kmeans": jerarquico,
        "coasignacion": coasignacion,
        "estabilidad_individual": estabilidad_individual,
        "distribucion_k": distribucion_k,
        "resumen_repeticiones": resumen_repeticiones,
        "silhouette_caveat": SILHOUETTE_CAVEAT,
    }
