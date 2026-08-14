"""Informe técnico consolidado, separado de la interfaz docente.

Reúne en un único documento (Markdown / HTML / PDF) los análisis técnicos
que ya no se muestran en el localhost del profesor (clustering detallado,
PCA, sensibilidad y robustez, modelo experimental de sesiones, evaluación
sintética del verificador de cifras) para que los tutores puedan revisar
el proyecto en profundidad.

No recalcula nada de forma distinta al pipeline: todo el contenido se
construye a partir de los artefactos que `run_pipeline.py` ya genera en
`--output-dir` (por defecto `outputs/`) y de los objetos en memoria que
`run_full_pipeline` calcula en la misma ejecución. Los identificadores de
alumno que aparecen aquí son los mismos códigos pseudonimizados de origen
que usa el resto del proyecto: no se incluyen nombres reales.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def read_artifact_text(path: Path) -> str:
    """Lee un artefacto de texto ya generado por el pipeline, o una nota si falta.

    No recalcula el contenido: si el artefacto no existe (p.ej. porque se
    ejecuto con `--skip-sensitivity`), se documenta la ausencia en vez de
    inventar cifras.
    """
    if not path.exists():
        return f"_No disponible en esta ejecución (no se encontró `{path.name}`)._"
    return path.read_text(encoding="utf-8").strip()


def _format_dataset_description(
    num_alumnos: int,
    num_sesiones: int,
    num_intentos: int,
    num_niveles: int,
    periodo_inicio: str | None,
    periodo_fin: str | None,
) -> str:
    periodo = (
        f"{periodo_inicio} a {periodo_fin}"
        if periodo_inicio and periodo_fin
        else "no disponible (sin marcas temporales validas)"
    )
    return f"""## 1. Descripción del conjunto de datos

- Alumnos: {num_alumnos}
- Sesiones detectadas: {num_sesiones}
- Intentos reconstruidos: {num_intentos}
- Niveles con actividad registrada: {num_niveles}
- Periodo temporal cubierto: {periodo}

Esta es una muestra piloto de carácter exploratorio, no un estudio poblacional: los resultados de las secciones siguientes (clustering, sensibilidad, modelo de sesión) deben leerse como orientativos para esta muestra concreta, no como evidencia generalizable. Los alumnos se identifican mediante identificadores pseudonimizados de origen: la pseudonimización se realiza antes de que los datos lleguen a este sistema, el proyecto no reemplaza nombres ni genera nuevos códigos, y no se dispone de la tabla de correspondencia con identidades reales. Estos datos deben tratarse como información educativa potencialmente sensible. Está previsto que se incorporen nuevas trazas en el futuro: todos los análisis de este informe deben reevaluarse (volviendo a ejecutar `run_pipeline.py`) cuando el conjunto de datos crezca, en vez de asumir que las cifras aquí mostradas siguen vigentes.
"""


def _format_clustering_section(student_clustering: dict[str, Any] | None) -> str:
    if not student_clustering:
        return """## 2. Clustering

No hay suficientes alumnos o variables completas en esta ejecución para calcular un clustering (se requieren al menos 3 alumnos con progreso, fluidez e intentos por nivel completos).
"""
    variables = ", ".join(student_clustering.get("variables_usadas", []))
    resultados_cluster = student_clustering["resultados_cluster"]
    silhouette_rows = "\n".join(
        f"| {int(row['numero_clusters'])} | {round(float(row['silhouette']), 3)} | {round(float(row['inercia']), 2)} |"
        for _, row in resultados_cluster.iterrows()
    )
    centroides = student_clustering["centroides"]
    centroides_rows = "\n".join(
        f"| {int(row['cluster'])} | {round(float(row['pct_superados']), 2)} | "
        f"{round(float(row['pct_superados_a_la_primera']), 2)} | {round(float(row['intentos_por_nivel']), 2)} |"
        for _, row in centroides.iterrows()
    )
    asignacion = student_clustering["resultado_clustering"]
    asignacion_rows = "\n".join(
        f"| {row['student_id']} | {int(row['cluster'])} | {round(float(row['silhouette_individual']), 3)} |"
        for _, row in asignacion.sort_values("cluster").iterrows()
    )
    n_alumnos = asignacion.shape[0]
    return f"""## 2. Clustering

- Variables utilizadas: {variables} (estandarizadas con media 0 y desviación típica 1 antes de KMeans).
- Preprocesamiento: `StandardScaler` (normalización z-score) sobre las tres variables.
- Valores de k evaluados: {", ".join(str(int(k)) for k in resultados_cluster["numero_clusters"])}.
- k seleccionado: {student_clustering["numero_clusters_modelo"]} (silhouette global: {round(float(student_clustering["silhouette_global_modelo"]), 3)}).

### Silhouette por k evaluado

| k | silhouette | inercia |
| --- | --- | --- |
{silhouette_rows}

### Centroides (unidades originales, no estandarizadas)

| cluster | pct_superados medio | pct_superados_a_la_primera medio | intentos_por_nivel medio |
| --- | --- | --- | --- |
{centroides_rows}

### Asignación por alumno (identificador pseudonimizado) y silhouette individual

| alumno | cluster | silhouette individual |
| --- | --- | --- |
{asignacion_rows}

Advertencia sobre el tamaño de muestra: con {n_alumnos} alumnos, el coeficiente silhouette (global e individual) es una medida inestable y debe leerse con cautela; no es una validación externa. Conclusión prudente: la solución de clustering describe una estructura observada en esta muestra concreta y bajo las perturbaciones evaluadas en la sección 3, no evidencia de perfiles generalizables a otra población.
"""


def _format_reproducibility_section(
    manifest: dict[str, Any] | None,
    num_tests: int | None,
    platform_info: str | None,
) -> str:
    if not manifest:
        return """## 9. Reproducibilidad y pruebas

No hay un manifiesto de ejecución disponible (`run_manifest.json`) para esta ejecución.
"""
    parametros = manifest.get("parametros", {})
    entorno = manifest.get("entorno", {})
    paquetes = entorno.get("paquetes", {})
    paquetes_rows = "\n".join(f"| {nombre} | {version} |" for nombre, version in paquetes.items())
    hashes = manifest.get("hashes_artefactos_numericos", {})
    hashes_rows = "\n".join(f"| {nombre} | `{valor[:16]}…` |" for nombre, valor in hashes.items())
    tests_line = (
        f"- Tests automáticos superados en el momento de generar este informe: {num_tests}."
        if num_tests is not None
        else "- Número de tests: no recalculado en esta ejecución (ver `pytest -q` para el recuento actual)."
    )
    return f"""## 9. Reproducibilidad y pruebas

- Semilla global: {parametros.get("seed", "no disponible")}
- Bootstrap (modelo de sesión): {parametros.get("n_bootstrap", "no disponible")} repeticiones
- Permutaciones (modelo de sesión): {parametros.get("n_permutations", "no disponible")}
- Muestras Monte Carlo (sensibilidad de pesos): {parametros.get("n_monte_carlo", "no disponible")}
- Plataforma de validación: {platform_info or entorno.get("sistema_operativo", "no disponible")} (Python {entorno.get("python_version", "no disponible")})
{tests_line}

### Versiones de paquetes relevantes

| paquete | versión |
| --- | --- |
{paquetes_rows}

### Hashes de artefactos numéricos (primeros 16 caracteres, ver `run_manifest.json` para el hash completo)

| artefacto | hash sha256 (recortado) |
| --- | --- |
{hashes_rows}

La cobertura de tests no se recalcula automáticamente en cada ejecución del pipeline: el número de tests superados se documenta cuando se proporciona explícitamente (ver más arriba); para el detalle de cobertura por archivo, ejecutar `pytest --cov` de forma manual.
"""


def _format_model_selection_section() -> str:
    """Evaluación y selección del modelo local de Ollama.

    A diferencia del resto de secciones de este informe, este apartado no se
    recalcula en cada ejecución de `run_pipeline.py`: documenta una
    evaluación manual, realizada una única vez sobre el equipo de
    desarrollo, que comparó `llama3:latest` con dos alternativas más ligeras
    en memoria (`qwen2.5:3b-instruct` y `llama3:8b-instruct-q2_K`) usando en
    los tres casos el mismo prompt, los mismos `RecommendationCandidate` y el
    mismo validador de producción (`find_individual_recommendation_violations`).
    Los resultados corresponden a un número reducido de pruebas en un único
    equipo: no se afirma que sean generalizables a otro hardware, ni que una
    familia de modelos sea mejor en términos generales.
    """
    return """## 8. Evaluación y selección del modelo local

### 8.1 Metodología

Cada modelo se evaluó con la arquitectura de generación independiente por
candidato: una llamada a Ollama por `RecommendationCandidate`, validación
completa contra ese candidato, un único reintento correctivo si la primera
respuesta se rechaza, y respaldo determinista si el reintento también
falla. Antes de evaluar cualquier alternativa nueva se ejecutó primero un
piloto de un único candidato, deteniendo la evaluación sin continuar con el
resto si la memoria disponible bajaba de un umbral de seguridad durante la
generación. Todas las respuestas se revisaron manualmente además de pasar
el validador automático, para detectar posibles falsos negativos del propio
validador.

### 8.2 Resultados por modelo

| Modelo | Tamaño en disco | RAM mínima observada (piloto) | Recomendaciones válidas (revisión manual) | Motivo de descarte |
| --- | --- | --- | --- | --- |
| `llama3:latest` | ~4,7 GB | 0,92 GB libres | Calidad de redacción adecuada en las pruebas realizadas | No se descarta: es el modelo seleccionado |
| `qwen2.5:3b-instruct` | ~1,9 GB | Sin problema de memoria (5,5–6,2 GB libres) | 1 de 10 candidatos | Calidad insuficiente |
| `llama3:8b-instruct-q2_K` | ~3,2 GB | 1,37 GB libres | 0 de 1 (piloto; no se continuó) | Memoria insuficiente y degradación lingüística |

**`llama3:latest`**: con el flujo conjunto anterior (todas las
recomendaciones en una sola llamada) se observaron confusiones entre
entidades y problemas de correspondencia candidato-recomendación; la
generación independiente por candidato corrigió claramente ese problema.
Su limitación es el consumo de memoria: en el equipo de desarrollo (15,65 GB
de RAM totales), un piloto con `keep_alive=0` (que descarga el modelo justo
después de cada llamada) observó un mínimo de 0,92 GB libres durante una
única generación activa. `keep_alive=0` evita que el modelo quede
residente entre candidatos, pero no reduce ese pico transitorio mientras
la generación está en curso.

**`qwen2.5:3b-instruct`**: en la evaluación con el prompt y el validador de
producción, solo 1 de 10 recomendaciones resultó realmente válida tras la
revisión manual (una de las 2 que el validador automático había aceptado
resultó ser un falso negativo, corregido posteriormente en el validador).
Los problemas más frecuentes fueron: omisión de la entidad o del
identificador técnico obligatorio, omisión de la cifra de evidencia
concreta, y copia literal de etiquetas del prompt (por ejemplo, "Finalidad
observable:") en el segundo intento.

**`llama3:8b-instruct-q2_K`**: cuantización más agresiva de la misma
familia que `llama3:latest`. En el piloto (un único candidato), el mínimo
de memoria observado (1,37 GB) mejoró frente a `llama3:latest` pero siguió
sin superar el umbral de seguridad de 1,5 GB; además, el modelo respondió
en inglés en los dos intentos del piloto, un problema de fidelidad
lingüística no observado en los otros dos modelos. Por la combinación de
ambos motivos no se continuó con una evaluación completa de los 10
candidatos.

### 8.3 Limitaciones de esta evaluación

- Realizada en un único equipo (15,65 GB de RAM); el resultado de la
  comprobación de memoria no es necesariamente representativo de otro
  hardware, y por eso la aplicación permite configurar el umbral
  (`OLLAMA_MIN_AVAILABLE_RAM_GB`) y usar un servidor remoto en lugar de
  bajarlo.
- El validador automático no realiza una comprensión semántica completa del
  texto generado: la revisión manual descrita arriba es la que decide si
  una recomendación es realmente válida, no solo si supera el validador.
- No se afirma que `llama3:latest` obtenga una tasa de aciertos del 100%
  frente al validador de producción en un uso continuado, ni que el sistema
  garantice recomendaciones correctas sin revisión docente.
"""


def build_technical_report_markdown(
    *,
    generated_at: str,
    num_alumnos: int,
    num_sesiones: int,
    num_intentos: int,
    num_niveles: int,
    periodo_inicio: str | None,
    periodo_fin: str | None,
    student_clustering: dict[str, Any] | None,
    clustering_robustez_md: str,
    sensibilidad_pesos_md: str,
    sensibilidad_umbral_md: str,
    modelo_sesion_md: str,
    fidelity_checker_md: str,
    manifest: dict[str, Any] | None,
    num_tests: int | None = None,
    platform_info: str | None = None,
    artifact_table: list[tuple[str, str, str]] | None = None,
) -> str:
    """Ensambla el informe técnico completo a partir de artefactos ya generados por el pipeline.

    No recalcula clustering, sensibilidad, modelo de sesión ni la
    evaluación del detector de fidelidad: los incorpora tal cual estan en
    los ficheros `.md` que `run_pipeline.py` ya escribe en `--output-dir`,
    bajo los apartados numerados que pide el pedido. Solo construye de
    forma nueva la descripción del conjunto de datos, el resumen de
    clustering (2), la reproducibilidad (9) y las conclusiones (10), todo a
    partir de datos ya calculados en la misma ejecución. La sección 8
    (evaluación y selección del modelo local) es la única excepción: es una
    evaluación manual documentada una sola vez, no un artefacto recalculado
    en cada ejecución (ver `_format_model_selection_section`).
    """
    artifact_table = artifact_table or []
    indice = "\n".join(
        f"{i}. {titulo}"
        for i, titulo in enumerate(
            [
                "Descripción del conjunto de datos",
                "Clustering",
                "Robustez del clustering",
                "PCA",
                "Sensibilidad de la señal de apoyo",
                "Modelos experimentales de sesiones",
                "Evaluación del texto generado mediante Ollama",
                "Evaluación y selección del modelo local",
                "Reproducibilidad y pruebas",
                "Conclusiones técnicas",
                "Artefactos generados",
            ],
            start=1,
        )
    )

    dataset_section = _format_dataset_description(
        num_alumnos, num_sesiones, num_intentos, num_niveles, periodo_inicio, periodo_fin
    )
    clustering_section = _format_clustering_section(student_clustering)

    robustez_section = f"## 3. Robustez del clustering\n\n{clustering_robustez_md}\n"
    pca_section = f"""## 4. PCA

La varianza explicada por componente y las cargas de las variables se documentan dentro del análisis de robustez del clustering (sección 3, "Varianza explicada por componente principal"). Aclaración expresa: aunque el primer componente suele concentrar la mayor parte de la varianza en esta muestra, **no debe leerse simplemente como "rendimiento general"**: es una combinación lineal de las tres variables estandarizadas (progreso, fluidez e intentos por nivel) y su interpretación pedagógica concreta depende de los pesos (cargas) de cada variable en ese componente, que también se documentan en la sección 3. Un componente dominante indica que esas variables se mueven juntas en esta muestra concreta, no que midan un único constructo pedagógico validado.
"""

    sensibilidad_section = (
        f"## 5. Sensibilidad de la señal de apoyo\n\n"
        f"### 5.1 Sensibilidad a los pesos AHP\n\n{sensibilidad_pesos_md}\n\n"
        f"### 5.2 Sensibilidad al umbral operativo\n\n{sensibilidad_umbral_md}\n\n"
        "Advertencia: el umbral operativo (0.50) y los pesos AHP no están validados externamente; son valores de partida exploratorios, ajustables por el profesorado desde la interfaz.\n"
    )

    modelo_sesion_section = f"## 6. Modelos experimentales de sesiones\n\n{modelo_sesion_md}\n"

    fidelity_section = f"""## 7. Evaluación del texto generado mediante Ollama

El objetivo actual de Ollama en la aplicación es generar **únicamente la sección de recomendaciones** del informe global e individual: no redacta interpretaciones de las secciones ni ninguna cifra o lista, que siempre las inserta el motor determinista. La verificación automática de cifras (`check_llm_report_fidelity`) contrasta, de forma heurística, los números que aparecen en esas recomendaciones contra las métricas calculadas; no es una validación semántica completa (no detecta afirmaciones cualitativas falsas sin cifras, ni omisiones de contenido).

Los casos en los que se sustituyen las recomendaciones de Ollama por el respaldo determinista (`render_specific_global_recommendations_markdown` / `render_individual_recommendations_markdown`) son: (a) una proporción alta de cifras sin corresponder a las métricas calculadas ("alerta alta"), o (b) una mención no justificada a clustering/perfiles/patrones cuando la evidencia enviada al modelo nunca incluye esos datos. En ambos casos el docente ve el estado "Se ha utilizado una recomendación de respaldo".

### Evaluación sintética del detector de fidelidad numérica

{fidelity_checker_md}
"""

    conclusiones_section = f"""## 10. Conclusiones técnicas

- **Resultados suficientemente estables para orientar la revisión docente**: el sistema de calidad de soluciones (estrellas, pasos) y los resúmenes descriptivos por alumno/nivel/bloque, al ser cálculos directos sobre las trazas (no modelos ajustados), no dependen de decisiones metodológicas discutibles.
- **Resultados exploratorios, a tratar con cautela**: el clustering de alumnos, el modelo experimental de sesión (LOSO) y la señal de apoyo dependen de un tamaño de muestra reducido ({num_alumnos} alumnos); sus intervalos de confianza son amplios y varios alumnos son sensibles a cambios pequeños en pesos, umbral o semilla (secciones 3 y 5).
- **Elementos mostrados al profesor**: progreso, fluidez, intentos por nivel, bloques y niveles con más repetición, calidad de soluciones, puntuación continua y etiqueta de priorización de la señal de apoyo, recomendaciones generadas mediante IA local, y un estado sencillo de verificación o fallback.
- **Elementos reservados a esta evaluación técnica**: etiqueta y número de clúster, silhouette, centroides, PCA, matrices de estabilidad y coasignación, Leave-One-Student-Out, resultados Monte Carlo, configuraciones completas de sensibilidad, y precisión/recall/F1 del detector de fidelidad.
- **Resultados que deben reevaluarse al incorporar más alumnos**: todos los de clustering, sensibilidad y modelo de sesión (secciones 2 a 6): están calculados sobre la muestra piloto actual y no se congelan como verdad de referencia.
"""

    artefactos_rows = "\n".join(
        f"| {nombre} | {contenido} | `{ruta}` |" for nombre, contenido, ruta in artifact_table
    )
    artefactos_section = f"""## 11. Artefactos generados

| artefacto | contenido | ruta dentro de outputs |
| --- | --- | --- |
{artefactos_rows}
"""

    return f"""# Informe técnico de análisis — Articoding xAPI

Generado: {generated_at}

Este informe consolida los análisis técnicos del proyecto (clustering, sensibilidad y robustez, modelo experimental de sesiones, evaluación del detector de fidelidad numérica) para revisión por parte de los tutores. No sustituye ni duplica el informe docente: ese informe muestra solo las métricas, la señal de apoyo y las recomendaciones útiles para la revisión en el aula. No incluye nombres reales del alumnado, solo identificadores pseudonimizados de origen.

## Índice

{indice}

{dataset_section}
{clustering_section}
{robustez_section}
{pca_section}
{sensibilidad_section}
{modelo_sesion_section}
{fidelity_section}
{_format_model_selection_section()}
{_format_reproducibility_section(manifest, num_tests, platform_info)}
{conclusiones_section}
{artefactos_section}"""
