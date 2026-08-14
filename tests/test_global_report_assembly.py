"""Tests del ensamblado del informe: metricas deterministas + una unica seccion de recomendaciones.

Contexto (revision final del localhost y de los informes): las secciones
"Interpretacion generada mediante IA local" se eliminaron por completo. La
arquitectura final es: todas las cifras, listas y textos factuales del
informe (global e individual) las genera SIEMPRE el motor determinista; el
unico contenido que redacta Ollama es una lista de recomendaciones, que se
sanea (`sanitize_llm_recommendations`) para descartar cualquier titulo o
subtitulo que el modelo pueda haber anadido, y se inserta bajo un unico
titulo canonico "## Recomendaciones".

Los METRICS usados aqui son SINTETICOS (escritos a mano para los tests, no
proceden de datos reales de alumnado).
"""

from __future__ import annotations

from typing import Any

from src.xapi_report import (
    GLOBAL_REPORT_SECTIONS,
    assemble_global_report_markdown,
    assemble_individual_report_markdown,
    build_prompt_recomendaciones_alumno,
    build_prompt_recomendaciones_clase,
    build_level_block_reference,
    build_qualitative_evidence_alumno,
    build_qualitative_evidence_clase,
    check_llm_report_fidelity,
    contains_disallowed_quantitative_figures,
    fidelity_status_label,
    find_linguistic_violations,
    find_semantic_structure_violations,
    render_deterministic_individual_markdown,
    render_deterministic_markdown,
    render_fidelity_summary_message,
    render_global_categories_levels_section,
    render_global_evidence_limitations_section,
    render_global_examples_section,
    render_global_patterns_section,
    render_global_priority_section,
    render_global_progress_observed_section,
    render_global_quality_section,
    render_global_summary_section,
    render_individual_comparison_section,
    render_individual_evidences_section,
    render_individual_levels_to_review_section,
    render_individual_progress_observed_section,
    render_individual_summary_section,
    render_individual_sessions_section,
    render_individual_support_section,
    render_specific_global_recommendations_markdown,
    sanitize_llm_recommendations,
    RecommendationCandidate,
)


def _global_metrics(num_alumnos: int = 8) -> dict[str, Any]:
    return {
        "num_alumnos": num_alumnos,
        "niveles_unicos": 45,
        "niveles_completados_grupo": 38,
        "intentos_totales_grupo": 210,
        "pct_superados_medio": 62.5,
        "pct_a_la_primera_medio": 40.2,
        "intentos_por_nivel_mediana": 1.8,
        "media_estrellas": 2.3,
        "pct_3_estrellas": 35.0,
        "mediana_pasos": 10,
        "soluciones_con_calidad": 20,
        # Fase 7: evidencias docentes agregadas a nivel de grupo (independiente
        # de bloques_dificiles/niveles_dificiles, que siguen alimentando el
        # sistema de recomendaciones sin cambios).
        "categorias_para_revisar": [
            {
                "category_id": "conditionals", "category_name": "Condicionales",
                "num_students": 3, "num_events": 5,
                "criteria_labels": ["comparación no disponible en varios alumnos"],
            }
        ],
        "niveles_para_revisar_evidencia": [
            {
                "level_id": "loops_9", "category_name": "Bucles",
                "num_students": 2, "num_events": 2,
                "criteria_labels": ["soluciones repetidas sin cambios en varios alumnos"],
            }
        ],
        "patrones_grupales": [
            {
                "pattern_type": "repeated_solution_no_change", "label": "Soluciones repetidas sin cambios",
                "num_students": 2, "num_levels": 2, "num_events": 3,
                "example_levels": ["loops_9"],
                "interpretation": "La solución se mantuvo exactamente igual entre dos intentos consecutivos.",
            }
        ],
        "progreso_grupal": {
            "num_students_with_retries": 3, "num_retry_events": 6,
            "num_students_with_improvement": 2, "num_improvement_events": 4,
            "num_steps_reduced_events": 2, "num_stars_increased_events": 1, "num_criterion_gained_events": 1,
        },
        "ejemplos_grupales": [
            {"teacher_facing_text": "Intento 1 (fallo) → intento 2 (éxito). La categoría trabaja: Bucles."}
        ],
        "cobertura_comparaciones": {"total_events": 20, "comparable_events": 16, "comparison_unavailable_events": 4},
        "alumnos_apoyo": [
            {
                "student_id": "a1",
                "pct_superados": 40.0,
                "intentos_por_nivel": 3.2,
                "niveles_superados": 5,
                "motivo": "progreso bajo",
            }
        ],
        "alumnos_buen_rendimiento": [
            {
                "student_id": "a2",
                "pct_superados": 90.0,
                "intentos_por_nivel": 1.1,
                "niveles_superados": 40,
                "motivo": "buen progreso",
            }
        ],
        "senal_apoyo_ponderada": [
            {
                "student_id": "a1",
                "pct_superados": 40.0,
                "intentos_por_nivel": 3.2,
                "senal_apoyo_score": 0.62,
                "senal_apoyo": True,
                "bajo_progreso": True,
                "muchos_intentos": False,
                "baja_fluidez": False,
                "niveles_pendientes": 2,
                "motivo": "progreso por debajo de la media (65.0%); 2 niveles pendientes",
            },
            {
                "student_id": "a2",
                "pct_superados": 90.0,
                "intentos_por_nivel": 1.1,
                "senal_apoyo_score": 0.1,
                "senal_apoyo": False,
                "bajo_progreso": False,
                "muchos_intentos": False,
                "baja_fluidez": False,
                "niveles_pendientes": 0,
                "motivo": "sin señales destacadas segun las reglas definidas",
            },
        ],
        "bloques_dificiles": [
            {"bloque": "Operadores", "niveles": 5, "intentos_mediana": 3.0, "tasa_exito_pct": 70.0}
        ],
        "bloques_faciles": [
            {"bloque": "Tipos de datos", "niveles": 4, "intentos_mediana": 1.2, "tasa_exito_pct": 95.0}
        ],
        "niveles_dificiles": [],
        "bloques_mejor_calidad": [
            {"bloque": "Tipos de datos", "estrellas_media_bloque": 2.8, "pct_3_estrellas_bloque": 60.0, "pasos_mediana_bloque": 8}
        ],
        "bloques_peor_calidad": [
            {"bloque": "Bucles", "estrellas_media_bloque": 1.5, "pct_3_estrellas_bloque": 10.0, "pasos_mediana_bloque": 20}
        ],
        # Hechos de bloque FUSIONADOS (única fuente para la evidencia dinámica,
        # ver build_block_facts/build_qualitative_evidence_clase): "Operadores"
        # combina aquí lo que antes venían siendo dos entradas separadas
        # (bloques_dificiles y, si aplicara, bloques_peor_calidad).
        "bloques_relevantes": [
            {
                "bloque": "Operadores",
                "intentos_mediana": 3.0,
                "tasa_exito_pct": 70.0,
                "motivos": ["bloque con mayor repetición de intentos del grupo"],
            },
        ],
    }


GLOBAL_METRICS = _global_metrics()


def _individual_metrics(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "student_id": "alumno_1",
        "num_alumnos": 12,
        "niveles_intentados": 30,
        "niveles_superados": 25,
        "niveles_pendientes": 5,
        "pct_superados": 83.3,
        "pct_superados_a_la_primera": 70.0,
        "intentos_totales": 60,
        "intentos_por_nivel": 2.0,
        "sesiones_detectadas": 3,
        "intentos_incompletos": 2,
        "media_clase_pct_superados": 70.0,
        "media_clase_intentos_por_nivel": 1.9,
        "media_clase_pct_a_la_primera": 55.0,
        "niveles_a_revisar": [
            {"level_name": "loops_3", "bloque": "Bucles", "num_intentos": 6, "superado": True, "a_la_primera": False}
        ],
        # Fase 6: seleccion nueva basada en evidencias (independiente del
        # ranking "niveles_a_revisar" de arriba, que sigue usando el
        # sistema de recomendaciones sin tocar).
        "niveles_para_revisar": [
            {
                "level_id": "loops_3", "document_code": "5-3", "level_title": "Un pequeño giro",
                "category_id": "loops", "category_name": "Bucles",
                "reason": "La solución cambió inmediatamente antes de superar este nivel.",
            }
        ],
        "evidencias_del_proceso": [
            {"teacher_facing_text": "Intento 1 (fallo) → intento 2 (éxito). La categoría trabaja: Bucles."}
        ],
        "progreso_observado": [
            {"teacher_facing_text": "El número de pasos pasó de 11 a 9. La categoría trabaja: Bucles."}
        ],
        # Lista COMPLETA de niveles pendientes (ver build_individual_metrics):
        # nunca se filtra por el ranking de "más intentos" (niveles_a_revisar).
        "niveles_pendientes_detalle": [
            {"level_name": "conditionals_2", "bloque": "Condicionales", "num_intentos": 1},
        ],
        "senal_apoyo_score": 0.62,
        "senal_apoyo": True,
        "senal_apoyo_motivo": "mas intentos por nivel que la mediana",
        "senal_apoyo_cerca_umbral": False,
        "media_estrellas": 2.5,
        "pct_3_estrellas": 80.0,
        "mediana_pasos": 6,
        "soluciones_con_calidad": 20,
        "bloque_mejor_calidad": [],
        "bloque_peor_calidad": [],
        "clustering": None,
        "perfil_aprendizaje": "progreso constante",
    }
    base.update(overrides)
    return base


INDIVIDUAL_METRICS = _individual_metrics()
INDIVIDUAL_METRICS_NO_SESSIONS = _individual_metrics(sesiones_detectadas=0)
INDIVIDUAL_METRICS_NO_LEVELS_PARA_REVISAR = _individual_metrics(niveles_para_revisar=[])
INDIVIDUAL_METRICS_NEAR_THRESHOLD = _individual_metrics(senal_apoyo_score=0.53, senal_apoyo_cerca_umbral=True)

# Candidatos de ejemplo (corrección definitiva, P6): usados solo por los tests
# que necesitan `metrics["recommendation_candidates"]` presente, sin añadir la
# clave a los fixtures GLOBAL_METRICS/INDIVIDUAL_METRICS compartidos (eso
# activaría las comprobaciones estrictas candidato-only en el resto de tests
# de este fichero, que siguen validos frente a la evidencia antigua).
_SAMPLE_GLOBAL_CANDIDATE = RecommendationCandidate(
    candidate_id="bloque:Operadores",
    alcance="bloque",
    entidad="Operadores",
    identificador_tecnico=None,
    estado=None,
    evidencia_principal="mediana de 3 intentos por nivel",
    referencia_comparacion="mediana del grupo: 1,8 intentos",
    motivo_seleccion="repetición de intentos por encima de la referencia del grupo",
    clasificacion="revisión prioritaria",
    acciones_permitidas=("resolver un nivel de este bloque en clase paso a paso",),
    finalidad_observable="observar en qué paso concreto aparecen las dudas del grupo",
    inferencias_prohibidas=("afirmar una causa concreta de la repetición",),
    valor_numerico=3.0,
    bloque="Operadores",
    alumno=None,
)

_SAMPLE_INDIVIDUAL_CANDIDATE = RecommendationCandidate(
    candidate_id="nivel:conditionals_2",
    alcance="nivel",
    entidad="conditionals_2",
    identificador_tecnico="conditionals_2",
    estado="intentado y no superado",
    evidencia_principal="1 intento registrado",
    referencia_comparacion=None,
    motivo_seleccion="único nivel pendiente del alumno",
    clasificacion="revisión prioritaria",
    acciones_permitidas=("pedir al alumno que explique el procedimiento seguido",),
    finalidad_observable="observar hasta qué paso puede avanzar sin ayuda",
    inferencias_prohibidas=("afirmar que se conoce la causa por la que no lo ha superado",),
    valor_numerico=1.0,
    bloque="Condicionales",
    alumno="alumno_1",
)


# --- Sin interpretaciones del LLM en ningun sitio ---


def test_deterministic_global_markdown_has_no_llm_interpretation_headings():
    markdown = render_deterministic_markdown(GLOBAL_METRICS)
    assert "Interpretacion generada" not in markdown
    assert "Interpretación generada" not in markdown
    assert "### Interpretacion" not in markdown


def test_deterministic_individual_markdown_has_no_llm_interpretation_headings():
    markdown = render_deterministic_individual_markdown(INDIVIDUAL_METRICS)
    assert "Interpretacion generada" not in markdown
    assert "Interpretación generada" not in markdown
    assert "### Interpretacion" not in markdown


def test_assembled_global_markdown_has_no_llm_interpretation_headings():
    markdown = assemble_global_report_markdown(
        GLOBAL_METRICS, "## Recomendaciones\n\n1. x."
    )
    assert "Interpretacion generada" not in markdown
    assert "Interpretación generada" not in markdown


def test_assembled_individual_markdown_has_no_llm_interpretation_headings():
    markdown = assemble_individual_report_markdown(
        INDIVIDUAL_METRICS, "## Recomendaciones\n\n1. x."
    )
    assert "Interpretacion generada" not in markdown
    assert "Interpretación generada" not in markdown


# --- Una unica seccion de recomendaciones y de calidad ---


def test_sanitize_llm_recommendations_strips_extra_headings_of_any_level():
    raw = (
        "## Perfil comparativo de referencia\n\nEl alumno encaja en un patron.\n\n"
        "## Recomendaciones\n\n1. Revisar nivel X.\n2. Trabajar calidad.\n\n"
        "### Calidad de soluciones\n\nDuplicado.\n\n"
        "# Nota final\n\nBuen trabajo."
    )
    sanitized = sanitize_llm_recommendations(raw)
    assert "## Perfil comparativo de referencia" not in sanitized
    assert "## Recomendaciones" not in sanitized
    assert "### Calidad de soluciones" not in sanitized
    assert "# Nota final" not in sanitized
    # El contenido (no encabezados) se conserva como cuerpo de recomendaciones.
    assert "1. Revisar nivel X." in sanitized
    assert "2. Trabajar calidad." in sanitized


def test_assembled_global_report_has_single_recommendations_and_quality_section():
    raw_llm_output = (
        "## Perfil comparativo de referencia\n\nTexto sobrante.\n\n"
        "## Recomendaciones\n\n1. Revisar bloque.\n\n"
        "## Nota final\n\nBuen trabajo."
    )
    body = sanitize_llm_recommendations(raw_llm_output)
    recommendations_markdown = "## Recomendaciones\n\n" + body
    markdown = assemble_global_report_markdown(GLOBAL_METRICS, recommendations_markdown)

    assert markdown.count("## Calidad de soluciones") == 1
    assert markdown.count("## Recomendaciones") == 1
    assert "Perfil comparativo de referencia" not in markdown


def test_assembled_individual_report_has_single_recommendations_and_summary_section():
    """Fase 6: "Calidad de soluciones" se fusionó dentro de "Resumen del

    recorrido" (ya no es un encabezado propio del informe individual); el
    dedup de encabezados inyectados por el LLM sigue probándose igual,
    contra el nuevo encabezado fusionado."""
    raw_llm_output = (
        "## Perfil comparativo de referencia\n\nEl alumno encaja en un patron 2.\n\n"
        "## Recomendaciones\n\n1. Revisar nivel X.\n\n"
        "## Resumen del recorrido\n\nDuplicado de resumen.\n\n"
        "## Nota final\n\nBuen trabajo."
    )
    body = sanitize_llm_recommendations(raw_llm_output)
    recommendations_markdown = "## Recomendaciones\n\n" + body
    markdown = assemble_individual_report_markdown(INDIVIDUAL_METRICS, recommendations_markdown)

    assert markdown.count("## Resumen del recorrido") == 1
    assert markdown.count("## Recomendaciones") == 1
    assert "## Calidad de soluciones" not in markdown
    assert "Perfil comparativo de referencia" not in markdown


# --- Terminologia: "Intentos por nivel" en vez de "Esfuerzo"/"Intensidad de intentos" ---


def test_global_summary_section_uses_intentos_por_nivel_terminology():
    """Fase 7: "Intentos por nivel" ya no es un encabezado propio del informe

    global (se fusionó en "Resumen del grupo"), pero la terminología
    narrativa debe seguir siendo la misma."""
    markdown, _available = render_global_summary_section(GLOBAL_METRICS)
    assert "intentos por nivel" in markdown
    assert "Esfuerzo" not in markdown
    assert "Intensidad de intentos" not in markdown


def test_individual_summary_section_uses_intentos_por_nivel_terminology():
    """Fase 6: "Intentos por nivel" ya no es un encabezado propio (se

    fusionó en "Resumen del recorrido"), pero la terminología narrativa
    debe seguir siendo la misma."""
    markdown, _available = render_individual_summary_section(INDIVIDUAL_METRICS)
    assert "intentos por nivel" in markdown
    assert "Esfuerzo" not in markdown
    assert "Intensidad de intentos" not in markdown


# --- Mediana de intentos por nivel: es mediana de medias por alumno, con coma decimal ---


def test_global_effort_section_uses_comma_decimal_and_simplified_teacher_text():
    """Revision manual del localhost (seccion 2): la vista docente ya no explica que

    1,54 es la mediana (entre alumnos) de la media individual de cada alumno; ese
    detalle metodologico queda en el informe tecnico. El texto narrativo sigue
    usando coma decimal y el titulo exacto acordado.
    """
    metrics = dict(GLOBAL_METRICS, intentos_por_nivel_mediana=1.54)
    markdown, available = render_global_summary_section(metrics)
    assert available is True
    assert "## Resumen del grupo" in markdown
    assert "1,54" in markdown
    assert "1.54" not in markdown
    assert "mediana de intentos por nivel (entre alumnos) es de 1,54" in markdown


def test_individual_summary_section_uses_comma_decimal_separator():
    metrics = dict(INDIVIDUAL_METRICS, intentos_por_nivel=1.5)
    markdown, available = render_individual_summary_section(metrics)
    assert available is True
    assert "media de 1,5 intentos por nivel" in markdown
    assert "1.5" not in markdown


def test_global_priority_section_replaces_apoyo_buen_rendimiento_heading():
    markdown, available = render_global_priority_section(GLOBAL_METRICS)
    assert available is True
    assert "## Priorización para la revisión docente" in markdown
    assert "Alumnos que pueden necesitar apoyo" not in markdown
    assert "Alumnos con buen rendimiento" not in markdown
    assert "buen rendimiento" not in markdown.lower()
    assert "### Alumnos priorizados para revisión según el criterio operativo" not in markdown
    assert "a1" in markdown
    assert "a2" in markdown


def test_global_priority_section_is_a_single_table_with_score_and_status():
    """Revision manual del localhost (seccion 3): sustituye las dos listas de prosa (con

    criterios distintos y no comparables) por una unica tabla con el mismo
    criterio operativo para todos los alumnos, priorizados o no. La vista docente
    ya no muestra puntuacion continua ni umbral: solo alumno, prioridad de
    revision y motivos en lenguaje natural (ese detalle queda en el informe
    tecnico / build_support_signal_dataset).
    """
    markdown, available = render_global_priority_section(GLOBAL_METRICS)
    assert available is True
    assert "| Alumno | Prioridad de revisión | Motivos principales |" in markdown
    # Sin `referencia_pct_superados_grupo` en la fila (fixture antiguo), el
    # motivo usa la etiqueta sin la evidencia cuantitativa entre paréntesis
    # (sección 3 de la revisión manual: "porcentaje de niveles superados
    # inferior a la media del grupo", nunca "progreso").
    assert (
        "| a1 | Priorizar revisión | porcentaje de niveles superados inferior a la media del grupo; "
        "2 niveles intentados sin superar |" in markdown
    )
    assert "| a2 | Sin prioridad destacada | sin indicadores destacados según los criterios actuales |" in markdown
    assert "progreso" not in markdown.lower()
    for forbidden in ("cluster", "perfil", "diagnostico", "diagnóstico", "causa de aprendizaje", "0.62", "0.1", "puntuación", "umbral"):
        assert forbidden not in markdown.lower()


def test_global_priority_section_reports_no_data_when_support_signal_dataset_is_empty():
    metrics = dict(GLOBAL_METRICS, senal_apoyo_ponderada=[])
    markdown, available = render_global_priority_section(metrics)
    assert available is False
    assert "No hay datos suficientes" in markdown


def test_deterministic_markdown_uses_priorizacion_heading_not_old_ones():
    markdown = render_deterministic_markdown(GLOBAL_METRICS)
    assert "## Priorización para la revisión docente" in markdown
    assert "Alumnos que pueden necesitar apoyo" not in markdown
    assert "Alumnos con buen rendimiento" not in markdown


def test_deterministic_markdown_has_no_esfuerzo_wording_anywhere():
    markdown = render_deterministic_markdown(GLOBAL_METRICS)
    assert "Esfuerzo" not in markdown
    assert "Intensidad de intentos" not in markdown


# --- Clustering: no aparece en el informe individual ni condiciona el prompt de recomendaciones ---


def test_individual_report_never_mentions_clustering_or_cluster_label():
    clustering_payload = {
        "cluster": 3,
        "fiabilidad_pertenencia": "alta",
        "silhouette_individual": 0.4,
        "centroide_cluster": {"pct_superados": 90.0, "pct_superados_a_la_primera": 60.0, "intentos_por_nivel": 1.5},
    }
    metrics_with_clustering = _individual_metrics(clustering=clustering_payload)
    markdown = render_deterministic_individual_markdown(metrics_with_clustering)
    for forbidden in ("cluster", "Cluster", "silhouette", "Perfil comparativo", "encaja"):
        assert forbidden not in markdown


def test_recommendation_prompt_evidence_unchanged_by_different_cluster_assignment():
    """La evidencia enviada a Ollama no debe cambiar si solo cambia la asignacion de cluster."""
    metrics_cluster_a = _individual_metrics(
        clustering={
            "cluster": 0,
            "fiabilidad_pertenencia": "alta",
            "silhouette_individual": 0.6,
            "centroide_cluster": {"pct_superados": 90.0, "pct_superados_a_la_primera": 60.0, "intentos_por_nivel": 1.5},
        }
    )
    metrics_cluster_b = _individual_metrics(
        clustering={
            "cluster": 2,
            "fiabilidad_pertenencia": "baja",
            "silhouette_individual": 0.05,
            "centroide_cluster": {"pct_superados": 10.0, "pct_superados_a_la_primera": 5.0, "intentos_por_nivel": 4.5},
        }
    )
    prompt_a = build_prompt_recomendaciones_alumno(metrics_cluster_a)
    prompt_b = build_prompt_recomendaciones_alumno(metrics_cluster_b)
    assert prompt_a == prompt_b
    # El prompt mínimo (revisión manual, sección 6) ya no repite una
    # prohibición específica de clustering: la evidencia sencillamente nunca
    # incluye esos datos (`build_qualitative_evidence_alumno` no lee
    # `metrics["clustering"]`), y `contains_unjustified_clustering_reference`
    # sigue rechazando de forma determinista cualquier mención igualmente.
    # Valores de silhouette suficientemente distintivos como para no
    # coincidir por casualidad con otra metrica del prompt.
    for forbidden_value in ("0.6", "0.05"):
        assert forbidden_value not in prompt_a


# --- Evidencia cualitativa (sin cifras exactas) para los prompts de recomendaciones ---


def test_qualitative_evidence_clase_contains_no_exact_figures():
    """Los agregados globales sin entidad propia (pct_superados_medio, etc.) se citan

    como hechos de alcance "grupo" (revisión manual, corrección definitiva):
    ya no se ocultan tras una etiqueta cualitativa, pero solo se puede citar
    la cifra real y verificada, nunca una inventada
    (`contains_disallowed_quantitative_figures`).
    """
    evidence = build_qualitative_evidence_clase(GLOBAL_METRICS)
    assert contains_disallowed_quantitative_figures(evidence, GLOBAL_METRICS) is False
    assert "Clasificación:" in evidence
    assert "70 %" in evidence  # tasa de éxito verificada del bloque Operadores (bloques_relevantes)


def test_qualitative_evidence_clase_uses_qualitative_labels_and_names():
    evidence = build_qualitative_evidence_clase(GLOBAL_METRICS)
    assert "- Grupo: el grupo" in evidence
    assert "Alcance: grupo" in evidence
    assert "Operadores" in evidence  # bloque canonico de las evidencias sinteticas (bloques_relevantes)
    assert "a1" in evidence  # identificador pseudonimizado priorizado


def test_qualitative_evidence_alumno_contains_no_exact_figures():
    """Las cifras del alumno y de sus niveles/bloques se citan directamente (ya no hay

    una lista aparte de "cifras verificadas"): solo se rechazan las que no
    coinciden con ningún dato real (`contains_disallowed_quantitative_figures`).
    """
    evidence = build_qualitative_evidence_alumno(INDIVIDUAL_METRICS)
    assert contains_disallowed_quantitative_figures(evidence, INDIVIDUAL_METRICS) is False
    assert "Clasificación:" in evidence
    assert "6 intentos" in evidence  # loops_3, ver niveles_a_revisar


def test_qualitative_evidence_alumno_preserves_level_identifiers_with_digits():
    """Los identificadores de nivel con dígitos (loops_3) SÍ deben conservarse: no son cifras."""
    evidence = build_qualitative_evidence_alumno(INDIVIDUAL_METRICS)
    assert "loops_3" in evidence
    assert contains_disallowed_quantitative_figures(evidence, INDIVIDUAL_METRICS) is False


def test_qualitative_evidence_alumno_reflects_comparison_with_class():
    below_class = _individual_metrics(pct_superados=40.0, media_clase_pct_superados=70.0)
    above_class = _individual_metrics(pct_superados=90.0, media_clase_pct_superados=70.0)
    evidence_below = build_qualitative_evidence_alumno(below_class)
    evidence_above = build_qualitative_evidence_alumno(above_class)
    assert "porcentaje de niveles intentados que ha superado: 40 %" in evidence_below
    assert "Referencia de comparación: media del grupo: 70 %" in evidence_below
    assert "porcentaje de niveles intentados que ha superado: 90 %" in evidence_above
    assert "Referencia de comparación: media del grupo: 70 %" in evidence_above


# --- "Niveles pendientes" (intentados y no superados) vs "sin intentos registrados" ---
#
# Revision manual: "El alumno no tiene niveles pendientes de superar" junto a
# "el progreso es inferior a la media" podia leerse como contradictorio.
# "niveles_pendientes" son SOLO niveles ya intentados y no superados (nunca
# niveles nunca intentados, que es "niveles_sin_intentos_registrados": un
# dato distinto que no debe llamarse "pendiente").


def test_progress_section_wording_matches_exact_calculation_of_pending_levels():
    alumno = _individual_metrics(
        niveles_intentados=10,
        niveles_superados=7,
        niveles_pendientes=3,
        niveles_sin_intentos_registrados=5,
    )
    markdown, _available = render_individual_summary_section(alumno)
    assert "De esos niveles intentados, 3 permanecen sin superar." in markdown
    assert "Hay 5 niveles de referencia sin ningún intento registrado" in markdown
    assert "no equivale a niveles intentados que permanezcan sin superar" in markdown
    assert "currículo" not in markdown.lower()


def test_progress_section_never_claims_no_pending_levels_when_unattempted_levels_exist():
    """Caso central del pedido: 0 niveles pendientes (intentados y no superados) pero SI hay

    niveles sin intentos registrados. La frase debe ser la exacta pedida, sin implicar que el
    alumno ha agotado todo el currículo.
    """
    alumno = _individual_metrics(
        niveles_intentados=8,
        niveles_superados=8,
        niveles_pendientes=0,
        niveles_sin_intentos_registrados=48,
    )
    markdown, _available = render_individual_summary_section(alumno)
    assert "El alumno ha superado todos los niveles que ha intentado." in markdown
    assert "Hay 48 niveles de referencia sin ningún intento registrado" in markdown
    assert "Quedan 0 niveles" not in markdown
    assert "currículo" not in markdown.lower()


def test_progress_section_omits_unattempted_note_when_all_curriculum_levels_attempted():
    alumno = _individual_metrics(
        niveles_intentados=56, niveles_superados=56, niveles_pendientes=0, niveles_sin_intentos_registrados=0
    )
    markdown, _available = render_individual_summary_section(alumno)
    assert "El alumno ha superado todos los niveles que ha intentado." in markdown
    assert "sin ningún intento registrado" not in markdown


def test_qualitative_evidence_alumno_distinguishes_pending_from_unattempted_levels():
    """Alumno sintetico con las tres categorias a la vez: superados, intentados-no-superados

    y sin intentos registrados. Cubre el caso pedido en la revision manual.
    Corrección definitiva: los pendientes se listan COMPLETOS y con su
    identificador exacto (`niveles_pendientes_detalle`), no como una frase
    genérica sin entidad.
    """
    alumno = _individual_metrics(
        niveles_intentados=10,
        niveles_superados=7,
        niveles_pendientes=3,
        niveles_sin_intentos_registrados=5,
        niveles_pendientes_detalle=[
            {"level_name": "conditionals_2", "bloque": "Condicionales", "num_intentos": 1},
            {"level_name": "loops_9", "bloque": "Bucles", "num_intentos": 2},
            {"level_name": "types_4", "bloque": "Tipos de datos", "num_intentos": 1},
        ],
    )
    evidence = build_qualitative_evidence_alumno(alumno)
    assert "- Nivel: conditionals_2" in evidence
    assert "Bloque canónico: Condicionales" in evidence
    assert "Estado: no superado" in evidence
    assert "Hay 5 niveles de referencia sin ningún intento registrado de este alumno" in evidence
    assert "no equivalen a niveles pendientes" in evidence
    assert "currículo" not in evidence.lower()


def test_qualitative_evidence_alumno_does_not_claim_no_pending_levels_when_unattempted_exist():
    alumno = _individual_metrics(
        niveles_intentados=8,
        niveles_superados=8,
        niveles_pendientes=0,
        niveles_sin_intentos_registrados=48,
        niveles_pendientes_detalle=[],
        niveles_a_revisar=[],
    )
    evidence = build_qualitative_evidence_alumno(alumno)
    assert "El alumno ha superado todos los niveles que ha intentado." in evidence
    assert "Hay 48 niveles de referencia sin ningún intento registrado" in evidence
    assert "no equivalen a niveles pendientes" in evidence
    assert "Estado: no superado" not in evidence
    assert "currículo" not in evidence.lower()


def test_qualitative_evidence_alumno_uses_precise_phrase_for_full_success_without_unattempted_levels():
    alumno = _individual_metrics(
        niveles_intentados=56,
        niveles_superados=56,
        niveles_pendientes=0,
        niveles_sin_intentos_registrados=0,
        niveles_pendientes_detalle=[],
        niveles_a_revisar=[],
    )
    evidence = build_qualitative_evidence_alumno(alumno)
    assert "El alumno ha superado todos los niveles que ha intentado." in evidence
    assert "niveles de referencia sin ningún intento registrado" not in evidence


def test_prompts_use_qualitative_evidence_and_strict_instruction():
    """Prompt mínimo, solo candidatos (corrección definitiva, P6, sección 4): ~6 reglas

    generales, sin decenas de prohibiciones específicas; los candidatos van bajo
    "CANDIDATOS:", y toda cifra citada en ellos es, por construcción, una cifra real
    y verificada (viene de `metrics` a través de la selección determinista).
    """
    metrics_clase = dict(GLOBAL_METRICS, recommendation_candidates=[_SAMPLE_GLOBAL_CANDIDATE])
    metrics_alumno = dict(INDIVIDUAL_METRICS, recommendation_candidates=[_SAMPLE_INDIVIDUAL_CANDIDATE])
    prompt_clase = build_prompt_recomendaciones_clase(metrics_clase)
    prompt_alumno = build_prompt_recomendaciones_alumno(metrics_alumno)
    for prompt, metrics in ((prompt_clase, metrics_clase), (prompt_alumno, metrics_alumno)):
        assert "CANDIDATOS:" in prompt
        assert "Cada recomendación debe respetar el" in prompt
        assert "EXACTAMENTE 1 candidato de recomendación ya seleccionado" in prompt
        evidence_block = prompt.split("CANDIDATOS:")[1].split("Formato obligatorio")[0]
        assert contains_disallowed_quantitative_figures(evidence_block, metrics) is False


def test_retry_prompt_includes_rejection_reason_and_differs_from_first_attempt():
    reason = "contiene cifras no verificadas o no permitidas"
    first = build_prompt_recomendaciones_clase(GLOBAL_METRICS)
    retry = build_prompt_recomendaciones_clase(GLOBAL_METRICS, retry_reasons=[reason])
    assert first != retry
    assert reason in retry
    assert "ATENCIÓN" in retry


def test_retry_prompt_lists_every_detected_infraction_not_only_the_first():
    reasons = [
        "contiene cifras no verificadas o no permitidas",
        "se ha atribuido el nivel basic_operators_2 al bloque 'Bucles' (su bloque canónico es 'Operadores')",
        "una recomendación no comienza con un verbo en infinitivo reconocido: «El progreso mejora.»",
    ]
    retry = build_prompt_recomendaciones_clase(GLOBAL_METRICS, retry_reasons=reasons)
    for reason in reasons:
        assert reason in retry


# --- contains_disallowed_quantitative_figures: solo deja pasar cifras verificadas en metrics ---


def test_disallowed_quantitative_figures_detects_percentages_and_decimals():
    assert contains_disallowed_quantitative_figures("El progreso es del 68.09%.", {}) is True
    assert contains_disallowed_quantitative_figures("La mediana es 1.54.", {}) is False  # <=3, exclusion conocida
    assert contains_disallowed_quantitative_figures("Se han contado 42 intentos.", {}) is True


def test_disallowed_quantitative_figures_ignores_list_numbering():
    texto = "1. Revisar el bloque.\n2. Comparar soluciones.\n3. Proponer un reto."
    assert contains_disallowed_quantitative_figures(texto, {}) is False


def test_disallowed_quantitative_figures_ignores_level_identifier_digits():
    texto = "Revisar basic_operators_2, basic_operators_4 y basic_operators_5 con el grupo."
    assert contains_disallowed_quantitative_figures(texto, {}) is False


def test_disallowed_quantitative_figures_accepts_clean_qualitative_text():
    texto = "Revisar el bloque con mayor repetición de intentos y comparar soluciones en clase."
    assert contains_disallowed_quantitative_figures(texto, {}) is False


def test_disallowed_quantitative_figures_accepts_verified_figure_for_its_entity():
    """Una cifra verificada citada para la entidad correcta ya no se rechaza (seccion 10)."""
    texto = "Revisar el bloque Operadores, que registra una tasa de éxito del 70.0%."
    assert contains_disallowed_quantitative_figures(texto, GLOBAL_METRICS) is False


def test_disallowed_quantitative_figures_rejects_figure_not_present_in_metrics():
    texto = "Revisar el bloque Operadores, que registra una tasa de éxito del 12.5%."
    assert contains_disallowed_quantitative_figures(texto, GLOBAL_METRICS) is True


# --- Mapeo canónico nivel -> bloque, y verificación estructural nivel/bloque/evidencia ---
#
# Caso real detectado en revisión manual: las recomendaciones aceptadas de
# Ollama asociaban basic_operators_2/4/5 (bloque real: Operadores) con
# "condicionales y bucles", y presentaban Variables/Tipos de datos (que la
# evidencia lista como bloques de MÁS fluidez) como bloques de "menor
# fluidez". `find_semantic_structure_violations` es una validación
# ESTRUCTURAL (palabras clave y oración), no una comprensión semántica
# completa del texto.


def test_build_level_block_reference_uses_assign_block_as_single_source_of_truth():
    referencia = build_level_block_reference(
        [{"level_name": "basic_operators_2"}, {"level_name": "conditionals_9"}, {"level_name": "tutorials_1"}]
    )
    por_nivel = {r["nivel"]: r["bloque"] for r in referencia}
    assert por_nivel["basic_operators_2"] == "Operadores"
    assert por_nivel["conditionals_9"] == "Condicionales"
    assert por_nivel["tutorials_1"] == "Introducción"


def test_build_level_block_reference_reuses_precomputed_bloque_when_present():
    """Si el item ya trae "bloque" (calculado por el pipeline), se usa tal cual,

    sin volver a derivarlo: una unica fuente de verdad, sin duplicar la logica.
    """
    referencia = build_level_block_reference([{"level_name": "loops_3", "bloque": "Bucles"}])
    assert referencia[0]["bloque"] == "Bucles"


_METRICS_WITH_BASIC_OPERATORS_2 = dict(
    GLOBAL_METRICS,
    niveles_dificiles=[
        {"level_name": "basic_operators_2", "bloque": "Operadores", "intentos_mediana": 3.0, "tasa_exito_pct": 90.0}
    ],
)


def test_semantic_structure_violation_rejects_basic_operators_associated_with_loops():
    texto = (
        "1. Revisar basic_operators_2 para analizar la comprensión de los conceptos de bucles."
    )
    incidencias = find_semantic_structure_violations(texto, _METRICS_WITH_BASIC_OPERATORS_2)
    assert any(
        i["motivo"] == "nivel_bloque_incorrecto" and "basic_operators_2" in i["detalle"] and "Bucles" in i["detalle"]
        for i in incidencias
    )
    assert any("Operadores" in i["detalle"] for i in incidencias if i["motivo"] == "nivel_bloque_incorrecto")


def test_semantic_structure_violation_rejects_basic_operators_associated_with_conditionals():
    texto = "1. Trabajar basic_operators_5 y consolidar los condicionales relacionados."
    incidencias = find_semantic_structure_violations(texto, GLOBAL_METRICS)
    assert any(
        i["motivo"] == "nivel_bloque_incorrecto" and "basic_operators_5" in i["detalle"] and "Condicionales" in i["detalle"]
        for i in incidencias
    )


def test_semantic_structure_violation_accepts_basic_operators_associated_with_its_own_block():
    texto = "1. Revisar basic_operators_2 (bloque Operadores) con el grupo."
    assert find_semantic_structure_violations(texto, _METRICS_WITH_BASIC_OPERATORS_2) == []


def test_semantic_structure_violation_rejects_block_not_present_in_evidence():
    metrics_sin_funciones = dict(GLOBAL_METRICS, bloques_dificiles=[], bloques_faciles=[], bloques_peor_calidad=[])
    texto = "1. Trabajar el bloque Funciones con el grupo."
    incidencias = find_semantic_structure_violations(texto, metrics_sin_funciones)
    assert any(i["motivo"] == "bloque_no_evidenciado" for i in incidencias)


def test_semantic_structure_violation_rejects_level_not_present_in_evidence():
    texto = "1. Revisar basic_operators_9 con el grupo prioritario."
    incidencias = find_semantic_structure_violations(texto, GLOBAL_METRICS)
    assert any(i["motivo"] == "nivel_no_evidenciado" and "basic_operators_9" in i["detalle"] for i in incidencias)


def test_semantic_structure_violation_rejects_student_not_present_in_evidence():
    metrics = dict(
        GLOBAL_METRICS,
        senal_apoyo_ponderada=[{"student_id": "a1"}, {"student_id": "zzzz"}],
        alumnos_apoyo=[{"student_id": "a1"}],
    )
    texto = "1. Pedir a zzzz que verbalice su estrategia de resolución."
    incidencias = find_semantic_structure_violations(texto, metrics)
    assert any(i["motivo"] == "alumno_no_evidenciado" and "zzzz" in i["detalle"] for i in incidencias)


def test_semantic_structure_violation_rejects_block_called_nivel():
    texto = "1. Revisar el nivel Condicionales con el grupo."
    incidencias = find_semantic_structure_violations(texto, GLOBAL_METRICS)
    assert any(i["motivo"] == "bloque_llamado_nivel" for i in incidencias)


def test_semantic_structure_violation_rejects_level_called_bloque():
    texto = "1. Revisar el bloque basic_operators_2 con el grupo."
    incidencias = find_semantic_structure_violations(texto, _METRICS_WITH_BASIC_OPERATORS_2)
    assert any(i["motivo"] == "nivel_llamado_bloque" for i in incidencias)


def test_semantic_structure_violation_rejects_forbidden_expressions():
    for texto in (
        "1. Crear un ejercicio más complejo para el grupo.",
        "1. Mejorar la optimización de las soluciones.",
        "1. Trabajar para identificar patrones en las respuestas.",
    ):
        incidencias = find_semantic_structure_violations(texto, GLOBAL_METRICS)
        assert any(i["motivo"] == "expresion_prohibida" for i in incidencias), texto


def test_semantic_structure_violation_rejects_invented_causal_claim():
    texto = "1. Revisar qué le hace repetir intentos en ciertos niveles."
    incidencias = find_semantic_structure_violations(texto, GLOBAL_METRICS)
    assert any(i["motivo"] == "afirmacion_causal" for i in incidencias)


def test_semantic_structure_violation_does_not_reject_justification_grounded_in_evidence_motivo():
    """Un conector como "porque" que reutiliza el motivo YA evidenciado no debe rechazarse:

    solo se bloquean los conectores que implican un mecanismo o causa inventados
    (ver `_CAUSAL_CLAIM_PHRASES`), no cualquier justificación de la accion propuesta.
    """
    texto = "1. Revisar el bloque Operadores porque presenta mayor repetición de intentos."
    incidencias = find_semantic_structure_violations(texto, GLOBAL_METRICS)
    assert not any(i["motivo"] == "afirmacion_causal" for i in incidencias)


def test_semantic_structure_violation_rejects_invented_low_fluency_category():
    texto = "1. Trabajar la calidad del código en los niveles resueltos con menor fluidez, como Variables."
    incidencias = find_semantic_structure_violations(texto, GLOBAL_METRICS)
    assert any(i["motivo"] == "fluidez_inventada" for i in incidencias)


def test_semantic_structure_violation_accepts_clean_generic_review_text():
    texto = "1. Revisar en clase basic_operators_2 (bloque Operadores) y comparar estrategias."
    assert find_semantic_structure_violations(texto, _METRICS_WITH_BASIC_OPERATORS_2) == []


def test_qualitative_evidence_clase_attaches_correct_block_to_each_level():
    """`build_qualitative_evidence_clase` es evidencia INTERNA de auditoría

    (`EvidenceFact`, sección "Clasificación:"/"Motivo:" por diseño, ver
    `_render_fact`), no el texto final que redacta Ollama: la comprobación
    "sin etiquetas técnicas" (P6, sección 3) solo aplica a ESE texto final,
    así que aquí se ignora ese motivo concreto y se comprueba el resto
    (fidelidad de bloque/nivel, que es lo que prueba este test).
    """
    evidence = build_qualitative_evidence_clase(_METRICS_WITH_BASIC_OPERATORS_2)
    assert "Nivel: basic_operators_2" in evidence
    assert "Bloque canónico: Operadores" in evidence
    incidencias = find_semantic_structure_violations(evidence, _METRICS_WITH_BASIC_OPERATORS_2)
    assert [i for i in incidencias if i["motivo"] != "etiqueta_tecnica_en_texto"] == []


# --- Validación lingüística mínima (formato, no corrección automática) ---


def test_linguistic_violation_rejects_recommendation_not_starting_with_infinitive():
    texto = "1. El alumno debería revisar el nivel señalado. 2. Comparar estrategias con el grupo. 3. Pedir verbalización al alumno."
    incidencias = find_linguistic_violations(texto)
    assert any(i["motivo"] == "no_infinitivo" for i in incidencias)


def test_linguistic_violation_rejects_incomplete_sentence():
    texto = "1. Revisar.\n2. Comparar estrategias con el grupo tras la sesión.\n3. Pedir verbalización al alumno."
    incidencias = find_linguistic_violations(texto)
    assert any(i["motivo"] == "oracion_incompleta" for i in incidencias)


def test_linguistic_violation_rejects_count_outside_three_to_five_range():
    texto = "1. Revisar las estrategias empleadas en clase.\n2. Comparar soluciones entre compañeros."
    incidencias = find_linguistic_violations(texto)
    assert any(i["motivo"] == "conteo_fuera_de_rango" for i in incidencias)


def test_linguistic_violation_rejects_known_grammar_errors():
    for texto, error in (
        ("1. Trabajos calidad de código con el grupo.\n2. Revisar estrategias.\n3. Pedir verbalización.", "trabajos calidad"),
        ("1. Trabajarte calidad de código con el grupo.\n2. Revisar estrategias.\n3. Pedir verbalización.", "trabajarte calidad"),
        ("1. Revisar detrás las estructuras usadas.\n2. Revisar estrategias.\n3. Pedir verbalización.", "detrás las estructuras"),
    ):
        incidencias = find_linguistic_violations(texto)
        assert any(i["motivo"] == "error_redaccion_conocido" and error in i["detalle"] for i in incidencias), texto


def test_linguistic_violation_accepts_well_formed_recommendations():
    texto = (
        "1. Revisar con el grupo las estrategias empleadas en los niveles trabajados recientemente.\n"
        "2. Pedir a los alumnos que verbalicen la estrategia seguida al resolver los ejercicios.\n"
        "3. Comparar las soluciones entre compañeros para consolidar buenas prácticas."
    )
    assert find_linguistic_violations(texto) == []


# --- Senal de apoyo individual ---


def test_individual_support_section_hides_score_and_threshold_from_teacher_view():
    """Revision manual del localhost (seccion 5): la vista docente ya no muestra la

    puntuación continua ni el umbral operativo (quedan en el informe técnico,
    `metrics['senal_apoyo_score']`); el título visible cambia a "Orientación
    para la revisión docente" y el cuerpo usa lenguaje natural.
    """
    markdown, available = render_individual_support_section(INDIVIDUAL_METRICS_NEAR_THRESHOLD)
    assert available is True
    assert "## Orientación para la revisión docente" in markdown
    assert "0.53" not in markdown
    assert "umbral" not in markdown.lower()
    assert "Se recomienda revisar este caso con mayor atención." in markdown


def test_individual_support_section_not_prioritized_uses_exact_phrase():
    metrics = dict(INDIVIDUAL_METRICS, senal_apoyo=False)
    markdown, available = render_individual_support_section(metrics)
    assert available is True
    assert "Sin prioridad destacada en esta ejecución." in markdown
    assert "umbral" not in markdown.lower()


# --- Calidad de soluciones: sin "pasos tipicos" en la comparacion entre bloques ---


def test_global_quality_section_does_not_mention_steps_across_blocks():
    """Revision manual del localhost: los pasos registrados no tienen un valor

    minimo/optimo documentado fuera de las trazas, asi que no deben
    presentarse como parte de la comparacion de calidad entre bloques
    (solo estrellas medias y % de soluciones con 3 estrellas).
    """
    markdown, available = render_global_quality_section(GLOBAL_METRICS)
    assert available is True
    assert "pasos" not in markdown.lower()
    assert "estrellas medias" in markdown
    assert "% con 3 estrellas" in markdown


# --- Secciones individuales: sesiones, comparacion descriptiva, niveles a revisar ---


def test_individual_sessions_section_present_with_real_data():
    markdown, available = render_individual_sessions_section(INDIVIDUAL_METRICS)
    assert available is True
    assert "## Sesiones registradas" in markdown


def test_individual_sessions_section_omitted_when_none_detected():
    markdown, available = render_individual_sessions_section(INDIVIDUAL_METRICS_NO_SESSIONS)
    assert available is False
    assert markdown == ""


def test_individual_comparison_section_is_a_table_with_deterministic_reading_sentence():
    """Revision manual del localhost (seccion 13): tabla Indicador/Alumno/Clase/Comparación

    en vez de solo listar las medias de la clase en prosa, más una frase de lectura
    determinista que usa siempre el mismo criterio (`_compare_to_class_label`).
    INDIVIDUAL_METRICS: 83.3% vs 70.0% y 70.0% vs 55.0% superan la tolerancia de 5 puntos
    (ligeramente superior); 2.0 vs 1.9 intentos por nivel está dentro de la tolerancia de
    0.2 (similar).
    """
    markdown, available = render_individual_comparison_section(INDIVIDUAL_METRICS)
    assert available is True
    assert "## Comparación descriptiva con la clase" in markdown
    assert "esfuerzo" not in markdown.lower()
    assert "| Indicador | Alumno | Clase | Comparación |" in markdown
    assert "| Niveles superados | 83,3% | 70% | Ligeramente superior |" in markdown
    assert "| Superados al primer intento | 70% | 55% | Ligeramente superior |" in markdown
    assert "| Intentos por nivel | 2 | 1,9 | Similar |" in markdown
    assert (
        "El alumno presenta un progreso ligeramente superior al de la clase, una fluidez al "
        "primer intento ligeramente superior a la de la clase y un número de intentos por "
        "nivel similar al promedio del grupo." in markdown
    )


def test_compare_to_class_label_is_centralized_and_magnitude_only():
    from src.xapi_report import _compare_to_class_label

    assert _compare_to_class_label(70.0, 68.0, 5.0) == "similar"
    assert _compare_to_class_label(80.0, 60.0, 5.0) == "ligeramente superior"
    assert _compare_to_class_label(1.5, 2.0, 0.2) == "ligeramente inferior"


def test_individual_levels_to_review_section_uses_evidence_based_selection():
    """Fase 6: el título es fijo ("Niveles para revisar") y el contenido

    viene de `metrics["niveles_para_revisar"]` (selección por evidencias),
    no del ranking "niveles_a_revisar" por número de intentos (ese sigue
    existiendo, sin tocar, para el sistema de recomendaciones)."""
    markdown, available = render_individual_levels_to_review_section(INDIVIDUAL_METRICS)
    assert available is True
    assert "## Niveles para revisar" in markdown
    assert "Un pequeño giro" in markdown
    assert "Bucles" in markdown


def test_individual_levels_to_review_section_when_really_empty():
    markdown, available = render_individual_levels_to_review_section(INDIVIDUAL_METRICS_NO_LEVELS_PARA_REVISAR)
    assert available is False
    assert "## Niveles para revisar" in markdown


def test_individual_summary_section_present():
    markdown, available = render_individual_summary_section(INDIVIDUAL_METRICS)
    assert available is True
    assert "## Resumen del recorrido" in markdown


# --- Verificacion numerica: success solo con 100%, warning si falta alguna cifra ---


_SIX_OF_SEVEN_METRICS = {"a": 11.5, "b": 12.5, "c": 13.5, "d": 14.5, "e": 15.5, "f": 16.5}
_SIX_OF_SEVEN_TEXT = "Las cifras son 11.5, 12.5, 13.5, 14.5, 15.5, 16.5 y 5.0."


def test_fidelity_check_flags_not_all_verified_with_six_of_seven():
    """Caso del pedido: 7 cifras detectadas, 6 verificadas (85.7%), 5.0 sin correspondencia."""
    result = check_llm_report_fidelity(_SIX_OF_SEVEN_TEXT, _SIX_OF_SEVEN_METRICS)
    assert result["numeros_detectados"] == 7
    assert result["numeros_verificados"] == 6
    assert result["pct_verificado"] == 85.7
    assert result["todas_verificadas"] is False
    assert result["numeros_no_verificados"] == [5.0]


def test_fidelity_status_label_is_success_only_with_full_verification():
    metrics = {"a": 1.0, "b": 2.0}
    texto_completo = "El valor es 1.0 y tambien 2.0."
    fidelity_completo = check_llm_report_fidelity(texto_completo, metrics)
    assert fidelity_completo["todas_verificadas"] is True
    assert fidelity_status_label(fidelity_completo, used_fallback=False) == "Cifras verificadas"


def test_fidelity_status_label_is_warning_when_any_number_unverified():
    metrics = {"a": 1.0, "b": 2.0}
    texto_parcial = "El valor es 1.0 y tambien 999.0."
    fidelity_parcial = check_llm_report_fidelity(texto_parcial, metrics)
    assert fidelity_parcial["todas_verificadas"] is False
    assert fidelity_status_label(fidelity_parcial, used_fallback=False) == "Alguna cifra requiere revisión"


def test_fidelity_status_label_is_fallback_when_used_fallback_true():
    assert fidelity_status_label(None, used_fallback=True) == "Se ha utilizado una recomendación de respaldo"


def test_render_fidelity_summary_message_matches_expected_wording_for_six_of_seven():
    fidelity = check_llm_report_fidelity(_SIX_OF_SEVEN_TEXT, _SIX_OF_SEVEN_METRICS)
    message = render_fidelity_summary_message(fidelity)
    assert "Se han verificado 6 de las 7 cifras detectadas" in message
    assert "5.0" in message
    assert "no presenta una correspondencia clara" in message
    assert "requiere revisión" in message


def test_deterministic_metrics_recommendations_never_flagged_as_ungrounded():
    """Las recomendaciones deterministas (fallback) usan solo cifras reales de las metricas."""
    recomendaciones = render_specific_global_recommendations_markdown(GLOBAL_METRICS)
    fidelity = check_llm_report_fidelity(recomendaciones, GLOBAL_METRICS)
    assert fidelity["numeros_no_verificados"] == []


# --- Conjunto de datos dinamico: nada fijado en "8 alumnos" ---


def test_global_report_num_alumnos_is_dynamic_not_hardcoded():
    for n in (3, 8, 25):
        metrics = _global_metrics(num_alumnos=n)
        markdown = render_deterministic_markdown(metrics)
        assert f"grupo analizado incluye {n} alumnos" in markdown


def test_individual_report_nota_metodologica_uses_dynamic_class_size():
    for n in (4, 8, 30):
        metrics = _individual_metrics(num_alumnos=n)
        markdown = render_deterministic_individual_markdown(metrics)
        assert f"corresponden a los {n} alumnos" in markdown


def test_global_report_sections_are_present_regardless_of_student_count():
    for _, render in GLOBAL_REPORT_SECTIONS:
        for n in (3, 8, 40):
            section_markdown, _available = render(_global_metrics(num_alumnos=n))
            assert section_markdown
