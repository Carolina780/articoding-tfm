"""Tests de la corrección definitiva de candidatos de recomendación (P6).

Cubren los 7 problemas confirmados en la revisión de las salidas literales de
Ollama (verbos en infinitivo rechazados por error, comparaciones incorrectas
tipo "1,61 es alta repetición" cuando la referencia es 1,65, generalizaciones
sin respaldo tipo "otros niveles similares", causas inventadas con 1 solo
intento, intervención sobre un bloque entero cuando la evidencia es de un
nivel, evidencia global excesiva, y fallback con errores de formato) y los 22
escenarios de aceptación pedidos en la revisión manual: selección
determinista de candidatos (`RecommendationCandidate`), límites máximos,
correspondencia 1:1 candidato-recomendación, comparaciones ya clasificadas, y
adaptación dinámica sin identificadores hardcodeados.
"""

from __future__ import annotations

import inspect
from typing import Any

import pandas as pd

from src.xapi_report import (
    _COMPARISON_TOLERANCE_INTENTOS,
    _candidate_dedupe_key,
    _canonical_block_rank,
    _deduplicate_candidates,
    _INDIVIDUAL_FALLBACK_ACTION_FAMILIES,
    _looks_like_infinitive,
    _render_candidate_fallback_sentence,
    classify_comparison_to_reference,
    find_linguistic_violations,
    find_semantic_structure_violations,
    qualitative_support_reasons,
    render_candidate,
    render_candidate_evidence,
    render_individual_recommendations_markdown,
    render_specific_global_recommendations_markdown,
    RecommendationCandidate,
    select_global_recommendation_candidates,
    select_individual_recommendation_candidates,
)


def _make_candidate(
    entidad: str = "basic_operators_1",
    alcance: str = "nivel",
    bloque: str | None = "Operadores",
    alumno: str | None = None,
    acciones: tuple[str, ...] = ("resolver el nivel en clase paso a paso",),
    finalidad: str = "comprobar si el grupo reduce el número de intentos",
    inferencias_prohibidas: tuple[str, ...] = ("afirmar que se conoce la causa",),
) -> RecommendationCandidate:
    return RecommendationCandidate(
        candidate_id=f"{alcance}:{entidad}",
        alcance=alcance,
        entidad=entidad,
        identificador_tecnico=entidad if alcance == "nivel" else None,
        estado=None,
        evidencia_principal="mediana de 3 intentos entre los alumnos que lo intentaron",
        referencia_comparacion="mediana del grupo: 1,5 intentos",
        motivo_seleccion="repetición de intentos por encima de la referencia del grupo",
        clasificacion="revisión prioritaria",
        acciones_permitidas=acciones,
        finalidad_observable=finalidad,
        inferencias_prohibidas=inferencias_prohibidas,
        valor_numerico=3.0,
        bloque=bloque,
        alumno=alumno,
    )


# --- 1-2: Verbos en infinitivo (problema confirmado #1) ---


def test_looks_like_infinitive_accepts_proporcionar():
    assert _looks_like_infinitive("proporcionar") is True


def test_looks_like_infinitive_accepts_reflexionar():
    assert _looks_like_infinitive("reflexionar") is True


def test_looks_like_infinitive_still_rejects_imperative_forms():
    for palabra in ("considera", "utiliza", "analiza", "revisa"):
        assert _looks_like_infinitive(palabra) is False, palabra


# --- 3-4: Comparación determinista (problema confirmado #2) ---


def test_classify_comparison_1_61_vs_1_65_is_similar_not_high_repetition():
    """El caso real de alu_a: 1,61 intentos frente a una referencia de 1,65

    debe clasificarse "similar a la referencia", nunca como alta repetición.
    """
    assert (
        classify_comparison_to_reference(1.61, 1.65, _COMPARISON_TOLERANCE_INTENTOS)
        == "similar a la referencia"
    )


def test_classify_comparison_clearly_above_tolerance_is_above_reference():
    assert (
        classify_comparison_to_reference(3.0, 1.5, _COMPARISON_TOLERANCE_INTENTOS)
        == "por encima de la referencia"
    )


# --- 5: Ningún candidato de intervención nace de una comparación "similar" ---


def test_individual_candidate_not_generated_when_block_quality_is_similar_to_reference():
    metrics = {
        "student_id": "zzzz",
        "niveles_pendientes_detalle": [],
        "niveles_a_revisar": [],
        "media_estrellas": 2.9,
        "bloque_peor_calidad": [
            {"bloque": "Tipos de datos", "estrellas_media_bloque": 2.85, "niveles_con_estrellas": 5}
        ],
    }
    assert select_individual_recommendation_candidates(metrics) == []


def test_global_candidates_never_select_a_block_just_for_low_ranking_when_all_close_to_reference():
    """Ni Introducción ni Tipos de datos deben proponerse como objetivo de

    intervención solo por ocupar una posición baja en el ranking: si todos
    los resultados están dentro de la tolerancia de la referencia, ninguno
    se selecciona por ese criterio (nunca una regla fija con esos nombres).
    """
    metrics = {
        "intentos_por_nivel_mediana": 1.5,
        "media_estrellas": 2.9,
        "niveles_dificiles": [],
        "senal_apoyo_ponderada": [],
    }
    resumen_bloque = pd.DataFrame(
        [
            {"bloque": "Introducción", "intentos_mediana": 1.4},
            {"bloque": "Tipos de datos", "intentos_mediana": 1.55},
        ]
    )
    quality_by_block = pd.DataFrame(
        [
            {"bloque": "Introducción", "estrellas_media_bloque": 2.95, "niveles_con_estrellas": 5},
            {"bloque": "Tipos de datos", "estrellas_media_bloque": 2.88, "niveles_con_estrellas": 5},
        ]
    )
    candidates = select_global_recommendation_candidates(metrics, resumen_bloque, quality_by_block, per_level=None)
    assert candidates == []


# --- 6: Un nivel pendiente prioriza sobre una fortaleza de bloque ---


def test_pending_level_candidate_takes_priority_over_block_quality_candidate():
    metrics = {
        "student_id": "aaaa",
        "niveles_pendientes_detalle": [{"level_name": "types_6", "bloque": "Tipos de datos", "num_intentos": 1}],
        "niveles_a_revisar": [],
        "media_estrellas": 2.0,
        "bloque_peor_calidad": [
            {"bloque": "Tipos de datos", "estrellas_media_bloque": 1.0, "niveles_con_estrellas": 5}
        ],
    }
    candidates = select_individual_recommendation_candidates(metrics, max_candidates=1)
    assert len(candidates) == 1
    assert candidates[0].alcance == "nivel"
    assert candidates[0].entidad == "types_6"


# --- 7: Con 1 intento no se pueden inferir causas ---


def test_pending_level_with_single_attempt_forbids_inferring_causes():
    metrics = {
        "student_id": "alu_b",
        "niveles_pendientes_detalle": [{"level_name": "types_6", "bloque": "Tipos de datos", "num_intentos": 1}],
        "niveles_a_revisar": [],
    }
    candidates = select_individual_recommendation_candidates(metrics)
    assert len(candidates) == 1
    assert any("causa" in inferencia for inferencia in candidates[0].inferencias_prohibidas)


# --- 8: Rechazo de "identificar las causas" sin evidencia causal ---


def test_semantic_violation_rejects_unsupported_cause_phrase():
    texto = "1. Identificar las causas del bloqueo del alumno en el nivel señalado."
    incidencias = find_semantic_structure_violations(texto, {})
    assert any(i["motivo"] == "causa_no_evidenciada" for i in incidencias)


# --- 9: Rechazo de "otros niveles similares" sin listarlos ---


def test_semantic_violation_rejects_ungrounded_similarity_phrase():
    texto = "1. Revisar el nivel basic_operators_2 y otros niveles similares con el grupo."
    incidencias = find_semantic_structure_violations(texto, {})
    assert any(i["motivo"] == "generalizacion_no_listada" for i in incidencias)


# --- 10: Rechazo de intervención sobre todo un bloque cuando la evidencia es de un nivel ---


def test_semantic_violation_rejects_whole_block_intervention_from_level_only_candidate():
    candidate = _make_candidate(entidad="types_6", bloque="Tipos de datos", alumno="alu_b")
    metrics = {"recommendation_candidates": [candidate], "niveles_superados": 5}
    texto = "1. Reforzar todo el bloque Tipos de datos con el alumno alu_b para asegurar el aprendizaje."
    incidencias = find_semantic_structure_violations(texto, metrics)
    assert any(i["motivo"] == "intervencion_bloque_no_evidenciada" for i in incidencias)


# --- 11-12: Máximos de candidatos ---


def _global_metrics_with_many_candidates() -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    metrics = {
        "intentos_por_nivel_mediana": 1.0,
        "media_estrellas": 2.0,
        "niveles_dificiles": [
            {"level_name": "lvl_a", "bloque": "Bucles", "intentos_mediana": 5.0, "tasa_exito_pct": 50.0}
        ],
        "senal_apoyo_ponderada": [
            {
                "student_id": "al_1",
                "senal_apoyo": True,
                "bajo_progreso": True,
                "muchos_intentos": False,
                "baja_fluidez": False,
                "niveles_pendientes": 1,
            }
        ],
    }
    resumen_bloque = pd.DataFrame(
        [{"bloque": "Bucles", "intentos_mediana": 5.0}, {"bloque": "Condicionales", "intentos_mediana": 4.0}]
    )
    quality_by_block = pd.DataFrame(columns=["bloque", "estrellas_media_bloque", "niveles_con_estrellas"])
    return metrics, resumen_bloque, quality_by_block


def test_select_global_recommendation_candidates_never_exceeds_max_candidates():
    metrics, resumen_bloque, quality_by_block = _global_metrics_with_many_candidates()
    candidates = select_global_recommendation_candidates(
        metrics, resumen_bloque, quality_by_block, per_level=None, max_candidates=2
    )
    assert len(candidates) <= 2
    candidates_default = select_global_recommendation_candidates(
        metrics, resumen_bloque, quality_by_block, per_level=None
    )
    assert len(candidates_default) <= 4


def test_select_individual_recommendation_candidates_never_exceeds_max_candidates():
    metrics = {
        "student_id": "zzzz",
        "niveles_pendientes_detalle": [
            {"level_name": f"lvl_{i}", "bloque": "Bloque", "num_intentos": 2} for i in range(5)
        ],
        "niveles_a_revisar": [],
    }
    candidates = select_individual_recommendation_candidates(metrics, max_candidates=3)
    assert len(candidates) == 3
    candidates_capped_lower = select_individual_recommendation_candidates(metrics, max_candidates=1)
    assert len(candidates_capped_lower) == 1


# --- 13-14: Una recomendación por candidato, sin duplicados ---


def test_linguistic_violation_flags_count_mismatch_with_expected_candidates():
    texto = (
        "1. Revisar el nivel basic_operators_1 paso a paso con el grupo.\n"
        "2. Proponer una actividad de repaso adicional para el grupo completo."
    )
    incidencias = find_linguistic_violations(texto, expected_count=1)
    assert any(i["motivo"] == "conteo_no_coincide_con_candidatos" for i in incidencias)


def test_linguistic_violation_accepts_exact_candidate_count():
    texto = "1. Revisar el nivel basic_operators_1 paso a paso con el grupo, comparando dos soluciones."
    incidencias = find_linguistic_violations(texto, expected_count=1)
    assert not any(i["motivo"] == "conteo_no_coincide_con_candidatos" for i in incidencias)


def test_semantic_violation_rejects_duplicate_candidate_recommendation():
    candidate = _make_candidate()
    metrics = {"recommendation_candidates": [candidate]}
    texto = (
        "1. Revisar el nivel basic_operators_1 en clase paso a paso.\n"
        "2. Comparar de nuevo el nivel basic_operators_1 con otro ejemplo guiado."
    )
    incidencias = find_semantic_structure_violations(texto, metrics)
    assert any(i["motivo"] == "candidato_duplicado" for i in incidencias)


def test_semantic_violation_rejects_candidate_missing_from_recommendations():
    candidate = _make_candidate(entidad="basic_operators_1")
    other_candidate = _make_candidate(entidad="basic_operators_2")
    metrics = {"recommendation_candidates": [candidate, other_candidate]}
    texto = "1. Revisar el nivel basic_operators_1 en clase paso a paso."
    incidencias = find_semantic_structure_violations(texto, metrics)
    assert any(
        i["motivo"] == "candidato_sin_recomendacion" and "basic_operators_2" in i["detalle"] for i in incidencias
    )


# --- 15-16: Respaldo determinista reconstruido a partir de candidatos ---
#
# Nota (fase 8): los tests que comprobaban que `render_individual_recommendations_markdown`/
# `render_specific_global_recommendations_markdown` reconstruían el
# respaldo EXACTAMENTE a partir de `metrics["recommendation_candidates"]`
# se retiraron: esa función ahora usa `metrics["teacher_recommendations"]`
# (fase 8, `src/teacher_recommendations.py`), no vuelve a leer
# `recommendation_candidates` en absoluto. `recommendation_candidates`
# sigue calculándose sin cambios (`select_individual_recommendation_candidates`/
# `select_global_recommendation_candidates`, tests de este archivo) y sigue
# alimentando el prompt de Ollama (`build_prompt_recomendaciones_alumno`/
# `_clase`, sin tocar); ver `tests/test_teacher_recommendations.py` para el
# comportamiento nuevo.


def test_individual_fallback_has_no_own_heading_to_avoid_duplicate_section_when_embedded():
    """Bug real detectado en la validación en vivo (P6): `render_deterministic_individual_markdown`

    ya añade su propio encabezado "## Recomendaciones" antes de insertar este
    resultado; si esta función también lo añadiera, el informe final tenía
    DOS encabezados seguidos y el primero (vacío) hacía que cualquier
    extracción de la sección por encabezado se quedara sin las filas reales.
    """
    candidates = [_make_candidate(entidad="lvl_a", bloque="Bucles", alumno="alumno_1")]
    metrics = {"student_id": "alumno_1", "recommendation_candidates": candidates}
    markdown = render_individual_recommendations_markdown(metrics)
    assert "## Recomendaciones" not in markdown


def test_individual_teacher_recommendations_embedded_in_full_report_shows_the_recommendation_rows():
    """Fase 8: la sección "## Recomendaciones" del informe determinista

    ensamblado usa `metrics["teacher_recommendations"]`, no
    `recommendation_candidates` (que sigue presente pero ya no alimenta
    esta sección; se conserva aquí para comprobar que no interfiere)."""
    from src.teacher_recommendations import RECOMMENDATION_COLUMNS

    candidates = [_make_candidate(entidad="lvl_a", bloque="Bucles", alumno="alumno_1")]
    teacher_recommendations = [
        {col: None for col in RECOMMENDATION_COLUMNS}
        | {
            "recommendation_id": "individual_alumno_1_lvl_a_review_repeated_solution_0",
            "scope": "individual",
            "student_id": "alumno_1",
            "level_id": "lvl_a",
            "recommendation_type": "review_repeated_solution",
            "priority": "high",
            "observed_basis": "Se registraron dos soluciones consecutivas iguales antes de superar lvl_a.",
            "suggested_action": "Pedir al alumno que explique la estrategia seguida en lvl_a.",
            "teacher_facing_text": (
                "Se registraron dos soluciones consecutivas iguales antes de superar lvl_a. Pedir al "
                "alumno que explique la estrategia seguida en lvl_a."
            ),
            "source_evidence_ids": [],
            "source_fields": ["niveles_para_revisar"],
            "evidence_status": "partially_available",
            "limitations": [],
        }
    ]
    metrics = {
        "student_id": "alumno_1",
        "recommendation_candidates": candidates,
        "teacher_recommendations": teacher_recommendations,
        "num_alumnos": 10,
        "niveles_intentados": 5,
        "niveles_superados": 4,
        "niveles_pendientes": 1,
        "niveles_sin_intentos_registrados": 0,
        "pct_superados": 80.0,
        "niveles_superados_a_la_primera": 3,
        "pct_superados_a_la_primera": 60.0,
        "intentos_totales": 8,
        "intentos_por_nivel": 1.6,
        "duracion_mediana_min": None,
        "intentos_incompletos": 0,
        "sesiones_detectadas": 0,
        "mejora_intentos": None,
        "mejora_estrellas": None,
        "perfil_aprendizaje": "progreso constante",
        "clustering": None,
        "media_clase_pct_superados": 75.0,
        "media_clase_intentos_por_nivel": 1.5,
        "media_clase_pct_a_la_primera": 55.0,
        "niveles_completados": 4,
        "media_estrellas": 2.5,
        "pct_3_estrellas": 60.0,
        "mediana_pasos": 6,
        "soluciones_con_calidad": 4,
        "bloque_mejor_calidad": [],
        "bloque_peor_calidad": [],
        "niveles_a_revisar": [],
        "niveles_pendientes_detalle": [],
        "senal_apoyo_score": None,
        "senal_apoyo": False,
        "senal_apoyo_motivo": None,
        "senal_apoyo_cerca_umbral": False,
        "senal_apoyo_bajo_progreso": False,
        "senal_apoyo_muchos_intentos": False,
        "senal_apoyo_baja_fluidez": False,
    }
    from src.xapi_report import render_deterministic_individual_markdown

    markdown = render_deterministic_individual_markdown(metrics)
    assert markdown.count("## Recomendaciones") == 1
    start = markdown.index("## Recomendaciones")
    end = markdown.find("\n## ", start + 1)
    seccion = markdown[start : end if end != -1 else None]
    assert "1. " in seccion
    assert "lvl_a" in seccion


# --- 17-18: Singular/plural correcto, sin "1 niveles pendientes" ---


def test_qualitative_support_reasons_uses_correct_singular_for_one_pending_level():
    reasons = qualitative_support_reasons(
        {"niveles_pendientes": 1, "bajo_progreso": False, "muchos_intentos": False, "baja_fluidez": False}
    )
    assert "1 nivel intentado sin superar" in reasons
    assert not any("1 niveles" in reason for reason in reasons)


def test_qualitative_support_reasons_uses_correct_plural_for_multiple_pending_levels():
    reasons = qualitative_support_reasons(
        {"niveles_pendientes": 2, "bajo_progreso": False, "muchos_intentos": False, "baja_fluidez": False}
    )
    assert "2 niveles intentados sin superar" in reasons


# --- 19: Formato decimal español ---


def test_global_candidate_reference_uses_spanish_decimal_separator():
    metrics = {
        "intentos_por_nivel_mediana": 1.5,
        "media_estrellas": 2.9,
        "niveles_dificiles": [
            {"level_name": "lvl_x", "bloque": "Bucles", "intentos_mediana": 3.0, "tasa_exito_pct": 90.0}
        ],
        "senal_apoyo_ponderada": [],
    }
    resumen_bloque = pd.DataFrame(columns=["bloque", "intentos_mediana"])
    quality_by_block = pd.DataFrame(columns=["bloque", "estrellas_media_bloque", "niveles_con_estrellas"])
    candidates = select_global_recommendation_candidates(metrics, resumen_bloque, quality_by_block, per_level=None)
    assert len(candidates) == 1
    assert "1,5" in candidates[0].referencia_comparacion
    assert "1.5" not in candidates[0].referencia_comparacion


# --- 20-21: Acción concreta y finalidad observable obligatorias ---


def test_candidate_fallback_sentence_includes_a_concrete_action_and_observable_purpose():
    """Redacción natural (P6, sección 5): sin etiquetas "Finalidad:"/"Acción:",

    pero la acción y la finalidad del candidato deben seguir apareciendo,
    integradas en la frase.
    """
    candidate = _make_candidate(
        acciones=("pedir al alumno que explique el procedimiento seguido",),
        finalidad="observar hasta qué paso puede avanzar sin ayuda",
    )
    sentence = _render_candidate_fallback_sentence(candidate)
    assert "Finalidad:" not in sentence
    assert "Acción:" not in sentence
    assert "explique el procedimiento seguido" in sentence
    assert "observar hasta qué paso puede avanzar sin ayuda" in sentence


def test_all_generated_candidates_include_concrete_actions_and_observable_purpose():
    metrics, resumen_bloque, quality_by_block = _global_metrics_with_many_candidates()
    candidates = select_global_recommendation_candidates(metrics, resumen_bloque, quality_by_block, per_level=None)
    assert candidates
    for candidate in candidates:
        assert candidate.acciones_permitidas
        assert candidate.finalidad_observable


# --- 22: Adaptación dinámica a alumnos/niveles/intentos nuevos ---


def test_select_individual_recommendation_candidates_adapts_to_arbitrary_new_student_and_level_ids():
    metrics = {
        "student_id": "new_student_zz9",
        "niveles_pendientes_detalle": [
            {"level_name": "brand_new_level_42", "bloque": "Bloque Nuevo", "num_intentos": 3}
        ],
        "niveles_a_revisar": [],
    }
    candidates = select_individual_recommendation_candidates(metrics)
    assert len(candidates) == 1
    assert candidates[0].entidad == "brand_new_level_42"
    assert candidates[0].alumno == "new_student_zz9"


# --- Nada hardcodeado en el código de selección/renderizado de candidatos ---


def test_candidate_selection_and_rendering_source_has_no_hardcoded_student_ids():
    forbidden_tokens = ("alu_a", "alu_b", "alu_c", "alu_d", "alu_e", "alu_f", "alu_g", "alu_h")
    sources = [
        inspect.getsource(select_global_recommendation_candidates),
        inspect.getsource(select_individual_recommendation_candidates),
        inspect.getsource(render_candidate),
        inspect.getsource(render_candidate_evidence),
        inspect.getsource(_render_candidate_fallback_sentence),
        inspect.getsource(render_specific_global_recommendations_markdown),
        inspect.getsource(render_individual_recommendations_markdown),
    ]
    combined = "\n".join(sources).lower()
    for token in forbidden_tokens:
        assert token not in combined, f"identificador de alumno real hardcodeado: {token}"


# --- Ajuste 1: sin puntuaciones internas ni AHP en la evidencia del candidato alumno+nivel ---


def _global_metrics_with_pending_level_student(
    student_id: str = "zzst", pending_levels: list[dict[str, Any]] | None = None
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pending_levels = pending_levels or [
        {"student_id": student_id, "level_name": "brand_new_7", "bloque": "Tipos de datos", "num_intentos": 1, "superado": False}
    ]
    per_level = pd.DataFrame(pending_levels)
    metrics = {
        "intentos_por_nivel_mediana": 1.5,
        "media_estrellas": 2.9,
        "niveles_dificiles": [],
        "senal_apoyo_ponderada": [
            {
                "student_id": student_id,
                "senal_apoyo": True,
                "senal_apoyo_score": 1.0,
                "bajo_progreso": True,
                "muchos_intentos": False,
                "baja_fluidez": False,
                "niveles_pendientes": len(pending_levels),
            }
        ],
    }
    resumen_bloque = pd.DataFrame(columns=["bloque", "intentos_mediana"])
    quality_by_block = pd.DataFrame(columns=["bloque", "estrellas_media_bloque", "niveles_con_estrellas"])
    return metrics, resumen_bloque, quality_by_block, per_level


def test_global_pending_level_candidate_excludes_internal_scores_and_ahp():
    metrics, resumen_bloque, quality_by_block, per_level = _global_metrics_with_pending_level_student()
    candidates = select_global_recommendation_candidates(
        metrics, resumen_bloque, quality_by_block, per_level=per_level
    )
    assert len(candidates) == 1
    rendered = render_candidate(1, candidates[0]).lower()
    assert "score" not in rendered
    assert "ahp" not in rendered
    assert "1,0" not in rendered
    assert "puntuaci" not in rendered


# --- Ajuste 2: candidato compuesto Alumno/Nivel/Bloque/Estado/Intentos/Motivo/Acción/Finalidad ---


def test_global_pending_level_candidate_renders_as_composite_entity():
    metrics, resumen_bloque, quality_by_block, per_level = _global_metrics_with_pending_level_student()
    candidates = select_global_recommendation_candidates(
        metrics, resumen_bloque, quality_by_block, per_level=per_level
    )
    assert len(candidates) == 1
    rendered = render_candidate(1, candidates[0])
    assert "Alumno: zzst" in rendered
    assert "Nivel: brand_new_7" in rendered
    assert "Bloque: Tipos de datos" in rendered
    assert "Estado: intentado y no superado" in rendered
    assert "Intentos: 1" in rendered
    assert "Motivo: único nivel intentado que permanece sin superar" in rendered
    assert "Acción permitida:" in rendered
    assert "- revisar el intento registrado y pedir al alumno que explique el procedimiento seguido" in rendered
    assert "Finalidad observable: comprobar hasta qué paso puede avanzar sin ayuda" in rendered


def test_global_pending_level_candidate_motivo_pluralizes_with_more_than_one_pending_level():
    pending_levels = [
        {"student_id": "zzst", "level_name": "lvl_a", "bloque": "Bucles", "num_intentos": 3, "superado": False},
        {"student_id": "zzst", "level_name": "lvl_b", "bloque": "Bucles", "num_intentos": 1, "superado": False},
    ]
    metrics, resumen_bloque, quality_by_block, per_level = _global_metrics_with_pending_level_student(
        pending_levels=pending_levels
    )
    candidates = select_global_recommendation_candidates(
        metrics, resumen_bloque, quality_by_block, per_level=per_level
    )
    assert len(candidates) == 1
    assert candidates[0].entidad == "lvl_a"
    assert "2 niveles intentados que aún no ha superado" in candidates[0].motivo_seleccion


# --- Ajuste 3: desempate determinista entre candidatos con la misma repetición ---


def test_canonical_block_rank_follows_curriculum_sequence():
    orden = ["Introducción", "Variables", "Tipos de datos", "Operadores", "Bucles", "Condicionales", "Funciones"]
    rangos = [_canonical_block_rank(bloque) for bloque in orden]
    assert rangos == sorted(rangos)


def test_block_tiebreak_prefers_lower_relative_quality_when_repetition_ties():
    metrics = {"intentos_por_nivel_mediana": 1.0, "media_estrellas": 2.9, "niveles_dificiles": [], "senal_apoyo_ponderada": []}
    resumen_bloque = pd.DataFrame(
        [{"bloque": "Bucles", "intentos_mediana": 3.0}, {"bloque": "Condicionales", "intentos_mediana": 3.0}]
    )
    quality_by_block = pd.DataFrame(
        [
            {"bloque": "Bucles", "estrellas_media_bloque": 2.0, "niveles_con_estrellas": 5},
            {"bloque": "Condicionales", "estrellas_media_bloque": 2.8, "niveles_con_estrellas": 5},
        ]
    )
    candidates = select_global_recommendation_candidates(
        metrics, resumen_bloque, quality_by_block, per_level=None, max_candidates=1
    )
    assert candidates[0].entidad == "Bucles"


def test_block_tiebreak_prefers_more_observations_when_repetition_and_quality_tie():
    metrics = {"intentos_por_nivel_mediana": 1.0, "media_estrellas": 2.9, "niveles_dificiles": [], "senal_apoyo_ponderada": []}
    resumen_bloque = pd.DataFrame(
        [{"bloque": "Bucles", "intentos_mediana": 3.0}, {"bloque": "Condicionales", "intentos_mediana": 3.0}]
    )
    quality_by_block = pd.DataFrame(
        [
            {"bloque": "Bucles", "estrellas_media_bloque": 2.85, "niveles_con_estrellas": 3},
            {"bloque": "Condicionales", "estrellas_media_bloque": 2.85, "niveles_con_estrellas": 9},
        ]
    )
    candidates = select_global_recommendation_candidates(
        metrics, resumen_bloque, quality_by_block, per_level=None, max_candidates=1
    )
    assert candidates[0].entidad == "Condicionales"


def test_block_tiebreak_falls_back_to_canonical_block_order():
    metrics = {"intentos_por_nivel_mediana": 1.0, "media_estrellas": 2.9, "niveles_dificiles": [], "senal_apoyo_ponderada": []}
    resumen_bloque = pd.DataFrame(
        [{"bloque": "Funciones", "intentos_mediana": 3.0}, {"bloque": "Variables", "intentos_mediana": 3.0}]
    )
    quality_by_block = pd.DataFrame(columns=["bloque", "estrellas_media_bloque", "niveles_con_estrellas"])
    candidates = select_global_recommendation_candidates(
        metrics, resumen_bloque, quality_by_block, per_level=None, max_candidates=1
    )
    assert candidates[0].entidad == "Variables"


def test_level_tiebreak_prefers_more_observations_when_repetition_ties():
    metrics = {
        "intentos_por_nivel_mediana": 1.0,
        "media_estrellas": 2.9,
        "niveles_dificiles": [
            {"level_name": "loops_2", "bloque": "Bucles", "intentos_mediana": 3.0, "tasa_exito_pct": 90.0, "alumnos": 5},
            {"level_name": "loops_5", "bloque": "Bucles", "intentos_mediana": 3.0, "tasa_exito_pct": 90.0, "alumnos": 9},
        ],
        "senal_apoyo_ponderada": [],
    }
    resumen_bloque = pd.DataFrame(columns=["bloque", "intentos_mediana"])
    quality_by_block = pd.DataFrame(columns=["bloque", "estrellas_media_bloque", "niveles_con_estrellas"])
    candidates = select_global_recommendation_candidates(metrics, resumen_bloque, quality_by_block, per_level=None)
    nivel_candidates = [c for c in candidates if c.candidate_id.startswith("nivel:")]
    assert len(nivel_candidates) == 1
    assert nivel_candidates[0].entidad == "loops_5"


def test_pending_level_candidate_evidence_uses_correct_singular_for_one_attempt():
    """Bug real detectado en la validación en vivo (P6): "1 intento registrados" no es

    correcto (concordancia singular/plural, la misma clase de error que "1 niveles
    pendientes"): debe ser "1 intento registrado".
    """
    metrics = {
        "student_id": "zzst",
        "niveles_pendientes_detalle": [{"level_name": "lvl_p", "bloque": "Bucles", "num_intentos": 1}],
        "niveles_a_revisar": [],
    }
    candidates = select_individual_recommendation_candidates(metrics)
    assert candidates[0].evidencia_principal == "1 intento registrado"


def test_pending_level_candidate_evidence_uses_correct_plural_for_several_attempts():
    metrics = {
        "student_id": "zzst",
        "niveles_pendientes_detalle": [{"level_name": "lvl_p", "bloque": "Bucles", "num_intentos": 4}],
        "niveles_a_revisar": [],
    }
    candidates = select_individual_recommendation_candidates(metrics)
    assert candidates[0].evidencia_principal == "4 intentos registrados"


def test_global_pending_level_candidate_evidence_uses_correct_singular_for_one_attempt():
    metrics, resumen_bloque, quality_by_block, per_level = _global_metrics_with_pending_level_student()
    candidates = select_global_recommendation_candidates(
        metrics, resumen_bloque, quality_by_block, per_level=per_level
    )
    assert candidates[0].evidencia_principal == "1 intento registrado"


def test_tiebreak_source_has_no_hardcoded_student_or_level_ids():
    forbidden_tokens = ("alu_a", "alu_b", "alu_c", "alu_d", "alu_e", "alu_f", "alu_g", "alu_h", "types_6")
    combined = inspect.getsource(select_global_recommendation_candidates).lower()
    for token in forbidden_tokens:
        assert token not in combined, f"identificador real hardcodeado: {token}"


# =====================================================================
# Corrección definitiva (P6, segunda ronda): falso positivo "procedimiento",
# correspondencia estricta candidato-recomendación y redacción natural.
# =====================================================================


# --- 1. Falso positivo "procedimiento" -> Funciones ---


def test_procedimiento_word_does_not_trigger_false_block_attribution():
    texto = "1. Explicar el procedimiento seguido en types_6."
    incidencias = find_semantic_structure_violations(texto, {})
    assert not any(i["motivo"] == "nivel_bloque_incorrecto" for i in incidencias)


def test_other_generic_pedagogical_words_do_not_infer_a_block():
    texto = "1. Revisar la variable utilizada y la condición aplicada al resolver basic_operators_2."
    incidencias = find_semantic_structure_violations(texto, {})
    assert not any(i["motivo"] == "nivel_bloque_incorrecto" for i in incidencias)


def test_generic_function_word_alone_does_not_infer_a_block():
    texto = "1. Revisar la función seguida por el alumno en conditionals_9."
    incidencias = find_semantic_structure_violations(texto, {})
    assert not any(i["motivo"] == "nivel_bloque_incorrecto" for i in incidencias)


# --- 2. Atribución correcta mediante nombre canónico / identificador técnico ---


def test_canonical_block_name_correctly_matches_own_block():
    texto = "1. Revisar el nivel procedures_2 del bloque Funciones."
    incidencias = find_semantic_structure_violations(texto, {})
    assert not any(i["motivo"] == "nivel_bloque_incorrecto" for i in incidencias)


def test_literal_block_name_flags_a_real_mismatch():
    texto = "1. Revisar el nivel conditionals_9 del bloque Funciones."
    incidencias = find_semantic_structure_violations(texto, {})
    assert any(
        i["motivo"] == "nivel_bloque_incorrecto" and "conditionals_9" in i["detalle"] and "Funciones" in i["detalle"]
        for i in incidencias
    )


def test_technical_identifier_determines_the_real_block_for_mismatch_detection():
    texto = "1. Revisar el nivel loops_3, parte del bloque Condicionales."
    incidencias = find_semantic_structure_violations(texto, {})
    assert any(
        i["motivo"] == "nivel_bloque_incorrecto" and "loops_3" in i["detalle"] and "Condicionales" in i["detalle"]
        for i in incidencias
    )


# --- 3. Correspondencia estricta candidato-recomendación ---


def test_semantic_violation_rejects_action_reused_from_another_candidate():
    """Escenario pedido explícitamente: candidato 1 = nivel pendiente, candidato 2 =

    nivel superado tras varios intentos; la recomendación 2 reutiliza la
    acción permitida del candidato 1.
    """
    candidate1 = _make_candidate(
        entidad="lvl_pending",
        alcance="nivel",
        bloque="Bucles",
        alumno="alumno_1",
        acciones=("pedir al alumno que explique el procedimiento seguido",),
        finalidad="observar hasta qué paso puede avanzar sin ayuda",
    )
    candidate2 = _make_candidate(
        entidad="lvl_done",
        alcance="nivel",
        bloque="Bucles",
        alumno="alumno_1",
        acciones=("comparar el primer intento con la solución final",),
        finalidad="comprobar qué cambio permitió alcanzar la solución",
    )
    metrics = {"recommendation_candidates": [candidate1, candidate2]}
    texto = (
        "1. Pedir a alumno_1 que explique el procedimiento seguido en lvl_pending, con el fin de observar "
        "hasta qué paso puede avanzar sin ayuda.\n"
        "2. Pedir a alumno_1 que explique el procedimiento seguido en lvl_done, con el fin de comprobar qué "
        "cambio permitió alcanzar la solución."
    )
    incidencias = find_semantic_structure_violations(texto, metrics)
    assert any(i["motivo"] == "accion_de_otro_candidato" for i in incidencias)


def test_semantic_violation_rejects_finalidad_reused_from_another_candidate():
    candidate1 = _make_candidate(entidad="lvl_a", finalidad="observar hasta qué paso puede avanzar sin ayuda")
    candidate2 = _make_candidate(entidad="lvl_b", finalidad="comprobar qué cambio permitió alcanzar la solución")
    metrics = {"recommendation_candidates": [candidate1, candidate2]}
    texto = (
        "1. Resolver el nivel en clase paso a paso en lvl_a, con el fin de observar hasta qué paso puede "
        "avanzar sin ayuda.\n"
        "2. Resolver el nivel en clase paso a paso en lvl_b, con el fin de observar hasta qué paso puede "
        "avanzar sin ayuda."
    )
    incidencias = find_semantic_structure_violations(texto, metrics)
    assert any(i["motivo"] == "finalidad_de_otro_candidato" for i in incidencias)


def test_correspondence_validator_accepts_well_formed_positional_recommendations():
    candidate1 = _make_candidate(entidad="lvl_a", finalidad="observar hasta qué paso puede avanzar sin ayuda")
    candidate2 = _make_candidate(
        entidad="lvl_b",
        acciones=("comparar dos soluciones reales para identificar en qué se diferencian",),
        finalidad="comprobar qué cambio permitió alcanzar la solución",
    )
    metrics = {"recommendation_candidates": [candidate1, candidate2]}
    texto = (
        "1. Resolver el nivel en clase paso a paso en lvl_a, con el fin de observar hasta qué paso puede "
        "avanzar sin ayuda.\n"
        "2. Comparar dos soluciones reales de lvl_b para identificar en qué se diferencian, con el fin de "
        "comprobar qué cambio permitió alcanzar la solución."
    )
    incidencias = find_semantic_structure_violations(texto, metrics)
    assert not any(
        i["motivo"]
        in (
            "recomendacion_fuera_de_posicion",
            "entidad_de_otro_candidato",
            "accion_de_otro_candidato",
            "finalidad_de_otro_candidato",
            "cifra_de_otro_candidato",
        )
        for i in incidencias
    )


# --- 4. Redacción natural: sin etiquetas técnicas, sin finalidad duplicada ---


def test_semantic_violation_rejects_technical_labels_in_final_text():
    texto = "1. Revisar basic_operators_2. Evidencia: 3 intentos. Acción: comparar. Finalidad: mejorar."
    incidencias = find_semantic_structure_violations(texto, {})
    assert any(i["motivo"] == "etiqueta_tecnica_en_texto" for i in incidencias)


def test_semantic_violation_accepts_natural_text_without_technical_labels():
    texto = "1. Revisar basic_operators_2 con el grupo para comprobar si reduce el número de intentos."
    incidencias = find_semantic_structure_violations(texto, {})
    assert not any(i["motivo"] == "etiqueta_tecnica_en_texto" for i in incidencias)


def test_semantic_violation_rejects_duplicated_finalidad_within_same_recommendation():
    candidate = _make_candidate(finalidad="comprobar qué cambio permitió alcanzar la solución")
    metrics = {"recommendation_candidates": [candidate]}
    texto = (
        "1. Revisar basic_operators_1 para comprobar qué cambio permitió alcanzar la solución, con el fin de "
        "comprobar qué cambio permitió alcanzar la solución."
    )
    incidencias = find_semantic_structure_violations(texto, metrics)
    assert any(i["motivo"] == "finalidad_duplicada" for i in incidencias)


def test_fallback_sentence_avoids_flagged_awkward_constructions():
    bloque_candidate = _make_candidate(
        entidad="Condicionales",
        alcance="bloque",
        bloque="Condicionales",
        acciones=(
            "seleccionar uno de los niveles de este bloque con más repetición de intentos y realizar una "
            "resolución guiada en clase",
        ),
    )
    sentence_bloque = _render_candidate_fallback_sentence(bloque_candidate)
    assert "en clase en el bloque" not in sentence_bloque
    assert "del bloque Condicionales" in sentence_bloque

    nivel_candidate = _make_candidate(
        entidad="basic_operators_2", alcance="nivel", bloque="Operadores",
        acciones=("resolver el nivel en clase paso a paso",),
    )
    sentence_nivel = _render_candidate_fallback_sentence(nivel_candidate)
    assert "en el nivel basic_operators_2 paso a paso en el nivel" not in sentence_nivel
    assert "el nivel basic_operators_2" in sentence_nivel

    alumno_candidate = _make_candidate(
        entidad="types_6",
        alcance="nivel",
        bloque="Tipos de datos",
        alumno="alu_b",
        acciones=("revisar el intento registrado y pedir al alumno que explique el procedimiento seguido",),
        finalidad="comprobar hasta qué paso puede avanzar sin ayuda",
    )
    alumno_candidate = alumno_candidate._replace(estado="intentado y no superado")
    sentence_alumno = _render_candidate_fallback_sentence(alumno_candidate)
    assert "en el nivel types_6 del alumno alu_b" not in sentence_alumno
    assert "alu_b" in sentence_alumno
    assert "types_6" in sentence_alumno


def test_candidate_correspondence_matches_block_entity_regardless_of_case():
    """Bug real detectado en la validación en vivo (P6, segunda ronda): un

    candidato de bloque ("Condicionales") escrito en minúscula a mitad de
    frase por Ollama ("el bloque de condicionales") es una redacción
    natural válida en español, no una recomendación ausente: la
    correspondencia candidato-recomendación no debe exigir mayúscula
    exacta para nombres de bloque (los identificadores técnicos, siempre en
    minúscula en los datos reales, no se ven afectados por este cambio).
    """
    candidate = _make_candidate(entidad="Condicionales", alcance="bloque", bloque="Condicionales")
    metrics = {"recommendation_candidates": [candidate]}
    texto = "1. Seleccionar un nivel del bloque de condicionales con más repetición de intentos."
    incidencias = find_semantic_structure_violations(texto, metrics)
    assert not any(i["motivo"] in ("candidato_sin_recomendacion", "candidato_duplicado") for i in incidencias)


# --- 5. Una recomendación por candidato (respaldo, tras la redacción natural) ---


# --- 6. Adaptación dinámica a nuevos datos ---


def test_correspondence_validator_adapts_to_arbitrary_new_candidate_ids():
    candidate = _make_candidate(
        entidad="brand_new_level_99", alumno="new_student_zz", alcance="nivel", bloque="Bucles"
    )
    metrics = {"recommendation_candidates": [candidate]}
    texto = "1. Revisar con new_student_zz el nivel brand_new_level_99 para comprobar el avance registrado."
    incidencias = find_semantic_structure_violations(texto, metrics)
    assert not any(
        i["motivo"] in ("candidato_sin_recomendacion", "recomendacion_fuera_de_posicion") for i in incidencias
    )


def test_block_attribution_and_correspondence_source_has_no_hardcoded_ids():
    forbidden_tokens = ("alu_a", "alu_b", "alu_c", "alu_d", "alu_e", "alu_f", "alu_g", "alu_h")
    combined = "\n".join(
        [
            inspect.getsource(find_semantic_structure_violations),
            inspect.getsource(_render_candidate_fallback_sentence),
        ]
    ).lower()
    for token in forbidden_tokens:
        assert token not in combined, f"identificador real hardcodeado: {token}"


# --- Protección contra duplicados/candidatos equivalentes ---


def test_candidate_dedupe_key_matches_for_equivalent_candidates():
    a = _make_candidate(entidad="lvl_a", alcance="nivel", bloque="Bucles", alumno=None)
    b = _make_candidate(entidad="lvl_a", alcance="nivel", bloque="Bucles", alumno=None)
    assert _candidate_dedupe_key(a) == _candidate_dedupe_key(b)


def test_candidate_dedupe_key_differs_for_different_scope_or_student():
    nivel_candidate = _make_candidate(entidad="lvl_a", alcance="nivel", bloque="Bucles", alumno=None)
    alumno_candidate = _make_candidate(entidad="lvl_a", alcance="nivel", bloque="Bucles", alumno="s1")
    assert _candidate_dedupe_key(nivel_candidate) != _candidate_dedupe_key(alumno_candidate)


def test_deduplicate_candidates_keeps_first_occurrence_and_drops_exact_duplicate():
    a = _make_candidate(entidad="lvl_a", alcance="nivel", bloque="Bucles")
    duplicate_of_a = _make_candidate(entidad="lvl_a", alcance="nivel", bloque="Bucles")
    c = _make_candidate(entidad="lvl_b", alcance="nivel", bloque="Bucles")
    result = _deduplicate_candidates([a, duplicate_of_a, c], max_candidates=4)
    assert result == [a, c]
    assert len(result) == 2


def test_deduplicate_candidates_never_shows_the_same_candidate_key_twice():
    candidates = [
        _make_candidate(entidad="lvl_a", alcance="nivel", bloque="Bucles"),
        _make_candidate(entidad="lvl_a", alcance="nivel", bloque="Bucles"),
        _make_candidate(entidad="lvl_a", alcance="nivel", bloque="Bucles"),
    ]
    result = _deduplicate_candidates(candidates, max_candidates=4)
    keys = [_candidate_dedupe_key(c) for c in result]
    assert len(keys) == len(set(keys)), "una misma recomendación candidata no debe aparecer dos veces"


def test_deduplicate_candidates_respects_max_candidates_after_dropping_duplicates():
    candidates = [
        _make_candidate(entidad="lvl_a", alcance="nivel", bloque="Bucles"),
        _make_candidate(entidad="lvl_a", alcance="nivel", bloque="Bucles"),  # duplicado exacto: se descarta
        _make_candidate(entidad="lvl_b", alcance="nivel", bloque="Bucles"),
        _make_candidate(entidad="lvl_c", alcance="nivel", bloque="Bucles"),
    ]
    result = _deduplicate_candidates(candidates, max_candidates=2)
    assert len(result) == 2
    assert [c.entidad for c in result] == ["lvl_a", "lvl_b"]


def _global_metrics_with_bloque_and_nivel_collision() -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Bucles tiene mayor repetición de intentos que la referencia, y su

    nivel más repetido (`lvl_a`, calculado dinámicamente vía `per_level`) es
    EXACTAMENTE el mismo nivel que `niveles_dificiles` propondría por su
    cuenta como candidato de "nivel" independiente: sin protección contra
    duplicados, el docente vería dos recomendaciones distintas ("bloque
    Bucles" y "nivel lvl_a") apuntando en la práctica a la misma acción.
    `lvl_b` es el segundo nivel más repetido disponible, para comprobar que
    se usa como "siguiente candidato" en vez de dejar la lista más corta.
    """
    metrics = {
        "intentos_por_nivel_mediana": 1.0,
        "media_estrellas": 2.0,
        "niveles_dificiles": [
            {"level_name": "lvl_a", "bloque": "Bucles", "intentos_mediana": 5.0, "tasa_exito_pct": 50.0},
            {"level_name": "lvl_b", "bloque": "Condicionales", "intentos_mediana": 4.0, "tasa_exito_pct": 60.0},
        ],
        "senal_apoyo_ponderada": [],
    }
    resumen_bloque = pd.DataFrame(
        [{"bloque": "Bucles", "intentos_mediana": 5.0}, {"bloque": "Condicionales", "intentos_mediana": 4.0}]
    )
    quality_by_block = pd.DataFrame(columns=["bloque", "estrellas_media_bloque", "niveles_con_estrellas"])
    per_level = pd.DataFrame(
        [
            {"student_id": "s1", "bloque": "Bucles", "level_name": "lvl_a", "num_intentos": 5, "superado": True},
            {"student_id": "s2", "bloque": "Bucles", "level_name": "lvl_a", "num_intentos": 5, "superado": True},
            {"student_id": "s1", "bloque": "Bucles", "level_name": "lvl_other", "num_intentos": 1, "superado": True},
        ]
    )
    return metrics, resumen_bloque, quality_by_block, per_level


def test_global_selection_never_recommends_the_same_level_as_bloque_and_nivel_candidates():
    metrics, resumen_bloque, quality_by_block, per_level = _global_metrics_with_bloque_and_nivel_collision()
    candidates = select_global_recommendation_candidates(metrics, resumen_bloque, quality_by_block, per_level=per_level)

    niveles_recomendados = [c.identificador_tecnico for c in candidates if c.identificador_tecnico]
    assert len(niveles_recomendados) == len(set(niveles_recomendados)), (
        "el mismo nivel no debe aparecer como candidato de bloque y de nivel a la vez"
    )
    # El candidato de bloque "Bucles" sigue nombrando lvl_a (su nivel más
    # repetido, calculado dinámicamente): la protección actúa sobre el
    # candidato de "nivel" INDEPENDIENTE, no sobre el de bloque.
    bloque_candidate = next(c for c in candidates if c.alcance == "bloque" and c.entidad == "Bucles")
    assert bloque_candidate.identificador_tecnico == "lvl_a"


def test_global_selection_uses_next_available_level_when_the_top_one_is_already_recommended():
    """Con lvl_a ya usado por el candidato de bloque, el candidato de "nivel"

    independiente debe usar lvl_b (el siguiente disponible en
    `niveles_dificiles`) en vez de omitirse o repetir lvl_a.
    """
    metrics, resumen_bloque, quality_by_block, per_level = _global_metrics_with_bloque_and_nivel_collision()
    candidates = select_global_recommendation_candidates(metrics, resumen_bloque, quality_by_block, per_level=per_level)

    nivel_candidates = [c for c in candidates if c.alcance == "nivel"]
    assert len(nivel_candidates) == 1
    assert nivel_candidates[0].entidad == "lvl_b"


# --- LLM y respaldo nunca se muestran a la vez para el mismo candidato ---


def test_generate_recommendation_for_candidate_returns_exactly_one_text_never_both():
    """`_generate_recommendation_for_candidate` (app.py) devuelve SIEMPRE un

    único texto por candidato: o la respuesta aceptada del modelo de
    lenguaje, o el borrador de respaldo, nunca ambos a la vez ni una
    combinación de los dos.
    """
    import inspect

    import app

    source = inspect.getsource(app._generate_recommendation_for_candidate)
    # Cada camino de salida de la función devuelve una única variable de
    # texto (`texto` o `draft`), nunca una concatenación de ambas.
    return_lines = [line.strip() for line in source.splitlines() if line.strip().startswith("return ")]
    assert return_lines, "se esperaban sentencias return en _generate_recommendation_for_candidate"
    for line in return_lines:
        assert " + " not in line, f"no debe concatenar textos en un return: {line!r}"


# --- Variedad de intervenciones en el respaldo individual (revisión manual:
# "las tres recomendaciones resultan casi idénticas") ---


def _make_consolidacion_candidate(
    entidad: str, alumno: str, intentos: int, bloque: str = "Condicionales",
) -> RecommendationCandidate:
    """Candidato con la MISMA forma exacta que produce el branch "repetidos"

    de `select_individual_recommendation_candidates` para un nivel superado
    tras varios intentos (`clasificacion="consolidación"`): reproducida
    aquí para no depender de construir un DataFrame `per_level` completo.
    """
    return RecommendationCandidate(
        candidate_id=f"nivel:{entidad}",
        alcance="nivel",
        entidad=entidad,
        identificador_tecnico=entidad,
        estado="superado",
        evidencia_principal=f"{intentos} intentos hasta superarlo",
        referencia_comparacion=None,
        motivo_seleccion=f"nivel superado por {alumno} tras varios intentos: motivo de consolidación",
        clasificacion="consolidación",
        acciones_permitidas=(
            "comparar el primer intento con la solución final",
            "pedir que explique las modificaciones realizadas",
            "plantear una actividad breve del mismo bloque",
        ),
        finalidad_observable="comprobar qué cambio permitió alcanzar la solución",
        inferencias_prohibidas=(
            "presentarlo como pendiente",
            f"afirmar que {alumno} tiene una repetición general alta sin compararla con la referencia del grupo",
        ),
        valor_numerico=float(intentos),
        bloque=bloque,
        alumno=alumno,
    )


# Nota (fase 8): los tests que comprobaban la diversidad de familias de
# acción / preservación de intentos y estado / ausencia de causas / orden
# determinista / no repetición textual / límite de 3 EN LA SALIDA DE
# `render_individual_recommendations_markdown` A PARTIR DE
# `recommendation_candidates` se retiraron: esa función ya no construye su
# salida a partir de candidatos (ver nota más arriba). Las propiedades
# equivalentes para el sistema nuevo (diversidad de niveles, determinismo,
# límite de 3, ausencia de vocabulario prohibido) se prueban en
# `tests/test_teacher_recommendations.py`. `_render_candidate_fallback_sentence`
# (usada por el borrador que se reformula con el LLM) sigue intacta y
# probada aquí mismo, justo debajo.


def test_global_fallback_and_llm_draft_path_are_unaffected_by_family_selection():
    """`_render_candidate_fallback_sentence` sin `family_index` (como la usa

    el borrador que se le pide reformular al modelo de lenguaje, y como la
    usa siempre el informe global) debe seguir devolviendo EXACTAMENTE el
    mismo texto que antes de esta corrección, incluso para un candidato con
    forma "consolidación" (aunque el informe global nunca produce uno).
    """
    candidate = _make_consolidacion_candidate("conditionals_9", "alu_a", 7)
    sentence = _render_candidate_fallback_sentence(candidate)
    assert sentence == (
        "Revisar con alu_a el nivel conditionals_9, superado tras 7 intentos, "
        "y comparar el primer intento con la solución final para comprobar qué cambio permitió alcanzar la solución."
    )
    for familia in _INDIVIDUAL_FALLBACK_ACTION_FAMILIES[1:]:
        assert familia not in sentence
