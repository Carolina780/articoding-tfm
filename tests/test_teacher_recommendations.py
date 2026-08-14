"""Tests del sistema de recomendaciones docentes deterministas (fase 8).

Todos los escenarios son sintéticos: construyen directamente las
estructuras ya producidas por las fases 6 (`teacher_evidence_selection.py`)
y 7 (`group_teacher_evidence.py`) — niveles/categorías/patrones/progreso ya
seleccionados — sin pasar por trazas xAPI completas. Esta fase no vuelve a
seleccionar evidencia, así que estos tests no repiten la cobertura de esas
fases (ver `tests/test_teacher_evidence_selection.py` y
`tests/test_group_teacher_evidence.py`): comprueban la TRADUCCIÓN a
recomendaciones accionables.

Algunos de los 35 escenarios pedidos (PDF/HTML/Markdown comparten las
mismas conclusiones, las secciones de evidencias anteriores no cambian, la
señal AHP mantiene sus valores, el clustering no se usa, el LLM no se usa)
se prueban a nivel de integración/render — ver
`tests/test_global_report_assembly.py` y `tests/test_pdf_generation.py`.
"""

from __future__ import annotations

import inspect

from src.teacher_recommendations import (
    MAX_GROUP_RECOMMENDATIONS,
    MAX_INDIVIDUAL_RECOMMENDATIONS,
    RECOMMENDATION_FORBIDDEN_VOCABULARY,
    RECOMMENDATION_TYPES,
    build_group_recommendations,
    build_individual_recommendations,
    validate_recommendations,
)

STUDENT = "s1"


def _level(**overrides) -> dict:
    base = {
        "level_id": "conditionals_3",
        "document_code": "6-3",
        "level_title": "Movimiento por partes",
        "category_id": "conditionals",
        "category_name": "Condicionales",
        "reason": "La solución cambió inmediatamente antes de superar este nivel.",
        "matched_criteria": ["change_immediately_before_success"],
        "related_evidence_keys": [(STUDENT, "conditionals_3", 1, 2, "pre_first_success_change")],
        "limitations": ["El objetivo documentado corresponde al nivel de categoría."],
    }
    base.update(overrides)
    return base


def _progress_row(**overrides) -> dict:
    base = {
        "student_id": STUDENT,
        "level_id": "variables_7",
        "document_code": "2-7",
        "level_title": "Añade tarjetas de acciones",
        "category_id": "variables",
        "category_name": "Variables",
        "observed_facts": ["El número de pasos pasó de 11 a 9."],
        "limitations": [],
        "evidence_status": "partially_available",
        "from_attempt_idx": 1,
        "to_attempt_idx": 3,
        "evidence_type": "post_success_retry_improvement",
    }
    base.update(overrides)
    return base


def _category(**overrides) -> dict:
    base = {
        "category_id": "variables",
        "category_name": "Variables",
        "num_students": 3,
        "num_events": 5,
        "criteria_labels": ["comparación no disponible en varios alumnos"],
        "limitations": [],
    }
    base.update(overrides)
    return base


def _group_level(**overrides) -> dict:
    base = {
        "level_id": "loops_9",
        "document_code": "5-9",
        "level_title": "Comprueba lo que sabes",
        "category_id": "loops",
        "category_name": "Bucles",
        "num_students": 2,
        "num_events": 2,
        "criteria_labels": ["soluciones repetidas sin cambios en varios alumnos"],
        "matched_criteria": ["repeated_solution_no_change"],
        "limitations": [],
    }
    base.update(overrides)
    return base


def _pattern(**overrides) -> dict:
    base = {
        "pattern_type": "block_change",
        "label": "Incorporación o eliminación de bloques",
        "num_students": 4,
        "num_levels": 3,
        "num_events": 6,
        "example_levels": ["loops_3", "loops_5"],
        "interpretation": "La solución incorporó o dejó de tener algún bloque entre un intento y el siguiente.",
    }
    base.update(overrides)
    return base


# --- 1. Alumno sin evidencias -------------------------------------------------


def test_individual_no_evidence_returns_no_specific_action():
    recs = build_individual_recommendations(STUDENT, [], [], senal_apoyo=False)
    assert len(recs) == 1
    assert recs[0]["recommendation_type"] == "no_specific_action"
    assert recs[0]["priority"] == "informational"
    assert recs[0]["scope"] == "individual"
    assert validate_recommendations(recs) == []


# --- 2. Solución repetida sin cambios -----------------------------------------


def test_repeated_solution_maps_to_review_repeated_solution():
    level = _level(matched_criteria=["repeated_solution_before_success"])
    recs = build_individual_recommendations(STUDENT, [level], [], senal_apoyo=False)
    rec = recs[0]
    assert rec["recommendation_type"] == "review_repeated_solution"
    assert "explique la estrategia" in rec["suggested_action"]
    assert "conditionals_3" in rec["suggested_action"]


# --- 3. Comparación no disponible ---------------------------------------------


def test_missing_comparison_maps_to_review_missing_comparison():
    level = _level(matched_criteria=["comparison_unavailable_with_several_attempts"])
    recs = build_individual_recommendations(STUDENT, [level], [], senal_apoyo=False)
    rec = recs[0]
    assert rec["recommendation_type"] == "review_missing_comparison"
    assert "revisar" in rec["suggested_action"].lower() or "conserve" in rec["suggested_action"].lower()


# --- 4. Cambio antes del primer éxito -----------------------------------------


def test_change_before_success_maps_to_inspect_pre_success_change():
    level = _level(matched_criteria=["change_immediately_before_success"])
    recs = build_individual_recommendations(STUDENT, [level], [], senal_apoyo=False)
    rec = recs[0]
    assert rec["recommendation_type"] == "inspect_pre_success_change"
    assert "compare" in rec["suggested_action"].lower()


# --- 5. Reintento fallido después del éxito -----------------------------------


def test_failed_retry_maps_to_follow_up_failed_retry():
    level = _level(matched_criteria=["failed_retry_after_success"])
    recs = build_individual_recommendations(STUDENT, [level], [], senal_apoyo=False)
    rec = recs[0]
    assert rec["recommendation_type"] == "follow_up_failed_retry"
    assert "reproducir" in rec["suggested_action"].lower()


# --- 6. Mejora de estrellas / 7. Reducción de pasos ---------------------------


def test_star_improvement_and_step_reduction_map_to_acknowledge_progress():
    row = _progress_row(observed_facts=["El número de estrellas pasó de 2 a 3."])
    recs = build_individual_recommendations(STUDENT, [], [row], senal_apoyo=True)
    rec = recs[0]
    assert rec["recommendation_type"] == "acknowledge_observed_progress"
    assert "estrellas" in rec["observed_basis"]

    row2 = _progress_row(observed_facts=["El número de pasos pasó de 11 a 9."])
    recs2 = build_individual_recommendations(STUDENT, [], [row2], senal_apoyo=True)
    assert "pasos" in recs2[0]["observed_basis"]


def test_solution_change_progress_row_does_not_claim_improvement():
    """Regresión: un `post_success_solution_change` (p. ej. "exactly_same",

    sin mejora numérica) no debe redactarse con la misma frase de
    "reconocer la mejora" que un `post_success_retry_improvement` real
    (bug detectado en la validación con datos reales)."""
    row = _progress_row(
        evidence_type="post_success_solution_change",
        observed_facts=["La solución del reintento es exactamente igual a la del primer intento con éxito."],
    )
    recs = build_individual_recommendations(STUDENT, [], [row], senal_apoyo=False)
    action = recs[0]["suggested_action"].lower()
    assert "mejora" not in action
    assert "cambio de solución" in action


# --- 8. Cambio estructural -----------------------------------------------------


def test_structural_change_maps_to_compare_multiple_strategies():
    level = _level(matched_criteria=["relevant_structural_change"])
    recs = build_individual_recommendations(STUDENT, [level], [], senal_apoyo=False)
    rec = recs[0]
    assert rec["recommendation_type"] == "compare_multiple_strategies"
    assert "comparar" in rec["suggested_action"].lower()


# --- 9. Mejora como reconocimiento, no alerta ---------------------------------


def test_improvement_is_never_a_review_type_and_never_high_priority():
    row = _progress_row()
    recs = build_individual_recommendations(STUDENT, [], [row], senal_apoyo=True)
    rec = recs[0]
    assert rec["recommendation_type"] == "acknowledge_observed_progress"
    assert rec["priority"] == "informational"
    for forbidden in ("alerta", "problema", "urgente"):
        assert forbidden not in rec["teacher_facing_text"].lower()


def test_improvement_reserves_a_slot_even_with_many_review_candidates():
    """No sustituir una mejora observada por una alerta: con 3 niveles de

    revisión Y una mejora, la mejora debe seguir apareciendo entre las 3
    recomendaciones finales, no quedar fuera por competencia de huecos."""
    levels = [
        _level(level_id=f"loops_{i}", matched_criteria=["comparison_unavailable_with_several_attempts"])
        for i in range(1, 4)
    ]
    row = _progress_row()
    recs = build_individual_recommendations(STUDENT, levels, [row], senal_apoyo=True)
    assert len(recs) == MAX_INDIVIDUAL_RECOMMENDATIONS
    assert any(r["recommendation_type"] == "acknowledge_observed_progress" for r in recs)


# --- 10. Máximo de 3 recomendaciones individuales -----------------------------


def test_max_three_individual_recommendations():
    levels = [_level(level_id=f"loops_{i}") for i in range(1, 6)]
    recs = build_individual_recommendations(STUDENT, levels, [], senal_apoyo=False)
    assert len(recs) <= MAX_INDIVIDUAL_RECOMMENDATIONS
    assert len(recs) == 3


# --- 11. Diversidad de niveles -------------------------------------------------


def test_individual_recommendations_diversify_levels_when_possible():
    levels = [_level(level_id=f"loops_{i}") for i in range(1, 4)]
    recs = build_individual_recommendations(STUDENT, levels, [], senal_apoyo=False)
    level_ids = [r["level_id"] for r in recs]
    assert len(set(level_ids)) == len(level_ids)


# --- 12. Deduplicación de recomendaciones equivalentes ------------------------


def test_progress_recommendations_deduplicated_per_level():
    # Un mismo reintento generó 2 filas (mejora + cambio de solución): no
    # deben convertirse en 2 recomendaciones de reconocimiento del mismo nivel.
    row_a = _progress_row(evidence_type="post_success_retry_improvement")
    row_b = _progress_row(evidence_type="post_success_solution_change")
    recs = build_individual_recommendations(STUDENT, [], [row_a, row_b], senal_apoyo=False)
    acknowledge_recs = [r for r in recs if r["recommendation_type"] == "acknowledge_observed_progress"]
    assert len(acknowledge_recs) == 1


# --- 13. Uso trazable de la señal AHP sin modificarla -------------------------


def test_ahp_signal_used_only_for_priority_never_recomputed():
    source = inspect.getsource(build_individual_recommendations)
    assert "senal_apoyo_score" not in source.replace("has_support_signal", "")
    # No se recalcula ninguna suma ponderada ni umbral: solo se lee el
    # booleano ya calculado por fases anteriores.
    level = _level()
    recs_with_signal = build_individual_recommendations(STUDENT, [level], [], senal_apoyo=True)
    recs_without_signal = build_individual_recommendations(STUDENT, [level], [], senal_apoyo=False)
    assert recs_with_signal[0]["observed_basis"] == recs_without_signal[0]["observed_basis"]
    assert recs_with_signal[0]["priority"] != recs_without_signal[0]["priority"]


# --- 14. Prioridad alta con evidencia concreta --------------------------------


def test_high_priority_with_concrete_evidence_and_support_signal():
    level = _level(matched_criteria=["repeated_solution_before_success"])
    recs = build_individual_recommendations(STUDENT, [level], [], senal_apoyo=True)
    assert recs[0]["priority"] == "high"


# --- 15. Prioridad alta sin evidencia de solución -----------------------------


def test_support_signal_without_solution_evidence_is_not_high_priority():
    level = _level(matched_criteria=["comparison_unavailable_with_several_attempts"])
    recs = build_individual_recommendations(STUDENT, [level], [], senal_apoyo=True)
    assert recs[0]["recommendation_type"] == "review_missing_comparison"
    assert recs[0]["priority"] == "medium"
    assert recs[0]["priority"] != "high"


def test_isolated_evidence_without_support_signal_is_low_or_informational():
    level = _level(matched_criteria=["change_immediately_before_success"])
    recs = build_individual_recommendations(STUDENT, [level], [], senal_apoyo=False)
    assert recs[0]["priority"] in ("low", "informational")


# --- 16. Recomendación grupal con 2+ alumnos ----------------------------------


def test_group_recommendation_with_two_or_more_students():
    category = _category(num_students=2)
    recs = build_group_recommendations([category], [], [], {}, [], total_alumnos=8)
    assert len(recs) == 1
    assert recs[0]["scope"] == "group"
    assert "2 de 8 alumnos" in recs[0]["observed_basis"]


# --- 17. Un único alumno no genera recomendación grupal -----------------------


def test_single_student_input_produces_no_group_recommendation_from_empty_lists():
    # Las fases 6/7 ya garantizan >=2 alumnos en cualquier entrada de
    # categorias_para_revisar/niveles_para_revisar_evidencia/patrones_grupales;
    # con listas vacías (equivalente a "solo evidencia de 1 alumno, filtrada
    # aguas arriba"), el resultado es el fallback, nunca una recomendación
    # grupal inventada.
    recs = build_group_recommendations([], [], [], {}, [], total_alumnos=8)
    assert len(recs) == 1
    assert recs[0]["recommendation_type"] == "no_specific_action"


# --- 18. Conteo de alumnos únicos / 19. eventos y niveles ---------------------


def test_group_recommendation_reports_students_events_and_levels_separately():
    pattern = _pattern(num_students=4, num_levels=3, num_events=6)
    recs = build_group_recommendations([], [], [pattern], {}, [], total_alumnos=8)
    rec = recs[0]
    assert "4 alumnos" in rec["observed_basis"]
    assert "3 niveles" in rec["observed_basis"]
    assert "6 eventos" in rec["observed_basis"]


# --- 20. Máximo de 4 recomendaciones grupales ---------------------------------


def test_max_four_group_recommendations():
    categories = [_category(category_id=f"cat_{i}", category_name=f"Cat{i}") for i in range(3)]
    levels = [_group_level(level_id=f"loops_{i}", category_id=f"othercat_{i}") for i in range(3)]
    patterns = [_pattern(pattern_type="comparison_unavailable", example_levels=["x"])]
    progreso = {"num_students_with_improvement": 3, "num_improvement_events": 3, "num_steps_reduced_events": 1, "num_stars_increased_events": 1}
    recs = build_group_recommendations(categories, levels, patterns, progreso, [], total_alumnos=8)
    assert len(recs) <= MAX_GROUP_RECOMMENDATIONS
    assert len(recs) == 4


# --- 21. Selección determinista ------------------------------------------------


def test_deterministic_group_and_individual_selection():
    level = _level()
    row = _progress_row()
    first = build_individual_recommendations(STUDENT, [level], [row], senal_apoyo=True)
    second = build_individual_recommendations(STUDENT, [level], [row], senal_apoyo=True)
    assert first == second

    category = _category()
    first_g = build_group_recommendations([category], [], [], {}, [], total_alumnos=8)
    second_g = build_group_recommendations([category], [], [], {}, [], total_alumnos=8)
    assert first_g == second_g


# --- 22. Acción concreta, no recomendación genérica ---------------------------


def test_suggested_action_is_concrete_not_generic():
    level = _level()
    recs = build_individual_recommendations(STUDENT, [level], [], senal_apoyo=False)
    action = recs[0]["suggested_action"].lower()
    for vague in ("practicar más", "prestar atención", "mejorar en", "necesita practicar"):
        assert vague not in action
    assert "conditionals_3" in recs[0]["suggested_action"]


# --- 23. source_fields no vacío ------------------------------------------------


def test_source_fields_not_empty_for_evidence_backed_recommendations():
    level = _level()
    recs = build_individual_recommendations(STUDENT, [level], [], senal_apoyo=False)
    assert recs[0]["source_fields"]

    category = _category()
    group_recs = build_group_recommendations([category], [], [], {}, [], total_alumnos=8)
    assert group_recs[0]["source_fields"]


# --- 24. source_evidence_ids válido --------------------------------------------


def test_source_evidence_ids_valid_for_individual_recommendations():
    level = _level()
    recs = build_individual_recommendations(STUDENT, [level], [], senal_apoyo=False)
    ids = recs[0]["source_evidence_ids"]
    assert ids == [(STUDENT, "conditionals_3", 1, 2, "pre_first_success_change")]

    row = _progress_row()
    progress_recs = build_individual_recommendations(STUDENT, [], [row], senal_apoyo=False)
    assert progress_recs[0]["source_evidence_ids"] == [
        (STUDENT, "variables_7", 1, 3, "post_success_retry_improvement")
    ]


# --- 25. Ausencia de lenguaje causal o psicológico ----------------------------


def test_no_forbidden_vocabulary_across_many_scenarios():
    levels = [_level(level_id=f"loops_{i}", matched_criteria=[c]) for i, c in enumerate([
        "repeated_solution_before_success", "comparison_unavailable_with_several_attempts",
        "change_immediately_before_success", "failed_retry_after_success", "relevant_structural_change",
    ])]
    rows = [_progress_row(level_id="variables_7"), _progress_row(level_id="variables_8", observed_facts=["El número de estrellas pasó de 2 a 3."])]
    individual_recs = build_individual_recommendations(STUDENT, levels, rows, senal_apoyo=True)

    categories = [_category()]
    group_levels = [_group_level()]
    patterns = [_pattern(pattern_type="repeated_solution_no_change"), _pattern(pattern_type="comparison_unavailable")]
    progreso = {"num_students_with_improvement": 2, "num_improvement_events": 2, "num_steps_reduced_events": 1, "num_stars_increased_events": 1}
    group_recs = build_group_recommendations(categories, group_levels, patterns, progreso, [], total_alumnos=8)

    assert validate_recommendations(individual_recs) == []
    assert validate_recommendations(group_recs) == []


def test_forbidden_vocabulary_list_covers_the_brief_examples():
    lowered = [t.lower() for t in RECOMMENDATION_FORBIDDEN_VOCABULARY]
    for expected in (
        "comprendió", "no comprendió", "corrigió su error", "se dio cuenta", "domina", "no domina",
        "tiene dificultad", "carece de conocimientos", "solución correcta", "solución incorrecta",
        "solución óptima", "gracias a este cambio", "este cambio permitió", "debe esforzarse más",
    ):
        assert any(expected in term for term in lowered), expected


# --- 26. No aparece "Perfil de aprendizaje" -----------------------------------


def test_no_perfil_de_aprendizaje_mention():
    level = _level()
    recs = build_individual_recommendations(STUDENT, [level], [], senal_apoyo=False)
    for rec in recs:
        assert "Perfil de aprendizaje" not in rec["teacher_facing_text"]


# --- 27. No se presenta una solución como única o correcta --------------------


def test_no_solution_presented_as_unique_or_correct():
    pattern = _pattern(pattern_type="structural_reorganization")
    recs = build_group_recommendations([], [], [pattern], {}, [], total_alumnos=8)
    text = recs[0]["teacher_facing_text"].lower()
    assert "única" not in text or "sin señalar una como" in text
    assert "obligatoria" not in text or "sin presentar" in text


# --- 28. Fallback sin evidencias ------------------------------------------------


def test_group_fallback_has_correct_type_and_priority():
    recs = build_group_recommendations(None, None, None, None, None, total_alumnos=8)
    assert len(recs) == 1
    assert recs[0]["recommendation_type"] == "no_specific_action"
    assert recs[0]["priority"] == "informational"
    assert recs[0]["scope"] == "group"


# --- 32. El clustering no se utiliza -------------------------------------------


def test_clustering_never_referenced_in_module_source():
    import src.teacher_recommendations as module

    source = inspect.getsource(module)
    assert "cluster" not in source.lower()


# --- 33. El LLM no se utiliza ---------------------------------------------------


def test_llm_never_referenced_in_module_source():
    import src.teacher_recommendations as module

    source = inspect.getsource(module)
    for forbidden in ("ollama", "llm", "generate_with"):
        assert forbidden not in source.lower()


# --- 34. No se duplican recomendaciones individuales y grupales --------------


def test_individual_and_group_recommendation_ids_never_collide():
    level = _level()
    individual_recs = build_individual_recommendations(STUDENT, [level], [], senal_apoyo=False)
    category = _category()
    group_recs = build_group_recommendations([category], [], [], {}, [], total_alumnos=8)
    individual_ids = {r["recommendation_id"] for r in individual_recs}
    group_ids = {r["recommendation_id"] for r in group_recs}
    assert individual_ids.isdisjoint(group_ids)


# --- 35. Mejoras posteriores al éxito no aparecen entre niveles problemáticos


def test_progress_recommendation_type_is_never_a_review_type():
    row = _progress_row()
    recs = build_individual_recommendations(STUDENT, [], [row], senal_apoyo=True)
    review_types = {
        "review_repeated_solution", "review_missing_comparison",
        "inspect_pre_success_change", "follow_up_failed_retry",
    }
    assert recs[0]["recommendation_type"] not in review_types


# --- Cobertura estructural adicional -------------------------------------------


def test_all_recommendation_types_are_reachable():
    reachable = set()
    for criterion in (
        "repeated_solution_before_success", "comparison_unavailable_with_several_attempts",
        "change_immediately_before_success", "failed_retry_after_success", "relevant_structural_change",
    ):
        level = _level(matched_criteria=[criterion])
        rec = build_individual_recommendations(STUDENT, [level], [], senal_apoyo=False)[0]
        reachable.add(rec["recommendation_type"])
    reachable.add(
        build_individual_recommendations(STUDENT, [], [_progress_row()], senal_apoyo=False)[0]["recommendation_type"]
    )
    reachable.add(build_individual_recommendations(STUDENT, [], [], senal_apoyo=False)[0]["recommendation_type"])
    reachable.add(
        build_group_recommendations([_category()], [], [], {}, [], total_alumnos=8)[0]["recommendation_type"]
    )
    assert reachable == set(RECOMMENDATION_TYPES) - {"no_specific_action"} | {"no_specific_action"}
    assert reachable.issubset(set(RECOMMENDATION_TYPES))
    assert len(reachable) >= 7


def test_group_level_recommendation_skipped_when_category_already_covers_it():
    category = _category(category_id="loops", category_name="Bucles")
    level = _group_level(category_id="loops")
    recs = build_group_recommendations([category], [level], [], {}, [], total_alumnos=8)
    assert len(recs) == 1
    assert recs[0]["recommendation_type"] == "reinforce_category_with_group"
