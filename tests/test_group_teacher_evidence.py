"""Tests de la agregación grupal de evidencias docentes (fase 7). Todos los

escenarios son sintéticos: construyen directamente filas con la forma de
`src/teacher_evidence.py` (mismas columnas que `EVIDENCE_COLUMNS`), sin
pasar por trazas xAPI completas — igual que `test_teacher_evidence_selection.py`
para el informe individual.

Algunos de los 30 escenarios pedidos en el encargo (compartir el mismo
contenido esencial entre PDF/HTML/Markdown, ausencia de "Perfil de
aprendizaje" en el documento renderizado, funcionamiento degradado del
INFORME cuando no hay soluciones, que el informe global no incorpore
secciones individuales completas) se prueban a nivel de renderizado/
integración, no en este módulo de agregación pura — ver
`tests/test_global_report_assembly.py` y `tests/test_pdf_generation.py`.
"""

from __future__ import annotations

import inspect

from src.teacher_evidence import EVIDENCE_COLUMNS, FORBIDDEN_VOCABULARY
from src.group_teacher_evidence import (
    MAX_CATEGORIES_TO_REVIEW,
    MAX_GROUP_EXAMPLES,
    MAX_GROUP_PATTERNS,
    MAX_LEVELS_TO_REVIEW,
    _PATTERN_INTERPRETATIONS,
    _PATTERN_LABELS,
    _SELECTION_LABELS,
    build_group_coverage_summary,
    build_group_evidence_summary,
    build_group_patterns,
    build_group_progress_summary,
    select_categories_and_levels_to_review,
    select_group_examples,
)

import pandas as pd


def _row(student_id="s1", level_id="conditionals_3", document_code="6-3", category_id="conditionals",
         category_name="Condicionales", evidence_type="pre_first_success_change",
         from_attempt_idx=1, to_attempt_idx=2, from_success=False, to_success=True,
         technical_block_types=None, observed_facts=None, limitations=None, evidence_status=None) -> dict:
    if evidence_status is None:
        # Misma regla que src/teacher_evidence.py: solo comparison_unavailable
        # produce ese evidence_status; el resto usa partially_available salvo
        # que el test lo fuerce explícitamente.
        evidence_status = "comparison_unavailable" if evidence_type == "comparison_unavailable" else "partially_available"
    return {
        "student_id": student_id,
        "level_id": level_id,
        "document_code": document_code,
        "level_title": f"Título de {level_id}",
        "category_id": category_id,
        "category_name": category_name,
        "main_concept": "Concepto de ejemplo",
        "evidence_type": evidence_type,
        "from_attempt_idx": from_attempt_idx,
        "to_attempt_idx": to_attempt_idx,
        "from_success": from_success,
        "to_success": to_success,
        "timestamp": None,
        "same_session": True,
        "elapsed_seconds": 120.0,
        "observed_facts": observed_facts if observed_facts is not None else ["Intento 1 (fallo) → intento 2 (éxito)."],
        "pedagogical_context": f"El nivel pertenece a la categoría {category_name}.",
        "teacher_facing_text": "Texto docente de ejemplo.",
        "technical_block_types": technical_block_types or [],
        "readable_block_labels": [],
        "source_fields": ["evidence_type"],
        "evidence_status": evidence_status,
        "limitations": limitations if limitations is not None else ["Limitación de ejemplo."],
    }


def _df(*rows: dict) -> pd.DataFrame:
    return pd.DataFrame(list(rows), columns=EVIDENCE_COLUMNS)


# --- 1. Grupo sin evidencias --------------------------------------------------


def test_empty_group_has_no_patterns_or_selections():
    df = _df()
    summary = build_group_evidence_summary(df)
    assert summary["categories_to_review"] == []
    assert summary["levels_to_review"] == []
    assert summary["group_patterns"] == []
    assert summary["examples"] == []
    progress = summary["progress_summary"]
    assert progress["num_students_with_retries"] == 0
    assert progress["num_retry_events"] == 0


# --- 2. Un único alumno no genera falsos patrones grupales -------------------


def test_single_student_does_not_generate_a_group_pattern():
    df = _df(
        _row(student_id="s1", level_id="loops_1", evidence_type="repeated_solution_no_change"),
        _row(student_id="s1", level_id="loops_2", evidence_type="repeated_solution_no_change", to_attempt_idx=3),
        _row(student_id="s1", level_id="loops_3", evidence_type="repeated_solution_no_change", to_attempt_idx=4),
    )
    patterns = build_group_patterns(df)
    assert patterns == []


# --- 20. Un evento individual tampoco se presenta como nivel/categoría a revisar


def test_single_student_many_events_is_not_selected_as_a_level_or_category_to_review():
    rows = [
        _row(student_id="s1", level_id="loops_1", evidence_type="comparison_unavailable", to_attempt_idx=i)
        for i in range(2, 8)
    ]
    df = _df(*rows)
    selection = select_categories_and_levels_to_review(df)
    assert selection["levels"] == []
    assert selection["categories"] == []


# --- 3. Patrón compartido por varios alumnos ---------------------------------


def test_pattern_shared_by_several_students_is_detected():
    df = _df(
        _row(student_id="s1", level_id="loops_1", evidence_type="repeated_solution_no_change"),
        _row(student_id="s2", level_id="loops_2", evidence_type="repeated_solution_no_change"),
    )
    patterns = build_group_patterns(df)
    matching = [p for p in patterns if p["pattern_type"] == "repeated_solution_no_change"]
    assert len(matching) == 1
    assert matching[0]["num_students"] == 2


# --- 4. Conteo correcto de alumnos únicos ------------------------------------


def test_unique_student_count_not_row_count():
    df = _df(
        _row(student_id="s1", level_id="loops_1", evidence_type="repeated_solution_no_change", to_attempt_idx=2),
        _row(student_id="s1", level_id="loops_2", evidence_type="repeated_solution_no_change", to_attempt_idx=3),
        _row(student_id="s2", level_id="loops_3", evidence_type="repeated_solution_no_change", to_attempt_idx=2),
    )
    patterns = build_group_patterns(df)
    matching = next(p for p in patterns if p["pattern_type"] == "repeated_solution_no_change")
    assert matching["num_students"] == 2
    assert matching["num_events"] == 3


# --- 5. Conteo correcto de niveles únicos ------------------------------------


def test_unique_level_count_not_row_count():
    df = _df(
        _row(student_id="s1", level_id="loops_1", evidence_type="repeated_solution_no_change", to_attempt_idx=2),
        _row(student_id="s2", level_id="loops_1", evidence_type="repeated_solution_no_change", to_attempt_idx=2),
        _row(student_id="s2", level_id="loops_1", evidence_type="repeated_solution_no_change", from_attempt_idx=3, to_attempt_idx=4),
    )
    patterns = build_group_patterns(df)
    matching = next(p for p in patterns if p["pattern_type"] == "repeated_solution_no_change")
    assert matching["num_levels"] == 1
    assert matching["num_students"] == 2
    assert matching["num_events"] == 3


# --- 6. Deduplicación de una misma transición --------------------------------


def test_same_transition_counted_once_as_transition_but_twice_as_event():
    # Un mismo reintento genera 2 filas (resultado + cambio de solución):
    # mismos (student_id, level_id, from_attempt_idx, to_attempt_idx),
    # distinto evidence_type.
    df = _df(
        _row(student_id="s1", level_id="variables_7", evidence_type="post_success_retry_improvement",
             from_attempt_idx=1, to_attempt_idx=3, from_success=True, to_success=True),
        _row(student_id="s1", level_id="variables_7", evidence_type="post_success_solution_change",
             from_attempt_idx=1, to_attempt_idx=3, from_success=True, to_success=True),
        _row(student_id="s2", level_id="variables_8", evidence_type="post_success_retry_improvement",
             from_attempt_idx=1, to_attempt_idx=2, from_success=True, to_success=True),
    )
    patterns = build_group_patterns(df)
    matching = next(p for p in patterns if p["pattern_type"] == "post_success_retry")
    assert matching["num_students"] == 2
    assert matching["num_events"] == 3
    assert matching["num_transitions"] == 2  # el reintento de s1 cuenta una vez


# --- 7. Distinción entre evidencia de mejora y cambio de solución -----------


def test_improvement_and_solution_change_are_distinct_events():
    df = _df(
        _row(student_id="s1", level_id="variables_7", evidence_type="post_success_retry_improvement",
             from_attempt_idx=1, to_attempt_idx=3, from_success=True, to_success=True),
        _row(student_id="s1", level_id="variables_7", evidence_type="post_success_solution_change",
             from_attempt_idx=1, to_attempt_idx=3, from_success=True, to_success=True),
    )
    rows = df.to_dict("records")
    types = {r["evidence_type"] for r in rows}
    assert types == {"post_success_retry_improvement", "post_success_solution_change"}
    # No deben fusionarse en un único evento: 2 filas siguen siendo 2 filas.
    assert len(rows) == 2


# --- 8. Comparaciones no disponibles agregadas correctamente ----------------


def test_comparison_unavailable_pattern_aggregated():
    df = _df(
        _row(student_id="s1", level_id="conditionals_2", evidence_type="comparison_unavailable"),
        _row(student_id="s2", level_id="conditionals_2", evidence_type="comparison_unavailable"),
        _row(student_id="s3", level_id="loops_5", evidence_type="comparison_unavailable"),
    )
    patterns = build_group_patterns(df)
    matching = next(p for p in patterns if p["pattern_type"] == "comparison_unavailable")
    assert matching["num_students"] == 3
    assert matching["num_levels"] == 2
    assert matching["num_events"] == 3


# --- 9. Soluciones repetidas sin cambios -------------------------------------


def test_repeated_solution_pattern_includes_both_evidence_types():
    df = _df(
        _row(student_id="s1", level_id="loops_9", evidence_type="pre_first_success_no_change"),
        _row(student_id="s2", level_id="loops_9", evidence_type="repeated_solution_no_change"),
    )
    patterns = build_group_patterns(df)
    matching = next(p for p in patterns if p["pattern_type"] == "repeated_solution_no_change")
    assert matching["num_students"] == 2
    assert matching["num_events"] == 2


# --- 10. Cambios anteriores al primer éxito ----------------------------------


def test_change_before_success_tier_requires_several_students():
    df = _df(
        _row(student_id="s1", level_id="variables_2", evidence_type="pre_first_success_change",
             observed_facts=["Cambió un literal en un bloque de tipo math_number."]),
        _row(student_id="s2", level_id="variables_2", evidence_type="pre_first_success_change",
             observed_facts=["Cambió un literal en un bloque de tipo math_number."]),
    )
    selection = select_categories_and_levels_to_review(df)
    level = next(lv for lv in selection["levels"] if lv["level_id"] == "variables_2")
    assert "change_before_success" in level["matched_criteria"]
    assert level["num_students"] == 2

    patterns = build_group_patterns(df)
    matching = next(p for p in patterns if p["pattern_type"] == "content_only_change")
    assert matching["num_students"] == 2


# --- 11. Reintentos fallidos posteriores al éxito ----------------------------


def test_failed_retry_after_success_tier():
    df = _df(
        _row(student_id="s1", level_id="loops_8", evidence_type="post_success_retry_failed",
             from_attempt_idx=1, to_attempt_idx=3, from_success=True, to_success=False),
        _row(student_id="s2", level_id="loops_8", evidence_type="post_success_retry_failed",
             from_attempt_idx=1, to_attempt_idx=2, from_success=True, to_success=False),
    )
    selection = select_categories_and_levels_to_review(df)
    level = next(lv for lv in selection["levels"] if lv["level_id"] == "loops_8")
    assert "failed_retry_after_success" in level["matched_criteria"]


# --- 12. Reducciones de pasos / 13. Aumentos de estrellas --------------------


def test_progress_summary_counts_steps_reduced_and_stars_increased():
    df = _df(
        _row(student_id="s1", level_id="variables_7", evidence_type="post_success_retry_improvement",
             from_attempt_idx=1, to_attempt_idx=3, from_success=True, to_success=True,
             observed_facts=["El número de pasos pasó de 11 a 9."]),
        _row(student_id="s2", level_id="loops_3", evidence_type="post_success_retry_improvement",
             from_attempt_idx=1, to_attempt_idx=3, from_success=True, to_success=True,
             observed_facts=["El número de estrellas pasó de 2 a 3.", "El criterio 'pasos mínimos' pasó de no cumplido a cumplido."]),
    )
    summary = build_group_progress_summary(df)
    assert summary["num_students_with_improvement"] == 2
    assert summary["num_improvement_events"] == 2
    assert summary["num_steps_reduced_events"] == 1
    assert summary["num_stars_increased_events"] == 1
    assert summary["num_criterion_gained_events"] == 1


def test_progress_summary_clarifies_events_can_belong_to_the_same_student():
    df = _df(
        _row(student_id="s1", level_id="variables_7", evidence_type="post_success_retry_improvement",
             from_attempt_idx=1, to_attempt_idx=3, from_success=True, to_success=True,
             observed_facts=["El número de pasos pasó de 11 a 9."]),
        _row(student_id="s1", level_id="loops_3", evidence_type="post_success_retry_improvement",
             from_attempt_idx=1, to_attempt_idx=3, from_success=True, to_success=True,
             observed_facts=["El número de pasos pasó de 5 a 4."]),
    )
    summary = build_group_progress_summary(df)
    assert summary["num_students_with_improvement"] == 1
    assert summary["num_improvement_events"] == 2  # mas eventos que alumnos


# --- 14/15/16/17. Límites máximos --------------------------------------------


def test_max_three_categories_to_review():
    rows = []
    for i, cat in enumerate(["tutorials", "variables", "types", "loops", "conditionals"]):
        for s in ("s1", "s2"):
            rows.append(_row(
                student_id=s, level_id=f"{cat}_1", document_code=f"{i+1}-1",
                category_id=cat, category_name=cat.title(), evidence_type="comparison_unavailable",
                to_attempt_idx=2,
            ))
    df = _df(*rows)
    selection = select_categories_and_levels_to_review(df)
    assert len(selection["categories"]) <= MAX_CATEGORIES_TO_REVIEW
    assert len(selection["categories"]) == 3


def test_max_five_levels_to_review():
    rows = []
    for i in range(8):
        for s in ("s1", "s2"):
            rows.append(_row(
                student_id=s, level_id=f"loops_{i+1}", document_code=f"5-{i+1}",
                evidence_type="comparison_unavailable", to_attempt_idx=2,
            ))
    df = _df(*rows)
    selection = select_categories_and_levels_to_review(df)
    assert len(selection["levels"]) <= MAX_LEVELS_TO_REVIEW
    assert len(selection["levels"]) == 5


def test_max_four_group_patterns():
    rows = [
        _row(student_id="s1", level_id="loops_1", evidence_type="comparison_unavailable", to_attempt_idx=2),
        _row(student_id="s2", level_id="loops_1", evidence_type="comparison_unavailable", to_attempt_idx=2),
        _row(student_id="s1", level_id="loops_2", evidence_type="repeated_solution_no_change", to_attempt_idx=2),
        _row(student_id="s2", level_id="loops_2", evidence_type="repeated_solution_no_change", to_attempt_idx=2),
        _row(student_id="s1", level_id="loops_3", evidence_type="pre_first_success_change",
             observed_facts=["Cambió un literal en un bloque de tipo math_number."]),
        _row(student_id="s2", level_id="loops_3", evidence_type="pre_first_success_change",
             observed_facts=["Cambió un literal en un bloque de tipo math_number."]),
        _row(student_id="s1", level_id="loops_4", evidence_type="pre_first_success_change",
             technical_block_types=["controls_repeat"],
             observed_facts=["Se añadió un bloque de tipo controls_repeat."]),
        _row(student_id="s2", level_id="loops_4", evidence_type="pre_first_success_change",
             technical_block_types=["controls_repeat"],
             observed_facts=["Se añadió un bloque de tipo controls_repeat."]),
        _row(student_id="s1", level_id="loops_5", evidence_type="pre_first_success_change",
             observed_facts=["La estructura del árbol de bloques cambió, con el mismo conjunto de tipos de bloque."]),
        _row(student_id="s2", level_id="loops_5", evidence_type="pre_first_success_change",
             observed_facts=["La estructura del árbol de bloques cambió, con el mismo conjunto de tipos de bloque."]),
        _row(student_id="s1", level_id="loops_6", evidence_type="post_success_retry_improvement",
             from_attempt_idx=1, to_attempt_idx=3, from_success=True, to_success=True),
        _row(student_id="s2", level_id="loops_6", evidence_type="post_success_retry_improvement",
             from_attempt_idx=1, to_attempt_idx=3, from_success=True, to_success=True),
    ]
    df = _df(*rows)
    patterns = build_group_patterns(df)
    assert len(patterns) <= MAX_GROUP_PATTERNS
    assert len(patterns) == 4
    # Todos con 2 alumnos: el desempate es por nº de eventos y, si empatan
    # también, por el orden fijo de PATTERN_TYPES.
    assert all(p["num_students"] >= 2 for p in patterns)


def test_max_three_examples():
    df = _df(
        _row(student_id="s1", level_id="loops_1", evidence_type="repeated_solution_no_change"),
        _row(student_id="s2", level_id="loops_2", evidence_type="pre_first_success_change"),
        _row(student_id="s3", level_id="loops_3", evidence_type="post_success_retry_improvement",
             from_attempt_idx=1, to_attempt_idx=3, from_success=True, to_success=True),
        _row(student_id="s4", level_id="loops_4", evidence_type="comparison_unavailable"),
    )
    examples = select_group_examples(df)
    assert len(examples) <= MAX_GROUP_EXAMPLES
    assert len(examples) == 3
    # Diversidad: nunca dos ejemplos del mismo evidence_type.
    assert len({e["evidence_type"] for e in examples}) == len(examples)


# --- 18. Selección determinista ----------------------------------------------


def test_deterministic_selection():
    df = _df(
        _row(student_id="s1", level_id="loops_1", evidence_type="comparison_unavailable", to_attempt_idx=2),
        _row(student_id="s2", level_id="loops_1", evidence_type="comparison_unavailable", to_attempt_idx=2),
        _row(student_id="s1", level_id="loops_2", evidence_type="repeated_solution_no_change", to_attempt_idx=2),
        _row(student_id="s2", level_id="loops_2", evidence_type="repeated_solution_no_change", to_attempt_idx=2),
    )
    first = build_group_evidence_summary(df)
    second = build_group_evidence_summary(df)
    assert first == second


# --- 19. Desempate por número de alumnos y orden curricular -----------------


def test_tiebreak_uses_curriculum_order_via_document_code():
    # Mismo criterio, mismo nº de alumnos y eventos: debe ganar el nivel
    # con código documental anterior (orden curricular), no el orden de
    # inserción ni el alfabético del level_id (que aquí daría el resultado
    # contrario: "types_9" < "variables_2" alfabéticamente).
    df = _df(
        _row(student_id="s1", level_id="variables_2", document_code="2-2", category_id="variables",
             evidence_type="comparison_unavailable", to_attempt_idx=2),
        _row(student_id="s2", level_id="variables_2", document_code="2-2", category_id="variables",
             evidence_type="comparison_unavailable", to_attempt_idx=2),
        _row(student_id="s1", level_id="types_9", document_code="3-9", category_id="types",
             evidence_type="comparison_unavailable", to_attempt_idx=2),
        _row(student_id="s2", level_id="types_9", document_code="3-9", category_id="types",
             evidence_type="comparison_unavailable", to_attempt_idx=2),
    )
    selection = select_categories_and_levels_to_review(df)
    level_ids = [lv["level_id"] for lv in selection["levels"]]
    assert level_ids.index("variables_2") < level_ids.index("types_9")


def test_tiebreak_uses_number_of_unique_students_first():
    df = _df(
        _row(student_id="s1", level_id="loops_1", evidence_type="comparison_unavailable", to_attempt_idx=2),
        _row(student_id="s2", level_id="loops_1", evidence_type="comparison_unavailable", to_attempt_idx=2),
        _row(student_id="s3", level_id="loops_1", evidence_type="comparison_unavailable", to_attempt_idx=2),
        _row(student_id="s1", level_id="loops_9", evidence_type="comparison_unavailable", to_attempt_idx=2),
        _row(student_id="s2", level_id="loops_9", evidence_type="comparison_unavailable", to_attempt_idx=2),
    )
    selection = select_categories_and_levels_to_review(df)
    level_ids = [lv["level_id"] for lv in selection["levels"]]
    assert level_ids.index("loops_1") < level_ids.index("loops_9")


# --- Cobertura de soluciones comparables: numerador y denominador -----------


def test_coverage_summary_has_numerator_and_denominator():
    df = _df(
        _row(student_id="s1", level_id="loops_1", evidence_type="comparison_unavailable"),
        _row(student_id="s2", level_id="loops_2", evidence_type="pre_first_success_change"),
        _row(student_id="s3", level_id="loops_3", evidence_type="repeated_solution_no_change"),
    )
    coverage = build_group_coverage_summary(df)
    assert coverage["total_events"] == 3
    assert coverage["comparison_unavailable_events"] == 1
    assert coverage["comparable_events"] == 2
    assert coverage["comparable_events"] + coverage["comparison_unavailable_events"] == coverage["total_events"]


# --- 21. Numerador y denominador (estructural: nunca solo un porcentaje) ----


def test_pattern_and_level_entries_never_expose_a_bare_percentage():
    df = _df(
        _row(student_id="s1", level_id="loops_1", evidence_type="comparison_unavailable", to_attempt_idx=2),
        _row(student_id="s2", level_id="loops_1", evidence_type="comparison_unavailable", to_attempt_idx=2),
    )
    summary = build_group_evidence_summary(df)
    for pattern in summary["group_patterns"]:
        assert "num_students" in pattern and "num_events" in pattern
        assert not any(key.endswith("_pct") or key.endswith("_percent") for key in pattern)
    for level in summary["levels_to_review"]:
        assert "num_students" in level and "num_events" in level
        assert not any(key.endswith("_pct") or key.endswith("_percent") for key in level)


# --- 22. No se mezclan alumnos, eventos y transiciones -----------------------


def test_students_events_and_transitions_are_tracked_separately():
    df = _df(
        _row(student_id="s1", level_id="variables_7", evidence_type="post_success_retry_improvement",
             from_attempt_idx=1, to_attempt_idx=3, from_success=True, to_success=True),
        _row(student_id="s1", level_id="variables_7", evidence_type="post_success_solution_change",
             from_attempt_idx=1, to_attempt_idx=3, from_success=True, to_success=True),
        _row(student_id="s2", level_id="variables_7", evidence_type="post_success_retry_improvement",
             from_attempt_idx=1, to_attempt_idx=2, from_success=True, to_success=True),
    )
    patterns = build_group_patterns(df)
    matching = next(p for p in patterns if p["pattern_type"] == "post_success_retry")
    assert matching["num_students"] == 2
    assert matching["num_levels"] == 1
    assert matching["num_events"] == 3
    assert matching["num_transitions"] == 2
    # Los tres denominadores son distintos entre si en este escenario.
    assert len({matching["num_students"], matching["num_events"], matching["num_transitions"]}) > 1


# --- 23. Ausencia de lenguaje causal o psicológico ---------------------------


def test_no_forbidden_vocabulary_in_labels_and_interpretations():
    texts = list(_PATTERN_LABELS.values()) + list(_PATTERN_INTERPRETATIONS.values()) + list(_SELECTION_LABELS.values())
    for text in texts:
        lowered = text.lower()
        for term in FORBIDDEN_VOCABULARY:
            assert term not in lowered, f"{text!r} contiene {term!r}"


def test_forbidden_vocabulary_covers_plural_group_phrasing():
    lowered = [t.lower() for t in FORBIDDEN_VOCABULARY]
    for expected in ("comprendieron", "corrigieron sus errores", "dominaron", "tienen dificultad",
                      "cambio permitió superar", "mayoría aprendió"):
        assert any(expected in term for term in lowered), expected


# --- 30. No se usa la señal AHP para seleccionar patrones --------------------


def test_group_selection_does_not_reference_ahp_or_support_signal():
    # No basta con que "ahp" este ausente del codigo fuente: el docstring del
    # modulo lo menciona explicitamente para ACLARAR que no se usa. Lo que
    # de verdad importa es que el CODIGO EJECUTABLE (sin docstrings/comentarios)
    # no llame a ninguna funcion/campo real de la senal de apoyo AHP.
    import src.group_teacher_evidence as gte

    def code_only(func) -> str:
        lines = inspect.getsource(func).splitlines()
        return "\n".join(line for line in lines if not line.strip().startswith(("#", '"""')))

    source = "\n".join([
        code_only(select_categories_and_levels_to_review),
        code_only(build_group_patterns),
        code_only(gte._tiers_for_group),
    ]).lower()
    for forbidden in (
        "senal_apoyo_score", "senal_apoyo_ponderada", "build_support_ahp_weights",
        "build_support_signal_dataset", "ahp_apoyo",
    ):
        assert forbidden not in source


# --- Robustez adicional -------------------------------------------------------


def test_group_summary_handles_all_comparison_unavailable_input():
    df = _df(
        _row(student_id="s1", level_id="loops_1", evidence_type="comparison_unavailable"),
        _row(student_id="s2", level_id="loops_1", evidence_type="comparison_unavailable"),
    )
    summary = build_group_evidence_summary(df)
    assert summary["group_patterns"]
    assert summary["progress_summary"]["num_retry_events"] == 0


def test_group_summary_is_a_plain_dict_of_lists_not_a_dump_of_every_row():
    # 175 filas de evidencia (como en los datos reales) no deben convertirse
    # en 175 elementos del resumen: todo pasa por los limites documentados.
    rows = []
    for i in range(60):
        rows.append(_row(
            student_id=f"s{i % 8}", level_id=f"loops_{i % 10}",
            evidence_type="comparison_unavailable", to_attempt_idx=2 + i,
        ))
    df = _df(*rows)
    summary = build_group_evidence_summary(df)
    assert len(summary["levels_to_review"]) <= MAX_LEVELS_TO_REVIEW
    assert len(summary["categories_to_review"]) <= MAX_CATEGORIES_TO_REVIEW
    assert len(summary["group_patterns"]) <= MAX_GROUP_PATTERNS
    assert len(summary["examples"]) <= MAX_GROUP_EXAMPLES
