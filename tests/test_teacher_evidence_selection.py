"""Tests de la selección determinista de contenido docente para el informe

individual (fase 6). Todos los escenarios son sintéticos: construyen
directamente filas con la forma de `src/teacher_evidence.py` (mismas
columnas que `EVIDENCE_COLUMNS`), sin pasar por trazas xAPI completas, igual
que hacen las fases anteriores para aislar la lógica de selección de la
reconstrucción de intentos.
"""

from __future__ import annotations

import copy

import pandas as pd
import pytest

from src.teacher_evidence import EVIDENCE_COLUMNS, FORBIDDEN_VOCABULARY
from src.teacher_evidence_selection import (
    MAX_LEVELS_TO_REVIEW,
    MAX_PROCESS_EVIDENCES,
    MIN_PROCESS_EVIDENCES,
    build_report_evidence_selection,
    select_levels_to_review,
    select_process_evidences,
    select_progress_observed,
)

STUDENT = "s1"


def _row(**overrides) -> dict:
    base = {
        "student_id": STUDENT,
        "level_id": "conditionals_3",
        "document_code": "6-3",
        "level_title": "Movimiento por partes",
        "category_id": "conditionals",
        "category_name": "Condicionales",
        "main_concept": "Condicionales (si / si-no)",
        "evidence_type": "pre_first_success_change",
        "from_attempt_idx": 1,
        "to_attempt_idx": 2,
        "from_success": False,
        "to_success": True,
        "timestamp": None,
        "same_session": True,
        "elapsed_seconds": 120.0,
        "observed_facts": ["Intento 1 (fallo) → intento 2 (éxito)."],
        "pedagogical_context": "El nivel «Movimiento por partes» pertenece a la categoría Condicionales.",
        "teacher_facing_text": "Intento 1 (fallo) → intento 2 (éxito). La categoría trabaja: Condicionales.",
        "technical_block_types": [],
        "readable_block_labels": [],
        "source_fields": ["from_attempt_idx"],
        "evidence_status": "partially_available",
        "limitations": ["El objetivo documentado corresponde al nivel de categoría."],
    }
    base.update(overrides)
    return base


def _df(*rows: dict) -> pd.DataFrame:
    return pd.DataFrame(list(rows), columns=EVIDENCE_COLUMNS)


# --- Selección de niveles para revisar ---------------------------------------


def test_comparison_unavailable_with_several_attempts_selects_level():
    df = _df(_row(level_id="loops_5", evidence_type="comparison_unavailable"))
    selected = select_levels_to_review(df, STUDENT, level_attempts={"loops_5": 4})
    assert len(selected) == 1
    assert selected[0]["level_id"] == "loops_5"
    assert "solución comparable" in selected[0]["reason"]


def test_comparison_unavailable_with_few_attempts_is_not_selected_by_that_criterion():
    df = _df(_row(level_id="loops_5", evidence_type="comparison_unavailable"))
    selected = select_levels_to_review(df, STUDENT, level_attempts={"loops_5": 1})
    assert selected == []


def test_repeated_solution_before_success_selects_level():
    df = _df(_row(level_id="types_2", evidence_type="pre_first_success_no_change"))
    selected = select_levels_to_review(df, STUDENT)
    assert len(selected) == 1
    assert "repetición" in selected[0]["reason"] or "soluciones consecutivas iguales" in selected[0]["reason"]


def test_change_immediately_before_success_selects_level():
    df = _df(_row(level_id="variables_4", evidence_type="pre_first_success_change"))
    selected = select_levels_to_review(df, STUDENT)
    assert len(selected) == 1
    assert "cambió inmediatamente antes" in selected[0]["reason"]


def test_failed_retry_after_success_selects_level():
    df = _df(_row(
        level_id="loops_8", evidence_type="post_success_retry_failed",
        from_attempt_idx=1, to_attempt_idx=3, from_success=True, to_success=False,
    ))
    selected = select_levels_to_review(df, STUDENT)
    assert len(selected) == 1
    assert "no tuvo éxito" in selected[0]["reason"]


def test_max_three_levels_to_review():
    rows = [
        _row(level_id=f"loops_{i}", evidence_type="pre_first_success_change", from_attempt_idx=1, to_attempt_idx=2)
        for i in range(1, 6)
    ]
    df = _df(*rows)
    selected = select_levels_to_review(df, STUDENT)
    assert len(selected) <= MAX_LEVELS_TO_REVIEW
    assert len(selected) == 3


def test_levels_to_review_priority_ordering():
    """Un nivel con comparación no disponible (prioridad 1) debe salir antes

    que uno con solo un cambio antes del éxito (prioridad 3), incluso
    aunque ambos aparezcan en el mismo dataset."""
    df = _df(
        _row(level_id="loops_9", evidence_type="pre_first_success_change"),
        _row(level_id="loops_1", evidence_type="comparison_unavailable"),
    )
    selected = select_levels_to_review(df, STUDENT, level_attempts={"loops_1": 5})
    assert selected[0]["level_id"] == "loops_1"


def test_levels_to_review_reason_is_traceable_to_related_evidence():
    df = _df(_row(level_id="conditionals_3", evidence_type="pre_first_success_change"))
    selected = select_levels_to_review(df, STUDENT)
    row = selected[0]
    assert row["related_evidence_keys"]
    key = row["related_evidence_keys"][0]
    assert key == (STUDENT, "conditionals_3", 1, 2, "pre_first_success_change")
    assert row["matched_criteria"] == ["change_immediately_before_success"]
    assert row["limitations"]


def test_levels_to_review_no_evidence_returns_empty_list():
    df = _df()
    assert select_levels_to_review(df, STUDENT) == []


def test_improvement_alone_is_a_low_priority_reason_not_an_alert():
    # Una mejora aislada SI puede justificar revisar un nivel (prioridad 5,
    # la mas baja), pero el texto no debe sonar a alerta.
    df = _df(_row(
        level_id="variables_7", evidence_type="post_success_retry_improvement",
        from_attempt_idx=1, to_attempt_idx=3, from_success=True, to_success=True,
        observed_facts=["El número de pasos pasó de 11 a 9."],
    ))
    selected = select_levels_to_review(df, STUDENT)
    assert len(selected) == 1
    reason = selected[0]["reason"].lower()
    for forbidden in ("error", "mal", "problema", "dificultad"):
        assert forbidden not in reason


# --- Selección de evidencias del proceso -------------------------------------


def test_process_evidences_between_two_and_four():
    rows = [
        _row(level_id="loops_1", evidence_type="pre_first_success_change"),
        _row(level_id="loops_2", evidence_type="pre_first_success_no_change"),
        _row(level_id="loops_3", evidence_type="comparison_unavailable"),
        _row(level_id="loops_4", evidence_type="post_success_retry_failed", from_attempt_idx=1, to_attempt_idx=3, from_success=True, to_success=False),
        _row(level_id="loops_5", evidence_type="pre_first_success_change"),
    ]
    df = _df(*rows)
    selected = select_process_evidences(df, STUDENT)
    assert MIN_PROCESS_EVIDENCES <= len(selected) <= MAX_PROCESS_EVIDENCES
    assert len(selected) == 4


def test_process_evidences_exclude_improvement_types():
    df = _df(_row(
        level_id="variables_7", evidence_type="post_success_retry_improvement",
        from_attempt_idx=1, to_attempt_idx=3, from_success=True, to_success=True,
    ))
    selected = select_process_evidences(df, STUDENT)
    assert selected == []


def test_process_evidences_diversity_across_levels():
    rows = [
        _row(level_id="loops_1", evidence_type="pre_first_success_change", to_attempt_idx=2),
        _row(level_id="loops_1", evidence_type="comparison_unavailable", from_attempt_idx=3, to_attempt_idx=4),
        _row(level_id="loops_2", evidence_type="pre_first_success_no_change"),
    ]
    df = _df(*rows)
    selected = select_process_evidences(df, STUDENT, max_evidences=2)
    levels = {row["level_id"] for row in selected}
    assert len(levels) == 2, "con alternativas disponibles, no deben repetirse niveles"


def test_process_evidences_diversity_falls_back_when_no_alternative():
    rows = [
        _row(level_id="loops_1", evidence_type="comparison_unavailable", to_attempt_idx=2),
        _row(level_id="loops_1", evidence_type="pre_first_success_change", from_attempt_idx=3, to_attempt_idx=4),
    ]
    df = _df(*rows)
    selected = select_process_evidences(df, STUDENT, max_evidences=2)
    assert len(selected) == 2
    assert {row["level_id"] for row in selected} == {"loops_1"}


def test_process_evidences_respects_exclude_keys():
    row = _row(level_id="loops_1", evidence_type="pre_first_success_change")
    df = _df(row)
    key = (STUDENT, "loops_1", 1, 2, "pre_first_success_change")
    selected = select_process_evidences(df, STUDENT, exclude_keys={key})
    assert selected == []


# --- Selección de progreso observado -----------------------------------------


def test_progress_observed_includes_star_improvement():
    df = _df(_row(
        level_id="variables_7", evidence_type="post_success_retry_improvement",
        from_attempt_idx=1, to_attempt_idx=3, from_success=True, to_success=True,
        observed_facts=["El número de estrellas pasó de 2 a 3."],
    ))
    selected = select_progress_observed(df, STUDENT)
    assert len(selected) == 1
    assert selected[0]["evidence_type"] == "post_success_retry_improvement"


def test_progress_observed_includes_steps_reduction():
    df = _df(_row(
        level_id="variables_7", evidence_type="post_success_retry_improvement",
        from_attempt_idx=1, to_attempt_idx=3, from_success=True, to_success=True,
        observed_facts=["El número de pasos pasó de 11 a 9."],
    ))
    selected = select_progress_observed(df, STUDENT)
    assert len(selected) == 1
    assert "de 11 a 9" in " ".join(selected[0]["observed_facts"])


def test_progress_observed_excludes_failed_retries_and_regressions():
    df = _df(
        _row(level_id="loops_8", evidence_type="post_success_retry_failed", from_attempt_idx=1, to_attempt_idx=3, from_success=True, to_success=False),
        _row(level_id="loops_9", evidence_type="post_success_retry_regression", from_attempt_idx=1, to_attempt_idx=3, from_success=True, to_success=True),
    )
    selected = select_progress_observed(df, STUDENT)
    assert selected == []


def test_a_post_success_improvement_never_appears_in_levels_to_review_alone_as_an_alert_word():
    """Escenario 8 del encargo: una mejora posterior al exito debe aparecer

    como progreso, no como alerta. No comprobamos que el nivel NUNCA pueda
    aparecer en "niveles para revisar" (esta permitido con prioridad baja),
    sino que su presencia en progreso_observado esta garantizada y su
    "reason" en niveles_para_revisar (si aparece) no usa lenguaje de alerta."""
    df = _df(_row(
        level_id="variables_7", evidence_type="post_success_retry_improvement",
        from_attempt_idx=1, to_attempt_idx=3, from_success=True, to_success=True,
        observed_facts=["El número de pasos pasó de 11 a 9."],
    ))
    progreso = select_progress_observed(df, STUDENT)
    assert len(progreso) == 1
    niveles = select_levels_to_review(df, STUDENT)
    if niveles:
        assert "alerta" not in niveles[0]["reason"].lower()
        assert "problema" not in niveles[0]["reason"].lower()


# --- Orquestación: sin evidencias repetidas entre secciones ------------------


def test_build_report_evidence_selection_has_no_repeated_evidence_across_sections():
    rows = [
        _row(level_id="loops_1", evidence_type="pre_first_success_change"),
        _row(level_id="loops_2", evidence_type="pre_first_success_no_change"),
        _row(
            level_id="variables_7", evidence_type="post_success_retry_improvement",
            from_attempt_idx=1, to_attempt_idx=3, from_success=True, to_success=True,
        ),
        _row(
            level_id="variables_7", evidence_type="post_success_solution_change",
            from_attempt_idx=1, to_attempt_idx=3, from_success=True, to_success=True,
        ),
    ]
    df = _df(*rows)
    selection = build_report_evidence_selection(df, STUDENT)
    evidencia_keys = {
        (STUDENT, r["level_id"], r["from_attempt_idx"], r["to_attempt_idx"], r["evidence_type"])
        for r in selection["evidencias_del_proceso"]
    }
    progreso_keys = {
        (STUDENT, r["level_id"], r["from_attempt_idx"], r["to_attempt_idx"], r["evidence_type"])
        for r in selection["progreso_observado"]
    }
    assert evidencia_keys.isdisjoint(progreso_keys)


def test_build_report_evidence_selection_student_without_evidence():
    df = _df()
    selection = build_report_evidence_selection(df, "alumno_sin_datos")
    assert selection == {
        "niveles_para_revisar": [],
        "evidencias_del_proceso": [],
        "progreso_observado": [],
    }


# --- Determinismo -------------------------------------------------------------


def test_deterministic_selection():
    rows = [
        _row(level_id="loops_1", evidence_type="pre_first_success_change"),
        _row(level_id="loops_2", evidence_type="pre_first_success_no_change"),
        _row(level_id="loops_3", evidence_type="comparison_unavailable"),
        _row(
            level_id="variables_7", evidence_type="post_success_retry_improvement",
            from_attempt_idx=1, to_attempt_idx=3, from_success=True, to_success=True,
        ),
    ]
    df = _df(*rows)
    first = build_report_evidence_selection(df, STUDENT, level_attempts={"loops_3": 5})
    second = build_report_evidence_selection(df, STUDENT, level_attempts={"loops_3": 5})
    assert first == second


# --- Vocabulario prohibido -----------------------------------------------------


def test_reason_templates_contain_no_forbidden_vocabulary():
    from src.teacher_evidence_selection import _REASON_TEMPLATES

    for text in _REASON_TEMPLATES.values():
        lowered = text.lower()
        for term in FORBIDDEN_VOCABULARY:
            assert term not in lowered, f"{text!r} contiene {term!r}"


# --- special_block=null no produce contenido inventado ------------------------


def test_special_block_null_not_referenced_in_reasons():
    df = _df(_row(level_id="conditionals_3", evidence_type="pre_first_success_change"))
    selected = select_levels_to_review(df, STUDENT)
    assert "bloque especial" not in selected[0]["reason"].lower()


# --- Copias independientes (no se muta la evidencia original) ----------------


def test_selection_does_not_mutate_the_original_dataframe():
    df = _df(_row(level_id="loops_1", evidence_type="pre_first_success_change"))
    original_facts = copy.deepcopy(df.loc[0, "observed_facts"])
    selected = select_process_evidences(df, STUDENT)
    selected[0]["observed_facts"].append("HECHO INVENTADO")
    assert df.loc[0, "observed_facts"] == original_facts
