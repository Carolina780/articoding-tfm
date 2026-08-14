"""Tests de la capa de evidencias docentes (fase 5 del rediseño hacia

preguntas docentes). Todos los escenarios son sintéticos: no dependen de
`data/raw/traces.json` (esa validación con datos reales es un paso aparte,
fuera de la suite de tests, igual que en las fases 1-4).

La mayoría de los tests construyen directamente filas con la forma exacta
de `solution_diff.TRANSITION_COLUMNS` / `post_success_retries.OUTPUT_COLUMNS`
(en vez de trazas xAPI completas) porque `build_transition_evidence` y
`build_post_success_evidence` consumen esas tablas ya construidas, sin
volver a parsear XML ni reconstruir intentos — exactamente lo que pide el
encargo. El único test que construye trazas xAPI completas es el de
`multiple_completed` (escenario 24), porque ahí lo relevante es comprobar
que la fase 5 no reintroduce por la puerta de atrás algo que las fases 2 y
3 ya excluyen aguas arriba.
"""

from __future__ import annotations

import copy

import pandas as pd
import pytest

from src.articoding_pedagogy import get_level_metadata
from src.post_success_retries import OUTPUT_COLUMNS, find_post_success_retries
from src.solution_diff import TRANSITION_COLUMNS
from src.solution_reconstruction import PROGRESSED
from src.teacher_evidence import (
    EVIDENCE_COLUMNS,
    EVIDENCE_STATUSES,
    EVIDENCE_TYPES,
    FORBIDDEN_VOCABULARY,
    build_post_success_evidence,
    build_teacher_evidence,
    build_transition_evidence,
    get_level_evidence,
    get_student_evidence,
    validate_teacher_evidence,
)
from src.xapi_report import COMPLETED, INIT, prepare_events

from .conftest import events_df, level_event, t

# Nivel real del catálogo pedagógico usado en (casi) todos los escenarios:
# conditionals_3 = código documental 6-3, categoría "Condicionales".
LEVEL_ID = "conditionals_3"
LEVEL_META = get_level_metadata(LEVEL_ID)


def _transition_row(**overrides) -> dict:
    row = {
        "student_id": "s1",
        "level_name": LEVEL_ID,
        "block": "Condicionales",
        "from_attempt_idx": 1,
        "to_attempt_idx": 2,
        "from_success": False,
        "to_success": True,
        "from_timestamp": t(0),
        "to_timestamp": t(5),
        "elapsed_seconds": 300.0,
        "same_session": True,
        "transition_type": "failure_to_success",
        "comparison_available": True,
        "exactly_same": False,
        "structurally_same": False,
        "blocks_before": 3,
        "blocks_after": 4,
        "block_count_delta": 1,
        "block_types_added": [],
        "block_types_removed": [],
        "block_type_count_changes": {},
        "variables_added": [],
        "variables_removed": [],
        "variables_changed": [],
        "literals_added": [],
        "literals_removed": [],
        "field_changes": [],
        "top_level_blocks_before": ["start_start"],
        "top_level_blocks_after": ["start_start"],
        "top_level_delta": 0,
        "depth_before": 1,
        "depth_after": 2,
        "depth_delta": 1,
        "relations_added": [],
        "relations_removed": [],
        "structure_change_category": "block_addition_or_removal",
        "summary_facts": ["Se añadió un bloque de tipo logic_if (condicional: si)."],
        "immediately_precedes_first_success": True,
        "comparison_status": "block_addition_or_removal",
        "limitations": "",
    }
    row.update(overrides)
    return row


def _transitions_df(*rows: dict) -> pd.DataFrame:
    return pd.DataFrame(list(rows), columns=TRANSITION_COLUMNS)


def _retry_row(**overrides) -> dict:
    row = {
        "student_id": "s1",
        "level_name": LEVEL_ID,
        "block": "Condicionales",
        "first_success_attempt_idx": 1,
        "retry_attempt_idx": 2,
        "retry_sequence_number": 1,
        "first_success_timestamp": t(0),
        "retry_timestamp": t(10),
        "elapsed_seconds": 600.0,
        "same_session": False,
        "retry_success": True,
        "first_success_solution_available": True,
        "retry_solution_available": True,
        "first_success_exact_hash": "hashA",
        "retry_exact_hash": "hashA",
        "first_success_structural_hash": "shashA",
        "retry_structural_hash": "shashA",
        "exact_solution_same": True,
        "structural_solution_same": True,
        "solution_change_status": "exactly_same",
        "first_success_steps": 11,
        "retry_steps": 11,
        "steps_delta": 0,
        "first_success_stars": 2,
        "retry_stars": 2,
        "stars_delta": 0,
        "first_success_minimum_steps": True,
        "first_success_special_block": True,
        "first_success_no_hanging_code": False,
        "retry_minimum_steps": True,
        "retry_special_block": True,
        "retry_no_hanging_code": False,
        "minimum_steps_change": "unchanged_true",
        "special_block_change": "unchanged_true",
        "no_hanging_code_change": "unchanged_false",
        "comparison_status": "same",
        "limitations": "",
    }
    row.update(overrides)
    return row


def _retries_df(*rows: dict) -> pd.DataFrame:
    return pd.DataFrame(list(rows), columns=OUTPUT_COLUMNS)


def _one(df: pd.DataFrame, evidence_type: str) -> pd.Series:
    matches = df[df["evidence_type"] == evidence_type]
    assert len(matches) == 1, f"se esperaba exactamente 1 fila {evidence_type!r}, hay {len(matches)}"
    return matches.iloc[0]


# --- 1. Transición fallo -> éxito con bloque añadido ------------------------


def test_failure_to_success_with_block_added():
    df = _transitions_df(_transition_row(
        block_types_added=["logic_if"],
        structure_change_category="block_addition_or_removal",
        summary_facts=["Se añadió un bloque de tipo logic_if (condicional: si)."],
    ))
    evidence = build_transition_evidence(df)
    row = _one(evidence, "pre_first_success_change")
    assert row["level_id"] == LEVEL_ID
    assert row["document_code"] == "6-3"
    assert row["category_name"] == "Condicionales"
    assert "logic_if" in row["technical_block_types"]
    assert "condicional: si" in row["readable_block_labels"]
    assert any("logic_if" in fact for fact in row["observed_facts"])


# --- 2. Transición fallo -> éxito sin ningún cambio --------------------------


def test_failure_to_success_no_change():
    df = _transitions_df(_transition_row(
        exactly_same=True,
        structurally_same=True,
        block_count_delta=0,
        block_types_added=[],
        block_types_removed=[],
        structure_change_category="no_change",
        summary_facts=["El intento repitió exactamente la misma solución (misma estructura, campos y valores; se ignoran identificadores y coordenadas)."],
        comparison_status="no_change",
    ))
    evidence = build_transition_evidence(df)
    row = _one(evidence, "pre_first_success_no_change")
    assert "no permiten conocer por qué se repitió la solución" in " ".join(row["limitations"])
    assert row["teacher_facing_text"]


# --- 3. Transición fallo -> fallo con solución repetida ----------------------


def test_failure_to_failure_repeated_solution():
    df = _transitions_df(_transition_row(
        from_success=False, to_success=False,
        transition_type="failure_to_failure",
        immediately_precedes_first_success=False,
        exactly_same=True, structurally_same=True,
        block_count_delta=0, block_types_added=[], block_types_removed=[],
        structure_change_category="no_change",
        summary_facts=["El intento repitió exactamente la misma solución (misma estructura, campos y valores; se ignoran identificadores y coordenadas)."],
        comparison_status="no_change",
    ))
    evidence = build_transition_evidence(df)
    row = _one(evidence, "repeated_solution_no_change")
    assert bool(row["from_success"]) is False and bool(row["to_success"]) is False
    assert "misma solución" in row["teacher_facing_text"] or "misma solución" in " ".join(row["observed_facts"])


def test_failure_to_failure_with_change_generates_no_evidence():
    # Una transicion fallo->fallo CON cambio, que no precede al primer
    # exito, no esta en el alcance minimo pedido: no debe generar fila.
    df = _transitions_df(_transition_row(
        from_success=False, to_success=False,
        transition_type="failure_to_failure",
        immediately_precedes_first_success=False,
        exactly_same=False, structurally_same=False,
        structure_change_category="content_only_change",
        summary_facts=["Cambió un literal..."],
    ))
    evidence = build_transition_evidence(df)
    assert evidence.empty


# --- 4. Cambio únicamente de literal -----------------------------------------


def test_literal_only_change():
    df = _transitions_df(_transition_row(
        exactly_same=False, structurally_same=True,
        block_count_delta=0, block_types_added=[], block_types_removed=[],
        field_changes=[{"context": "top_level[0]", "block_type": "math_number", "field": "NUM", "before": "3", "after": "5"}],
        structure_change_category="content_only_change",
        summary_facts=["Cambió un literal en un bloque de tipo math_number (número): de '3' a '5'."],
    ))
    evidence = build_transition_evidence(df)
    row = _one(evidence, "pre_first_success_change")
    assert row["technical_block_types"] == []
    assert any("literal" in fact for fact in row["observed_facts"])


# --- 5. Cambio de variable ----------------------------------------------------


def test_variable_rename_change():
    df = _transitions_df(_transition_row(
        exactly_same=False, structurally_same=True,
        block_count_delta=0, block_types_added=[], block_types_removed=[],
        variables_changed=[("contador", "i")],
        field_changes=[{"context": "top_level[0]", "block_type": "variables_get", "field": "VAR", "before": "contador", "after": "i"}],
        structure_change_category="content_only_change",
        summary_facts=["Cambió el nombre de una variable: de 'contador' a 'i'."],
    ))
    evidence = build_transition_evidence(df)
    row = _one(evidence, "pre_first_success_change")
    assert any("variable" in fact for fact in row["observed_facts"])


# --- 6. Reorganización estructural -------------------------------------------


def test_structural_reorganization():
    df = _transitions_df(_transition_row(
        exactly_same=False, structurally_same=False,
        block_count_delta=0, block_types_added=[], block_types_removed=[],
        structure_change_category="structural_reorganization",
        summary_facts=["La estructura del árbol de bloques cambió, con el mismo conjunto de tipos de bloque."],
    ))
    evidence = build_transition_evidence(df)
    row = _one(evidence, "pre_first_success_change")
    assert any("estructura" in fact for fact in row["observed_facts"])


# --- 7. Comparación no disponible --------------------------------------------


def test_comparison_unavailable_pre_first_success():
    df = _transitions_df(_transition_row(
        comparison_available=False, exactly_same=None, structurally_same=None,
        blocks_before=None, blocks_after=None, block_count_delta=None,
        top_level_blocks_before=[], top_level_blocks_after=[], top_level_delta=None,
        depth_before=None, depth_after=None, depth_delta=None,
        structure_change_category="comparison_unavailable",
        summary_facts=["No se puede comparar: solución del intento de origen no disponible o no interpretable."],
        comparison_status="comparison_unavailable",
        limitations="solución del intento de origen no disponible o no interpretable",
    ))
    evidence = build_transition_evidence(df)
    row = _one(evidence, "comparison_unavailable")
    assert row["evidence_status"] == "comparison_unavailable"
    assert row["technical_block_types"] == []


# --- 8. Reintento posterior con aumento de estrellas -------------------------


def test_post_success_retry_star_increase():
    df = _retries_df(_retry_row(
        retry_success=True,
        first_success_stars=2, retry_stars=3, stars_delta=1,
        comparison_status="increase",
        no_hanging_code_change="gained",
        first_success_no_hanging_code=False, retry_no_hanging_code=True,
        solution_change_status="different_structure",
    ))
    evidence = build_post_success_evidence(df)
    row = _one(evidence, "post_success_retry_improvement")
    assert any("estrellas" in fact for fact in row["observed_facts"])
    assert "intención del alumno" in " ".join(row["limitations"])


# --- 9. Reintento posterior con reducción de pasos ---------------------------


def test_post_success_retry_steps_reduced():
    df = _retries_df(_retry_row(
        retry_success=True,
        first_success_steps=11, retry_steps=9, steps_delta=-2,
        first_success_stars=2, retry_stars=2, stars_delta=0, comparison_status="same",
        solution_change_status="same_structure_different_content",
    ))
    evidence = build_post_success_evidence(df)
    row = _one(evidence, "post_success_retry_improvement")
    facts_joined = " ".join(row["observed_facts"])
    assert "de 11 a 9" in facts_joined


# --- 10. Reintento posterior con mismo resultado -----------------------------


def test_post_success_retry_same_result():
    df = _retries_df(_retry_row(
        retry_success=True,
        first_success_steps=11, retry_steps=11, steps_delta=0,
        first_success_stars=2, retry_stars=2, stars_delta=0, comparison_status="same",
        solution_change_status="different_structure",
    ))
    evidence = build_post_success_evidence(df)
    row = _one(evidence, "post_success_retry_same_result")
    assert bool(row["to_success"]) is True


# --- 11. Reintento fallido después del éxito ---------------------------------


def test_post_success_retry_failed():
    df = _retries_df(_retry_row(
        retry_success=False,
        first_success_steps=11, retry_steps=None, steps_delta=None,
        first_success_stars=2, retry_stars=None, stars_delta=None, comparison_status="comparison_unavailable",
        solution_change_status="different_structure",
        limitations="el reintento no tiene éxito registrado: no se comparan pasos ni estrellas de forma significativa",
    ))
    evidence = build_post_success_evidence(df)
    row = _one(evidence, "post_success_retry_failed")
    assert bool(row["to_success"]) is False
    assert "no se interpreta como retroceso" in " ".join(row["limitations"])
    # No se inventan estrellas ni pasos para un reintento fallido.
    assert not any("estrellas" in fact for fact in row["observed_facts"])
    assert not any("pasos" in fact for fact in row["observed_facts"])


# --- 12. Solución exactamente igual después del éxito ------------------------


def test_post_success_solution_exactly_same():
    df = _retries_df(_retry_row(solution_change_status="exactly_same"))
    evidence = build_post_success_evidence(df)
    row = _one(evidence, "post_success_solution_change")
    assert "exactamente igual" in " ".join(row["observed_facts"])


# --- 13. Solución estructuralmente diferente después del éxito ---------------


def test_post_success_solution_different_structure():
    df = _retries_df(_retry_row(solution_change_status="different_structure"))
    evidence = build_post_success_evidence(df)
    row = _one(evidence, "post_success_solution_change")
    assert "estructura distinta" in " ".join(row["observed_facts"])


def test_post_success_solution_same_structure_different_content():
    df = _retries_df(_retry_row(solution_change_status="same_structure_different_content"))
    evidence = build_post_success_evidence(df)
    row = _one(evidence, "post_success_solution_change")
    assert "contenido distinto" in " ".join(row["observed_facts"])


def test_post_success_solution_comparison_unavailable():
    df = _retries_df(_retry_row(solution_change_status="comparison_unavailable"))
    evidence = build_post_success_evidence(df)
    matching = evidence[
        (evidence["evidence_type"] == "comparison_unavailable")
        & (evidence["observed_facts"].apply(lambda facts: any("Comparación de solución" in f for f in facts)))
    ]
    assert len(matching) == 1


def test_post_success_retry_regression():
    df = _retries_df(_retry_row(
        retry_success=True,
        first_success_stars=3, retry_stars=2, stars_delta=-1, comparison_status="decrease",
        minimum_steps_change="lost", first_success_minimum_steps=True, retry_minimum_steps=False,
        solution_change_status="different_structure",
    ))
    evidence = build_post_success_evidence(df)
    row = _one(evidence, "post_success_retry_regression")
    assert any("pasó de cumplido a no cumplido" in fact for fact in row["observed_facts"])


# --- 14. Uso correcto del contexto de categoría ------------------------------


def test_pedagogical_context_uses_category_level_framing():
    df = _transitions_df(_transition_row())
    evidence = build_transition_evidence(df)
    row = evidence.iloc[0]
    assert "categoría Condicionales" in row["pedagogical_context"]
    assert "La categoría trabaja:" in row["pedagogical_context"]
    assert row["category_id"] == "conditionals"
    assert row["main_concept"] == LEVEL_META["main_concept"]


# --- 15. No atribuir un objetivo de categoría como objetivo específico del nivel


def test_pedagogical_context_never_claims_level_specific_objective():
    df = _transitions_df(_transition_row())
    evidence = build_transition_evidence(df)
    for _, row in evidence.iterrows():
        assert "este nivel enseña" not in row["pedagogical_context"].lower()
        assert "el objetivo de este nivel es" not in row["pedagogical_context"].lower()
        assert "este nivel enseña" not in row["teacher_facing_text"].lower()


# --- 16. special_block=null no genera información inventada ------------------


def test_special_block_null_does_not_leak_into_pedagogical_context():
    assert LEVEL_META["special_block"] is None
    df = _transitions_df(_transition_row())
    evidence = build_transition_evidence(df)
    row = evidence.iloc[0]
    assert "bloque especial" not in row["pedagogical_context"].lower()

    # En cambio, un criterio de estrella REAL (dato de xAPI, no del
    # catálogo) sí puede mencionarse: no es el mismo dato.
    retries = _retries_df(_retry_row(
        retry_success=True, special_block_change="gained",
        first_success_special_block=False, retry_special_block=True,
        first_success_stars=2, retry_stars=3, stars_delta=1, comparison_status="increase",
    ))
    post_evidence = build_post_success_evidence(retries)
    result_row = _one(post_evidence, "post_success_retry_improvement")
    assert any("uso del bloque especial" in fact for fact in result_row["observed_facts"])


# --- 17. Tipo técnico desconocido se conserva sin traducción inventada ------


def test_unknown_block_type_kept_as_is():
    df = _transitions_df(_transition_row(
        block_types_added=["some_unknown_future_block"],
        structure_change_category="block_addition_or_removal",
        summary_facts=["Se añadió un bloque de tipo some_unknown_future_block (some_unknown_future_block)."],
    ))
    evidence = build_transition_evidence(df)
    row = evidence.iloc[0]
    assert "some_unknown_future_block" in row["technical_block_types"]
    assert "some_unknown_future_block" in row["readable_block_labels"]


# --- 18. source_fields contiene los campos utilizados ------------------------


def test_source_fields_reflect_fields_actually_used():
    df = _transitions_df(_transition_row(block_types_added=["logic_if"]))
    evidence = build_transition_evidence(df)
    row = evidence.iloc[0]
    assert "block_types_added" in row["source_fields"]
    assert "structure_change_category" in row["source_fields"]
    assert "catalog.category_name" in row["source_fields"]


# --- 19. No existen evidencias sin evidence_status ---------------------------


def test_no_evidence_without_evidence_status():
    transitions = _transitions_df(
        _transition_row(),
        _transition_row(exactly_same=True, structure_change_category="no_change", summary_facts=["igual"]),
    )
    retries = _retries_df(_retry_row())
    evidence = pd.concat(
        [build_transition_evidence(transitions), build_post_success_evidence(retries)],
        ignore_index=True,
    )
    assert evidence["evidence_status"].notna().all()
    assert evidence["evidence_status"].isin(EVIDENCE_STATUSES).all()


# --- 20. No aparece vocabulario causal, psicológico o evaluativo ------------


def test_no_forbidden_vocabulary_in_generated_evidence():
    transitions = _transitions_df(
        _transition_row(),
        _transition_row(from_attempt_idx=2, to_attempt_idx=3, exactly_same=True, structure_change_category="no_change", summary_facts=["igual"]),
    )
    retries = _retries_df(
        _retry_row(),
        _retry_row(retry_attempt_idx=3, retry_success=False, solution_change_status="comparison_unavailable"),
    )
    evidence = pd.concat(
        [build_transition_evidence(transitions), build_post_success_evidence(retries)],
        ignore_index=True,
    )
    problems = validate_teacher_evidence(evidence)
    assert problems == []


def test_validate_teacher_evidence_detects_injected_forbidden_vocabulary():
    df = _transitions_df(_transition_row())
    evidence = build_transition_evidence(df)
    evidence.loc[0, "teacher_facing_text"] = "El alumno comprendió los condicionales."
    problems = validate_teacher_evidence(evidence)
    assert any("prohibido" in p for p in problems)


def test_forbidden_vocabulary_list_matches_the_brief():
    # No hace falta que sea literal palabra por palabra, pero sí que cubra
    # cada concepto explícitamente prohibido por el encargo.
    lowered = [term.lower() for term in FORBIDDEN_VOCABULARY]
    for expected_substring in [
        "comprendió", "corrigió su error", "se dio cuenta", "dominó",
        "tiene dificultad", "solución incorrecta", "solución correcta",
        "gracias a este cambio", "mejor solución", "solución óptima",
    ]:
        assert any(expected_substring in term for term in lowered), expected_substring


# --- 21. Generación determinista ante la misma entrada -----------------------


def test_deterministic_generation():
    df = _transitions_df(_transition_row())
    first = build_transition_evidence(df).to_dict("records")
    second = build_transition_evidence(df).to_dict("records")
    assert first == second

    retries = _retries_df(_retry_row())
    first_r = build_post_success_evidence(retries).to_dict("records")
    second_r = build_post_success_evidence(retries).to_dict("records")
    assert first_r == second_r


# --- 22. Las consultas no modifican las evidencias originales ---------------


def test_get_student_evidence_returns_independent_copy():
    df = _transitions_df(_transition_row())
    evidence = build_transition_evidence(df)
    original_facts = copy.deepcopy(evidence.iloc[0]["observed_facts"])

    queried = get_student_evidence("s1", evidence)
    queried.loc[0, "observed_facts"].append("HECHO INVENTADO")
    queried.loc[0, "limitations"].append("LIMITACION INVENTADA")

    assert evidence.iloc[0]["observed_facts"] == original_facts
    assert "HECHO INVENTADO" not in evidence.iloc[0]["observed_facts"]


def test_get_level_evidence_returns_independent_copy():
    df = _transitions_df(_transition_row())
    evidence = build_transition_evidence(df)

    queried = get_level_evidence("s1", LEVEL_ID, evidence)
    queried.loc[0, "source_fields"].append("CAMPO_INVENTADO")

    assert "CAMPO_INVENTADO" not in evidence.iloc[0]["source_fields"]


# --- 23. IDs de nivel inexistentes producen un error claro -------------------


def test_get_level_evidence_unknown_level_raises_clear_error():
    df = _transitions_df(_transition_row())
    evidence = build_transition_evidence(df)
    with pytest.raises(KeyError, match="no_existe_este_nivel"):
        get_level_evidence("s1", "no_existe_este_nivel", evidence)


# --- 24. multiple_completed no genera evidencias falsas ----------------------


def test_multiple_completed_does_not_generate_evidence():
    events = [
        level_event("a0", "loops_1", INIT, t(0)),
        level_event(
            "a0", "loops_1", PROGRESSED, t(1),
            extensions={"code": '<xml><variables/><block type="start_start" id="s1"/></xml>'},
        ),
        level_event(
            "a0", "loops_1", COMPLETED, t(2), success=True,
            extensions={"minimum_steps": True, "special_block": True, "no_hanging_code": True, "steps": 5},
        ),
        # Segundo completed SIN nuevo initialized: multiple_completed, no debe
        # generar ninguna evidencia (ni de transición ni de reintento).
        level_event(
            "a0", "loops_1", COMPLETED, t(3), success=True,
            extensions={"minimum_steps": True, "special_block": True, "no_hanging_code": True, "steps": 5},
        ),
    ]
    df = prepare_events(events_df(events))
    evidence = build_teacher_evidence(df)
    assert evidence.empty


# --- 25. No se duplican evidencias para una misma transición o reintento ----


def test_no_duplicate_evidence_for_the_same_transition_or_retry():
    transitions = _transitions_df(_transition_row())
    retries = _retries_df(_retry_row())
    evidence = pd.concat(
        [build_transition_evidence(transitions), build_post_success_evidence(retries)],
        ignore_index=True,
    )
    problems = validate_teacher_evidence(evidence)
    assert not any("duplicada" in p for p in problems)

    keys = list(zip(
        evidence["student_id"], evidence["level_id"],
        evidence["from_attempt_idx"], evidence["to_attempt_idx"], evidence["evidence_type"],
    ))
    assert len(keys) == len(set(keys))

    # El reintento SÍ genera 2 filas (resultado + cambio de solución), y eso
    # es correcto: distinto evidence_type, no es una duplicación.
    retry_rows = evidence[
        (evidence["student_id"] == "s1") & (evidence["level_id"] == LEVEL_ID)
        & (evidence["from_attempt_idx"] == 1) & (evidence["to_attempt_idx"] == 2)
        & (evidence["evidence_type"] != "pre_first_success_change")
    ]
    assert len(retry_rows) == 2
    assert set(retry_rows["evidence_type"]) == {"post_success_retry_same_result", "post_success_solution_change"}


# --- Cobertura estructural adicional -----------------------------------------


def test_evidence_columns_and_types_are_exactly_as_documented():
    df = _transitions_df(_transition_row())
    evidence = build_transition_evidence(df)
    assert list(evidence.columns) == EVIDENCE_COLUMNS
    assert set(EVIDENCE_TYPES) >= {
        "pre_first_success_change", "pre_first_success_no_change",
        "post_success_retry_improvement", "post_success_retry_same_result",
        "post_success_retry_failed", "post_success_solution_change",
        "comparison_unavailable",
    }


def test_build_teacher_evidence_empty_input_returns_empty_frame_with_columns():
    empty_transitions = _transitions_df()
    empty_retries = _retries_df()
    assert build_transition_evidence(empty_transitions).empty
    assert build_post_success_evidence(empty_retries).empty
    assert list(build_transition_evidence(empty_transitions).columns) == EVIDENCE_COLUMNS


def test_validate_teacher_evidence_flags_missing_columns():
    problems = validate_teacher_evidence(pd.DataFrame({"student_id": ["s1"]}))
    assert any("faltan columnas" in p for p in problems)


def test_whole_number_floats_are_formatted_without_decimal():
    # pandas convierte columnas int con algun None mezclado (reintentos sin
    # pasos/estrellas) a float64 completo; 7 llega como 7.0 y no debe verse
    # asi en el texto docente (ver _fmt_number).
    df = _retries_df(_retry_row(
        retry_success=True,
        first_success_steps=11.0, retry_steps=9.0, steps_delta=-2.0,
        first_success_stars=2.0, retry_stars=3.0, stars_delta=1.0,
        comparison_status="increase",
    ))
    evidence = build_post_success_evidence(df)
    row = _one(evidence, "post_success_retry_improvement")
    facts_joined = " ".join(row["observed_facts"])
    assert "de 11 a 9." in facts_joined
    assert "de 2 a 3." in facts_joined
    assert "11.0" not in facts_joined
    assert "9.0" not in facts_joined


def test_unknown_level_in_transition_produces_null_catalog_fields_not_invented_ones():
    df = _transitions_df(_transition_row(level_name="no_existe_nivel_xyz"))
    evidence = build_transition_evidence(df)
    row = evidence.iloc[0]
    assert row["document_code"] is None
    assert row["category_name"] is None
    assert row["pedagogical_context"] is None
    assert any("no está presente en el catálogo" in lim for lim in row["limitations"])
