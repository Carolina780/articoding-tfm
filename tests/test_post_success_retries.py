"""Tests de los reintentos posteriores al primer éxito (fase 2 del

rediseño hacia preguntas docentes). Todos los escenarios son sintéticos:
no dependen de `data/raw/traces.json`.

Ningún test de este archivo comprueba diff de bloques, comparación con el
solucionario, similitud entre alumnos, cambios en informes/recomendaciones
ni integración con el LLM: todo eso queda fuera de esta fase.
"""

from __future__ import annotations

import pandas as pd

from src.post_success_retries import find_post_success_retries
from src.solution_reconstruction import PROGRESSED
from src.xapi_report import COMPLETED, INIT, prepare_events

from .conftest import events_df, level_event, session_event, t

SOLUTION_A = '<xml><variables/><block type="start_start" id="s1"/></xml>'
SOLUTION_A_RENAMED_ID = '<xml><variables/><block type="start_start" id="different_id"/></xml>'
SOLUTION_B_STRUCTURAL = (
    '<xml><variables><variable id="v1">x</variable></variables>'
    '<block type="start_start" id="s1"><next>'
    '<block type="text" id="t1"><field name="TEXT">hola</field></block>'
    '</next></block></xml>'
)
SOLUTION_B_RENAMED = (
    '<xml><variables><variable id="v2">y</variable></variables>'
    '<block type="start_start" id="s2"><next>'
    '<block type="text" id="t2"><field name="TEXT">adios</field></block>'
    '</next></block></xml>'
)
SOLUTION_C_DIFFERENT_STRUCTURE = (
    '<xml><variables/>'
    '<block type="start_start" id="s3"/>'
    '<block type="text" id="t3"><field name="TEXT">suelto</field></block>'
    '</xml>'
)

ALL_THREE_STARS = {"minimum_steps": True, "special_block": True, "no_hanging_code": True, "steps": 5}
TWO_STARS = {"minimum_steps": True, "special_block": True, "no_hanging_code": False, "steps": 7}


def _reconstruct(events: list[dict]) -> pd.DataFrame:
    df = prepare_events(events_df(events))
    return find_post_success_retries(df)


def _success_ext(code: str, **quality: object) -> dict:
    ext = {"code": code}
    ext.update(quality)
    return ext


# --- Escenario 1: nivel sin reintentos posteriores al éxito ---


def test_no_retries_after_the_only_success():
    events = [
        level_event("a0", "loops_1", INIT, t(0)),
        level_event("a0", "loops_1", PROGRESSED, t(1), extensions={"code": SOLUTION_A}),
        level_event("a0", "loops_1", COMPLETED, t(2), success=True, extensions=ALL_THREE_STARS),
    ]
    result = _reconstruct(events)
    assert result.empty


# --- Escenario 2: reintento exitoso en la misma sesión ---


def test_successful_retry_in_the_same_session():
    events = [
        session_event("a0", INIT, t(-1)),
        level_event("a0", "loops_1", INIT, t(0)),
        level_event("a0", "loops_1", PROGRESSED, t(1), extensions={"code": SOLUTION_A}),
        level_event("a0", "loops_1", COMPLETED, t(2), success=True, extensions=TWO_STARS),
        level_event("a0", "loops_1", INIT, t(3)),
        level_event("a0", "loops_1", PROGRESSED, t(4), extensions={"code": SOLUTION_B_STRUCTURAL}),
        level_event("a0", "loops_1", COMPLETED, t(5), success=True, extensions=ALL_THREE_STARS),
    ]
    result = _reconstruct(events)
    assert len(result) == 1
    row = result.iloc[0]
    assert row["student_id"] == "a0"
    assert row["level_name"] == "loops_1"
    assert row["block"] == "Bucles"
    assert row["same_session"]
    assert row["retry_success"]
    assert row["elapsed_seconds"] == 180.0  # t(5) - t(2), en segundos


# --- Escenario 3: reintento exitoso en otra sesión ---


def test_successful_retry_in_a_different_session():
    events = [
        session_event("a0", INIT, t(-1)),
        level_event("a0", "loops_1", INIT, t(0)),
        level_event("a0", "loops_1", PROGRESSED, t(1), extensions={"code": SOLUTION_A}),
        level_event("a0", "loops_1", COMPLETED, t(2), success=True, extensions=TWO_STARS),
        session_event("a0", COMPLETED, t(2.5)),
        session_event("a0", INIT, t(60)),
        level_event("a0", "loops_1", INIT, t(61)),
        level_event("a0", "loops_1", PROGRESSED, t(62), extensions={"code": SOLUTION_B_STRUCTURAL}),
        level_event("a0", "loops_1", COMPLETED, t(63), success=True, extensions=ALL_THREE_STARS),
    ]
    result = _reconstruct(events)
    assert len(result) == 1
    row = result.iloc[0]
    assert not row["same_session"]


# --- Escenario 4: varios reintentos ---


def test_several_retries_are_reported_as_separate_rows():
    events = [
        level_event("a0", "loops_1", INIT, t(0)),
        level_event("a0", "loops_1", PROGRESSED, t(1), extensions={"code": SOLUTION_A}),
        level_event("a0", "loops_1", COMPLETED, t(2), success=True, extensions=TWO_STARS),
        level_event("a0", "loops_1", INIT, t(3)),
        level_event("a0", "loops_1", COMPLETED, t(4), success=False),
        level_event("a0", "loops_1", INIT, t(5)),
        level_event("a0", "loops_1", COMPLETED, t(6), success=True, extensions=ALL_THREE_STARS),
    ]
    result = _reconstruct(events)
    assert len(result) == 2
    assert list(result["retry_sequence_number"]) == [1, 2]
    assert list(result["retry_attempt_idx"]) == [2, 3]
    assert list(result["first_success_attempt_idx"]) == [1, 1]


# --- Escenario 5: aumento de 2 a 3 estrellas ---


def test_stars_increase_from_two_to_three():
    events = [
        level_event("a0", "loops_1", INIT, t(0)),
        level_event("a0", "loops_1", COMPLETED, t(1), success=True, extensions=TWO_STARS),
        level_event("a0", "loops_1", INIT, t(2)),
        level_event("a0", "loops_1", COMPLETED, t(3), success=True, extensions=ALL_THREE_STARS),
    ]
    result = _reconstruct(events)
    row = result.iloc[0]
    assert row["first_success_stars"] == 2
    assert row["retry_stars"] == 3
    assert row["stars_delta"] == 1
    assert row["comparison_status"] == "increase"


# --- Escenario 6: mantenimiento de estrellas ---


def test_stars_stay_the_same():
    events = [
        level_event("a0", "loops_1", INIT, t(0)),
        level_event("a0", "loops_1", COMPLETED, t(1), success=True, extensions=ALL_THREE_STARS),
        level_event("a0", "loops_1", INIT, t(2)),
        level_event("a0", "loops_1", COMPLETED, t(3), success=True, extensions=ALL_THREE_STARS),
    ]
    result = _reconstruct(events)
    row = result.iloc[0]
    assert row["stars_delta"] == 0
    assert row["comparison_status"] == "same"


# --- Escenario 7: reducción de estrellas ---


def test_stars_decrease():
    events = [
        level_event("a0", "loops_1", INIT, t(0)),
        level_event("a0", "loops_1", COMPLETED, t(1), success=True, extensions=ALL_THREE_STARS),
        level_event("a0", "loops_1", INIT, t(2)),
        level_event("a0", "loops_1", COMPLETED, t(3), success=True, extensions=TWO_STARS),
    ]
    result = _reconstruct(events)
    row = result.iloc[0]
    assert row["first_success_stars"] == 3
    assert row["retry_stars"] == 2
    assert row["stars_delta"] == -1
    assert row["comparison_status"] == "decrease"


# --- Escenario 8: reducción de pasos ---


def test_steps_decrease():
    fewer_steps = dict(ALL_THREE_STARS, steps=3)
    events = [
        level_event("a0", "loops_1", INIT, t(0)),
        level_event("a0", "loops_1", COMPLETED, t(1), success=True, extensions=TWO_STARS),  # steps=7
        level_event("a0", "loops_1", INIT, t(2)),
        level_event("a0", "loops_1", COMPLETED, t(3), success=True, extensions=fewer_steps),
    ]
    result = _reconstruct(events)
    row = result.iloc[0]
    assert row["first_success_steps"] == 7
    assert row["retry_steps"] == 3
    assert row["steps_delta"] == -4


# --- Escenario 9: reintento fallido después del éxito ---


def test_failed_retry_after_success_keeps_the_row():
    events = [
        level_event("a0", "loops_1", INIT, t(0)),
        level_event("a0", "loops_1", COMPLETED, t(1), success=True, extensions=ALL_THREE_STARS),
        level_event("a0", "loops_1", INIT, t(2)),
        level_event("a0", "loops_1", COMPLETED, t(3), success=False),
    ]
    result = _reconstruct(events)
    assert len(result) == 1
    row = result.iloc[0]
    assert not row["retry_success"]
    assert row["retry_steps"] is None
    assert row["retry_stars"] is None
    assert row["stars_delta"] is None
    assert row["comparison_status"] == "comparison_unavailable"
    assert "reintento" in row["limitations"].lower()


# --- Escenario 10: solución exactamente igual ---


def test_exactly_same_solution():
    events = [
        level_event("a0", "loops_1", INIT, t(0)),
        level_event("a0", "loops_1", PROGRESSED, t(1), extensions={"code": SOLUTION_A}),
        level_event("a0", "loops_1", COMPLETED, t(2), success=True, extensions=ALL_THREE_STARS),
        level_event("a0", "loops_1", INIT, t(3)),
        level_event("a0", "loops_1", PROGRESSED, t(4), extensions={"code": SOLUTION_A}),
        level_event("a0", "loops_1", COMPLETED, t(5), success=True, extensions=ALL_THREE_STARS),
    ]
    result = _reconstruct(events)
    row = result.iloc[0]
    assert row["solution_change_status"] == "exactly_same"
    assert row["exact_solution_same"]
    assert row["structural_solution_same"]


def test_exactly_same_solution_survives_regenerated_block_ids():
    """Instrucción explícita: no usar los IDs de Blockly como criterio de

    equivalencia. Dos snapshots con el mismo contenido lógico pero IDs de
    bloque distintos deben seguir siendo `exactly_same`."""
    events = [
        level_event("a0", "loops_1", INIT, t(0)),
        level_event("a0", "loops_1", PROGRESSED, t(1), extensions={"code": SOLUTION_A}),
        level_event("a0", "loops_1", COMPLETED, t(2), success=True, extensions=ALL_THREE_STARS),
        level_event("a0", "loops_1", INIT, t(3)),
        level_event("a0", "loops_1", PROGRESSED, t(4), extensions={"code": SOLUTION_A_RENAMED_ID}),
        level_event("a0", "loops_1", COMPLETED, t(5), success=True, extensions=ALL_THREE_STARS),
    ]
    result = _reconstruct(events)
    row = result.iloc[0]
    assert row["solution_change_status"] == "exactly_same"


# --- Escenario 11: misma estructura con contenido diferente ---


def test_same_structure_different_content():
    events = [
        level_event("a0", "loops_1", INIT, t(0)),
        level_event("a0", "loops_1", PROGRESSED, t(1), extensions={"code": SOLUTION_B_STRUCTURAL}),
        level_event("a0", "loops_1", COMPLETED, t(2), success=True, extensions=ALL_THREE_STARS),
        level_event("a0", "loops_1", INIT, t(3)),
        level_event("a0", "loops_1", PROGRESSED, t(4), extensions={"code": SOLUTION_B_RENAMED}),
        level_event("a0", "loops_1", COMPLETED, t(5), success=True, extensions=ALL_THREE_STARS),
    ]
    result = _reconstruct(events)
    row = result.iloc[0]
    assert row["solution_change_status"] == "same_structure_different_content"
    assert not row["exact_solution_same"]
    assert row["structural_solution_same"]


# --- Escenario 12: estructura diferente ---


def test_different_structure_with_the_same_score():
    events = [
        level_event("a0", "loops_1", INIT, t(0)),
        level_event("a0", "loops_1", PROGRESSED, t(1), extensions={"code": SOLUTION_A}),
        level_event("a0", "loops_1", COMPLETED, t(2), success=True, extensions=ALL_THREE_STARS),
        level_event("a0", "loops_1", INIT, t(3)),
        level_event("a0", "loops_1", PROGRESSED, t(4), extensions={"code": SOLUTION_C_DIFFERENT_STRUCTURE}),
        level_event("a0", "loops_1", COMPLETED, t(5), success=True, extensions=ALL_THREE_STARS),
    ]
    result = _reconstruct(events)
    row = result.iloc[0]
    assert row["solution_change_status"] == "different_structure"
    # Misma puntuación (3 estrellas ambos) pese al cambio estructural: no
    # debe inferirse ninguna calificación de "mejor" a partir del cambio.
    assert row["stars_delta"] == 0


# --- Escenario 13: solución no disponible ---


def test_solution_not_available_for_first_success():
    events = [
        level_event("a0", "loops_1", INIT, t(0)),
        # Sin ningún progressed con código: missing_solution.
        level_event("a0", "loops_1", COMPLETED, t(1), success=True, extensions=ALL_THREE_STARS),
        level_event("a0", "loops_1", INIT, t(2)),
        level_event("a0", "loops_1", PROGRESSED, t(3), extensions={"code": SOLUTION_A}),
        level_event("a0", "loops_1", COMPLETED, t(4), success=True, extensions=ALL_THREE_STARS),
    ]
    result = _reconstruct(events)
    row = result.iloc[0]
    assert not row["first_success_solution_available"]
    assert row["solution_change_status"] == "comparison_unavailable"
    assert row["exact_solution_same"] is None
    assert "primer éxito" in row["limitations"]
    # Las estrellas SÍ deben poder compararse (no dependen del código).
    assert row["stars_delta"] == 0


# --- Escenario 14: multiple_completed no debe contarse como reintento ---


def test_multiple_completed_is_not_counted_as_a_retry():
    events = [
        level_event("a0", "loops_1", INIT, t(0)),
        level_event("a0", "loops_1", COMPLETED, t(1), success=True, extensions=ALL_THREE_STARS),
        # Segundo completed SIN nuevo initialized: multiple_completed, no
        # debe generar una fila de reintento.
        level_event("a0", "loops_1", COMPLETED, t(2), success=True, extensions=ALL_THREE_STARS),
    ]
    result = _reconstruct(events)
    assert result.empty


def test_multiple_completed_between_two_real_retries_is_skipped_but_real_retries_are_not():
    events = [
        level_event("a0", "loops_1", INIT, t(0)),
        level_event("a0", "loops_1", COMPLETED, t(1), success=True, extensions=ALL_THREE_STARS),
        level_event("a0", "loops_1", COMPLETED, t(2), success=True),  # multiple_completed
        level_event("a0", "loops_1", INIT, t(3)),
        level_event("a0", "loops_1", COMPLETED, t(4), success=True, extensions=TWO_STARS),
    ]
    result = _reconstruct(events)
    assert len(result) == 1
    assert result.iloc[0]["retry_attempt_idx"] == 3  # el intento real reabierto, no el multiple_completed


# --- Escenario 15: ausencia de steps en un intento fallido ---


def test_missing_steps_on_a_failed_retry():
    events = [
        level_event("a0", "loops_1", INIT, t(0)),
        level_event("a0", "loops_1", COMPLETED, t(1), success=True, extensions=ALL_THREE_STARS),
        level_event("a0", "loops_1", INIT, t(2)),
        # Fallo: sin "steps" ni criterios de estrella en la extensión,
        # igual que en las trazas reales (ver auditoría de la fase 1).
        level_event("a0", "loops_1", COMPLETED, t(3), success=False),
    ]
    result = _reconstruct(events)
    row = result.iloc[0]
    assert row["retry_steps"] is None
    assert row["retry_minimum_steps"] is None
    assert row["retry_special_block"] is None
    assert row["retry_no_hanging_code"] is None


# --- Escenario 16: cambios independientes en cada criterio de estrella ---


def test_each_star_criterion_changes_independently():
    first = {"minimum_steps": True, "special_block": False, "no_hanging_code": True, "steps": 4}
    retry = {"minimum_steps": False, "special_block": True, "no_hanging_code": True, "steps": 6}
    events = [
        level_event("a0", "loops_1", INIT, t(0)),
        level_event("a0", "loops_1", COMPLETED, t(1), success=True, extensions=first),
        level_event("a0", "loops_1", INIT, t(2)),
        level_event("a0", "loops_1", COMPLETED, t(3), success=True, extensions=retry),
    ]
    result = _reconstruct(events)
    row = result.iloc[0]
    assert row["minimum_steps_change"] == "lost"  # True -> False
    assert row["special_block_change"] == "gained"  # False -> True
    assert row["no_hanging_code_change"] == "unchanged_true"  # True -> True


# --- Casos adicionales de robustez ---


def test_different_students_and_levels_do_not_mix():
    events = [
        level_event("a0", "loops_1", INIT, t(0)),
        level_event("a0", "loops_1", COMPLETED, t(1), success=True, extensions=TWO_STARS),
        level_event("a0", "loops_1", INIT, t(2)),
        level_event("a0", "loops_1", COMPLETED, t(3), success=True, extensions=ALL_THREE_STARS),
        level_event("a1", "loops_1", INIT, t(0)),
        level_event("a1", "loops_1", COMPLETED, t(1), success=True, extensions=TWO_STARS),
    ]
    result = _reconstruct(events)
    assert len(result) == 1
    assert result.iloc[0]["student_id"] == "a0"


def test_output_has_no_more_or_fewer_columns_than_documented():
    from src.post_success_retries import OUTPUT_COLUMNS

    events = [
        level_event("a0", "loops_1", INIT, t(0)),
        level_event("a0", "loops_1", COMPLETED, t(1), success=True, extensions=TWO_STARS),
        level_event("a0", "loops_1", INIT, t(2)),
        level_event("a0", "loops_1", COMPLETED, t(3), success=True, extensions=ALL_THREE_STARS),
    ]
    result = _reconstruct(events)
    assert list(result.columns) == OUTPUT_COLUMNS


def test_empty_dataframe_when_no_level_events():
    result = _reconstruct([level_event("a0", "loops_1", INIT, t(0))])
    assert result.empty
    assert list(result.columns) == __import__("src.post_success_retries", fromlist=["OUTPUT_COLUMNS"]).OUTPUT_COLUMNS
