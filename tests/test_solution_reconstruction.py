"""Tests de la reconstrucción independiente de soluciones por intento

(fase 1 del rediseño hacia preguntas docentes). Todos los escenarios son
sintéticos: no dependen de `data/raw/traces.json` (esa validación con
datos reales es un paso aparte, fuera de la suite de tests).

No se prueba aquí ningún análisis de reintentos tras el éxito, diff entre
intentos, ni comparación con el solucionario: esta fase solo reconstruye
la solución evaluada en cada intento.
"""

from __future__ import annotations

import pandas as pd

from src.solution_reconstruction import PROGRESSED, reconstruct_attempt_solutions
from src.xapi_report import COMPLETED, INIT, prepare_events

from .conftest import events_df, level_event, session_event, t


def _reconstruct(events: list[dict]) -> pd.DataFrame:
    df = prepare_events(events_df(events))
    return reconstruct_attempt_solutions(df)


SOLUTION_A = '<xml><variables/><block type="start_start" id="s1"/></xml>'
SOLUTION_B = '<xml><variables/><block type="start_start" id="s2"/><block type="text" id="t1"><field name="TEXT">b</field></block></xml>'
SOLUTION_C = '<xml><variables/><block type="start_start" id="s3"/><block type="text" id="t2"><field name="TEXT">c</field></block></xml>'


# --- Escenario 1: intento fallido con un snapshot ---


def test_failed_attempt_with_a_single_snapshot():
    events = [
        level_event("alumno_0", "loops_1", INIT, t(0)),
        level_event("alumno_0", "loops_1", PROGRESSED, t(1), extensions={"code": SOLUTION_A}),
        level_event("alumno_0", "loops_1", COMPLETED, t(2), success=False),
    ]
    result = _reconstruct(events)
    assert len(result) == 1
    row = result.iloc[0]
    assert row["pairing_status"] == "matched"
    assert row["completed"]
    assert not row["success"]
    assert row["solution_available"]
    assert row["solution_xml"] == SOLUTION_A
    assert row["num_candidates"] == 1
    assert row["solution_event_index"] == 0
    assert row["block"] == "Bucles"


# --- Escenario 2: intento exitoso con varios snapshots ---


def test_successful_attempt_with_several_snapshots():
    events = [
        level_event("alumno_0", "loops_1", INIT, t(0)),
        level_event("alumno_0", "loops_1", PROGRESSED, t(1), extensions={"code": SOLUTION_A}),
        level_event("alumno_0", "loops_1", PROGRESSED, t(2), extensions={"code": SOLUTION_B}),
        level_event("alumno_0", "loops_1", PROGRESSED, t(3), extensions={"code": SOLUTION_C}),
        level_event("alumno_0", "loops_1", COMPLETED, t(4), success=True),
    ]
    result = _reconstruct(events)
    assert len(result) == 1
    row = result.iloc[0]
    assert row["pairing_status"] == "matched"
    assert row["num_candidates"] == 3
    assert row["success"]


# --- Escenario 3: selección del último snapshot anterior al completed ---


def test_selects_the_last_snapshot_before_completed_not_the_first():
    events = [
        level_event("alumno_0", "loops_1", INIT, t(0)),
        level_event("alumno_0", "loops_1", PROGRESSED, t(1), extensions={"code": SOLUTION_A}),
        level_event("alumno_0", "loops_1", PROGRESSED, t(5), extensions={"code": SOLUTION_B}),
        level_event("alumno_0", "loops_1", COMPLETED, t(6), success=True),
    ]
    result = _reconstruct(events)
    row = result.iloc[0]
    assert row["solution_xml"] == SOLUTION_B
    assert row["solution_event_index"] == 1
    assert row["seconds_to_completed"] == 60.0  # t(6) - t(5), en segundos


# --- Escenario 4: snapshot posterior al completed, que no debe seleccionarse ---


def test_snapshot_after_completed_is_not_selected():
    events = [
        level_event("alumno_0", "loops_1", INIT, t(0)),
        level_event("alumno_0", "loops_1", PROGRESSED, t(1), extensions={"code": SOLUTION_A}),
        level_event("alumno_0", "loops_1", COMPLETED, t(2), success=True),
        level_event("alumno_0", "loops_1", PROGRESSED, t(3), extensions={"code": SOLUTION_B}),
    ]
    result = _reconstruct(events)
    matched = result[result["pairing_status"] == "matched"]
    assert len(matched) == 1
    assert matched.iloc[0]["solution_xml"] == SOLUTION_A


# --- Escenario 10: intento incompleto ---


def test_incomplete_attempt_reopened_without_completing():
    events = [
        level_event("alumno_0", "loops_1", INIT, t(0)),
        level_event("alumno_0", "loops_1", PROGRESSED, t(1), extensions={"code": SOLUTION_A}),
        level_event("alumno_0", "loops_1", INIT, t(2)),
        level_event("alumno_0", "loops_1", PROGRESSED, t(3), extensions={"code": SOLUTION_B}),
        level_event("alumno_0", "loops_1", COMPLETED, t(4), success=True),
    ]
    result = _reconstruct(events)
    assert len(result) == 2
    incomplete = result[result["pairing_status"] == "incomplete"].iloc[0]
    assert not incomplete["completed"]
    assert incomplete["success"] is None
    assert pd.isna(incomplete["t_fin"])
    assert pd.isna(incomplete["seconds_to_completed"])
    assert incomplete["solution_xml"] == SOLUTION_A

    matched = result[result["pairing_status"] == "matched"].iloc[0]
    assert matched["solution_xml"] == SOLUTION_B


def test_incomplete_attempt_at_end_of_stream_with_no_snapshot():
    events = [
        level_event("alumno_0", "loops_1", INIT, t(0)),
    ]
    result = _reconstruct(events)
    assert len(result) == 1
    row = result.iloc[0]
    assert row["pairing_status"] == "incomplete"
    assert not row["solution_available"]
    assert row["solution_xml"] is None


# --- Escenario 11: completed sin initialized ---


def test_completed_without_initialized_is_orphan():
    events = [
        level_event("alumno_0", "loops_1", COMPLETED, t(0), success=True),
    ]
    result = _reconstruct(events)
    assert len(result) == 1
    row = result.iloc[0]
    assert row["pairing_status"] == "orphan_completed"
    assert pd.isna(row["t_inicio"])
    assert not row["solution_available"]
    assert row["completed"]
    assert row["success"]


def test_orphan_completed_is_not_merged_into_the_previous_attempt():
    events = [
        level_event("alumno_0", "loops_1", INIT, t(0)),
        level_event("alumno_0", "loops_1", PROGRESSED, t(1), extensions={"code": SOLUTION_A}),
        level_event("alumno_0", "loops_1", COMPLETED, t(2), success=False),
        level_event("alumno_0", "loops_1", COMPLETED, t(10), success=True),
    ]
    result = _reconstruct(events)
    # El segundo `completed` (t=10) no tiene un `initialized` propio NI
    # sigue inmediatamente al primero sin una fila intermedia: en este
    # test SÍ sigue inmediatamente (sin init de por medio), así que debe
    # clasificarse como `multiple_completed`, no fusionarse silenciosamente
    # con el primer intento ni tratarse como huérfano de un intento
    # "anterior" distinto.
    assert len(result) == 2
    assert list(result["pairing_status"]) == ["matched", "multiple_completed"]
    assert result.iloc[0]["solution_xml"] == SOLUTION_A
    assert result.iloc[1]["t_inicio"] == t(2)  # ancla en el completed previo, no en un init


# --- Escenario 12: dos completed sin nueva apertura ---


def test_two_completed_events_without_a_new_initialized():
    events = [
        level_event("alumno_0", "loops_1", INIT, t(0)),
        level_event("alumno_0", "loops_1", PROGRESSED, t(1), extensions={"code": SOLUTION_A}),
        level_event("alumno_0", "loops_1", COMPLETED, t(2), success=False),
        level_event("alumno_0", "loops_1", COMPLETED, t(3), success=False),
    ]
    result = _reconstruct(events)
    assert len(result) == 2
    first, second = result.iloc[0], result.iloc[1]
    assert first["pairing_status"] == "matched"
    assert second["pairing_status"] == "multiple_completed"
    # Sin ningún `progressed` entre los dos `completed`, el segundo no
    # tiene un candidato propio.
    assert not second["solution_available"]
    assert second["num_candidates"] == 0


def test_multiple_completed_with_a_snapshot_in_between():
    events = [
        level_event("alumno_0", "loops_1", INIT, t(0)),
        level_event("alumno_0", "loops_1", PROGRESSED, t(1), extensions={"code": SOLUTION_A}),
        level_event("alumno_0", "loops_1", COMPLETED, t(2), success=False),
        level_event("alumno_0", "loops_1", PROGRESSED, t(3), extensions={"code": SOLUTION_B}),
        level_event("alumno_0", "loops_1", COMPLETED, t(4), success=True),
    ]
    result = _reconstruct(events)
    assert len(result) == 2
    second = result.iloc[1]
    assert second["pairing_status"] == "multiple_completed"
    assert second["solution_available"]
    assert second["solution_xml"] == SOLUTION_B


# --- Escenario 13: solución no disponible ---


def test_missing_solution_when_no_snapshot_exists():
    events = [
        level_event("alumno_0", "loops_1", INIT, t(0)),
        level_event("alumno_0", "loops_1", COMPLETED, t(1), success=True),
    ]
    result = _reconstruct(events)
    assert len(result) == 1
    row = result.iloc[0]
    assert row["pairing_status"] == "missing_solution"
    assert not row["solution_available"]
    assert row["solution_xml"] is None
    assert row["parse_ok"] is None


# --- Ambigüedad: dos snapshots distintos empatados en el timestamp más cercano ---


def test_ambiguous_when_two_different_snapshots_share_the_closest_timestamp():
    events = [
        level_event("alumno_0", "loops_1", INIT, t(0)),
        level_event("alumno_0", "loops_1", PROGRESSED, t(1), extensions={"code": SOLUTION_A}),
        level_event("alumno_0", "loops_1", PROGRESSED, t(1), extensions={"code": SOLUTION_B}),
        level_event("alumno_0", "loops_1", COMPLETED, t(2), success=True),
    ]
    result = _reconstruct(events)
    assert len(result) == 1
    row = result.iloc[0]
    assert row["pairing_status"] == "ambiguous"
    assert row["ambiguity_reason"] is not None
    assert row["solution_available"]
    # Se elige de forma determinista el último en orden de aparición.
    assert row["solution_xml"] == SOLUTION_B


def test_duplicate_identical_snapshots_at_the_same_timestamp_are_not_ambiguous():
    events = [
        level_event("alumno_0", "loops_1", INIT, t(0)),
        level_event("alumno_0", "loops_1", PROGRESSED, t(1), extensions={"code": SOLUTION_A}),
        level_event("alumno_0", "loops_1", PROGRESSED, t(1), extensions={"code": SOLUTION_A}),
        level_event("alumno_0", "loops_1", COMPLETED, t(2), success=True),
    ]
    result = _reconstruct(events)
    row = result.iloc[0]
    assert row["pairing_status"] == "matched"


# --- XML malformado como solución elegida ---


def test_malformed_solution_is_kept_with_parse_ok_false():
    events = [
        level_event("alumno_0", "loops_1", INIT, t(0)),
        level_event("alumno_0", "loops_1", PROGRESSED, t(1), extensions={"code": "<xml><block type='x'>"}),
        level_event("alumno_0", "loops_1", COMPLETED, t(2), success=True),
    ]
    result = _reconstruct(events)
    row = result.iloc[0]
    assert row["pairing_status"] == "matched"
    assert row["solution_available"]
    assert not row["parse_ok"]
    assert row["block_summary"] is None
    assert row["exact_solution_hash"] is None
    assert row["structural_solution_hash"] is None


# --- Bien formado: hashes calculados ---


def test_well_formed_solution_has_hashes_and_block_summary():
    events = [
        level_event("alumno_0", "loops_1", INIT, t(0)),
        level_event("alumno_0", "loops_1", PROGRESSED, t(1), extensions={"code": SOLUTION_A}),
        level_event("alumno_0", "loops_1", COMPLETED, t(2), success=True),
    ]
    result = _reconstruct(events)
    row = result.iloc[0]
    assert row["parse_ok"]
    assert row["exact_solution_hash"] is not None
    assert row["structural_solution_hash"] is not None
    assert row["block_summary"]["block_types"] == ["start_start"]


# --- attempt_idx continuo, incluidas filas anómalas ---


def test_attempt_idx_increases_monotonically_across_anomalous_rows():
    events = [
        level_event("alumno_0", "loops_1", INIT, t(0)),
        level_event("alumno_0", "loops_1", COMPLETED, t(1), success=False),
        level_event("alumno_0", "loops_1", COMPLETED, t(2), success=False),  # multiple_completed
        level_event("alumno_0", "loops_1", INIT, t(3)),
        level_event("alumno_0", "loops_1", COMPLETED, t(4), success=True),
    ]
    result = _reconstruct(events)
    assert list(result["attempt_idx"]) == [1, 2, 3]


# --- session_idx: reutiliza build_sessions/assign_attempts_to_sessions ---


def test_session_idx_is_assigned_for_attempts_with_a_valid_t_inicio():
    events = [
        session_event("alumno_0", INIT, t(-1)),
        level_event("alumno_0", "loops_1", INIT, t(0)),
        level_event("alumno_0", "loops_1", PROGRESSED, t(1), extensions={"code": SOLUTION_A}),
        level_event("alumno_0", "loops_1", COMPLETED, t(2), success=True),
    ]
    result = _reconstruct(events)
    row = result.iloc[0]
    assert pd.notna(row["session_idx"])
    assert row["session_idx"] == 1


def test_orphan_completed_has_no_session_idx():
    events = [
        session_event("alumno_0", INIT, t(-1)),
        level_event("alumno_0", "loops_1", COMPLETED, t(0), success=True),
    ]
    result = _reconstruct(events)
    row = result.iloc[0]
    assert row["pairing_status"] == "orphan_completed"
    assert pd.isna(row["session_idx"])


# --- Varios niveles / varios alumnos no se mezclan entre sí ---


def test_different_students_and_levels_are_reconstructed_independently():
    events = [
        level_event("alumno_0", "loops_1", INIT, t(0)),
        level_event("alumno_0", "loops_1", PROGRESSED, t(1), extensions={"code": SOLUTION_A}),
        level_event("alumno_0", "loops_1", COMPLETED, t(2), success=True),
        level_event("alumno_1", "loops_1", INIT, t(0)),
        level_event("alumno_1", "loops_1", COMPLETED, t(1), success=False),
        level_event("alumno_0", "conditionals_1", INIT, t(0)),
        level_event("alumno_0", "conditionals_1", COMPLETED, t(1), success=True),
    ]
    result = _reconstruct(events)
    assert len(result) == 3
    assert set(zip(result["student_id"], result["level_name"])) == {
        ("alumno_0", "loops_1"), ("alumno_1", "loops_1"), ("alumno_0", "conditionals_1"),
    }


def test_output_has_no_more_or_fewer_columns_than_documented():
    from src.solution_reconstruction import OUTPUT_COLUMNS

    events = [
        level_event("alumno_0", "loops_1", INIT, t(0)),
        level_event("alumno_0", "loops_1", COMPLETED, t(1), success=True),
    ]
    result = _reconstruct(events)
    assert list(result.columns) == OUTPUT_COLUMNS
