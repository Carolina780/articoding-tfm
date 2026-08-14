from __future__ import annotations

import pandas as pd
import pytest

from src.xapi_report import build_attempts, prepare_events

from .conftest import events_df, level_event, t


def test_build_attempts_pairs_initialized_and_completed(verbs):
    events = [
        level_event("s1", "loops_1", verbs["init"], t(0)),
        level_event(
            "s1", "loops_1", verbs["completed"], t(2), success=True,
            extensions={"minimum_steps": True, "special_block": True, "no_hanging_code": True, "steps": 4},
        ),
    ]
    df = prepare_events(events_df(events))
    attempts, _ = build_attempts(df)

    assert attempts.shape[0] == 1
    row = attempts.iloc[0]
    assert row["student_id"] == "s1"
    assert row["level_name"] == "loops_1"
    assert bool(row["completado"]) is True
    assert row["exito"] == True  # noqa: E712
    assert row["duracion_min"] == pytest.approx(2.0)


def test_build_attempts_marks_incomplete_attempt_without_completed_event(verbs):
    events = [level_event("s1", "loops_1", verbs["init"], t(0))]
    df = prepare_events(events_df(events))
    attempts, _ = build_attempts(df)

    assert attempts.shape[0] == 1
    row = attempts.iloc[0]
    assert row["completado"] == False  # noqa: E712
    assert row["exito"] == False  # noqa: E712, sin "completed" no hay success=True posible
    assert pd.isna(row["t_fin"])
    assert pd.isna(row["duracion_min"])


def test_build_attempts_counts_two_attempts_when_level_is_retried(verbs):
    events = [
        level_event("s1", "loops_1", verbs["init"], t(0)),
        level_event("s1", "loops_1", verbs["completed"], t(1), success=False),
        level_event("s1", "loops_1", verbs["init"], t(2)),
        level_event("s1", "loops_1", verbs["completed"], t(3), success=True),
    ]
    df = prepare_events(events_df(events))
    attempts, _ = build_attempts(df)

    assert attempts.shape[0] == 2
    assert attempts["attempt_idx"].tolist() == [1, 2]
    assert attempts["exito"].tolist() == [False, True]


def test_build_attempts_duplicated_completed_event_produces_duplicated_attempt_row(verbs):
    """Documenta el comportamiento actual ante un evento "completed" duplicado
    (p. ej. reenvio de un LRS): como el emparejamiento se hace por
    (alumno, nivel, attempt_idx), dos eventos "completed" identicos para el
    mismo intento producen DOS filas de intento identicas, no una. Esto no es
    necesariamente el comportamiento deseado a largo plazo, pero es el
    comportamiento real actual y conviene tenerlo documentado con un test
    para no descubrirlo por sorpresa si cambia.
    """
    events = [
        level_event("s1", "loops_1", verbs["init"], t(0)),
        level_event("s1", "loops_1", verbs["completed"], t(2), success=True),
        level_event("s1", "loops_1", verbs["completed"], t(2), success=True),
    ]
    df = prepare_events(events_df(events))
    attempts, _ = build_attempts(df)

    assert attempts.shape[0] == 2
    assert (attempts["attempt_idx"] == 1).all()


def test_build_attempts_is_robust_to_out_of_order_input_rows(verbs):
    """El orden de las filas en el DataFrame de entrada no debe importar,
    solo los timestamps: prepare_events ordena por alumno y fecha antes de
    reconstruir los intentos.
    """
    events_chronological = [
        level_event("s1", "loops_1", verbs["init"], t(0)),
        level_event("s1", "loops_1", verbs["completed"], t(1), success=False),
        level_event("s1", "loops_1", verbs["init"], t(2)),
        level_event("s1", "loops_1", verbs["completed"], t(3), success=True),
    ]
    events_scrambled = [
        events_chronological[3],
        events_chronological[0],
        events_chronological[2],
        events_chronological[1],
    ]

    attempts_forward, _ = build_attempts(prepare_events(events_df(events_chronological)))
    attempts_scrambled, _ = build_attempts(prepare_events(events_df(events_scrambled)))

    columns = ["student_id", "level_name", "attempt_idx", "t_inicio", "t_fin", "exito"]
    pd.testing.assert_frame_equal(
        attempts_forward[columns].reset_index(drop=True),
        attempts_scrambled[columns].reset_index(drop=True),
    )


def test_build_attempts_editor_levels_are_excluded(verbs):
    events = [
        level_event("s1", "editor_level_1", verbs["init"], t(0)),
        level_event("s1", "editor_level_1", verbs["completed"], t(1), success=True),
        level_event("s1", "loops_1", verbs["init"], t(2)),
        level_event("s1", "loops_1", verbs["completed"], t(3), success=True),
    ]
    df = prepare_events(events_df(events))
    attempts, _ = build_attempts(df)

    assert "editor_level_1" not in attempts["level_name"].tolist()
    assert attempts.shape[0] == 1
