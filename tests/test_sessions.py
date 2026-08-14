from __future__ import annotations

import pytest

from src.xapi_report import build_sessions, prepare_events

from .conftest import events_df, level_event, session_event, t


def test_build_sessions_single_event_session_has_zero_duration(verbs):
    """Una sesion con un unico evento (solo "initialized", nada mas para ese
    alumno) no tiene ninguna otra marca temporal con la que estimar un cierre:
    el sistema la trata como una sesion de duracion cero en vez de fallar.
    """
    events = [session_event("s1", verbs["init"], t(0))]
    df = prepare_events(events_df(events))
    sessions = build_sessions(df)

    assert sessions.shape[0] == 1
    row = sessions.iloc[0]
    assert row["sesion_inicio"] == row["sesion_fin"]
    assert row["duracion_sesion_min"] == 0.0


def test_build_sessions_without_explicit_close_estimates_end_from_last_activity(verbs):
    """Sin evento "completed" de sesion, el cierre se estima a partir del
    ultimo evento relevante del alumno (aqui, la finalizacion de un nivel).
    """
    events = [
        session_event("s1", verbs["init"], t(0)),
        level_event("s1", "loops_1", verbs["init"], t(1)),
        level_event("s1", "loops_1", verbs["completed"], t(3), success=True),
    ]
    df = prepare_events(events_df(events))
    sessions = build_sessions(df)

    assert sessions.shape[0] == 1
    row = sessions.iloc[0]
    assert row["duracion_sesion_min"] == pytest.approx(3.0)


def test_build_sessions_uses_official_close_event_when_present(verbs):
    events = [
        session_event("s1", verbs["init"], t(0)),
        level_event("s1", "loops_1", verbs["init"], t(1)),
        level_event("s1", "loops_1", verbs["completed"], t(2), success=True),
        session_event("s1", verbs["completed"], t(5)),
    ]
    df = prepare_events(events_df(events))
    sessions = build_sessions(df)

    assert sessions.shape[0] == 1
    # El cierre oficial (t=5) debe prevalecer sobre el ultimo evento de nivel (t=2).
    assert sessions.iloc[0]["duracion_sesion_min"] == pytest.approx(5.0)


def test_build_sessions_separates_two_sessions_of_the_same_student(verbs):
    events = [
        session_event("s1", verbs["init"], t(0)),
        level_event("s1", "loops_1", verbs["init"], t(1)),
        level_event("s1", "loops_1", verbs["completed"], t(2), success=True),
        session_event("s1", verbs["init"], t(60)),
        level_event("s1", "loops_2", verbs["init"], t(61)),
        level_event("s1", "loops_2", verbs["completed"], t(63), success=True),
    ]
    df = prepare_events(events_df(events))
    sessions = build_sessions(df)

    assert sessions.shape[0] == 2
    assert sessions["session_idx"].tolist() == [1, 2]


def test_build_sessions_empty_without_serious_game_events(verbs):
    events = [
        level_event("s1", "loops_1", verbs["init"], t(0)),
        level_event("s1", "loops_1", verbs["completed"], t(1), success=True),
    ]
    df = prepare_events(events_df(events))
    sessions = build_sessions(df)
    assert sessions.empty
