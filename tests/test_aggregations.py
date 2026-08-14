from __future__ import annotations

import pytest

from src.xapi_report import (
    build_attempts,
    build_block_summary,
    build_level_engagement_summary,
    build_per_level,
    build_student_summary,
    filter_level_interaction_events,
    find_levels_with_interaction_but_no_attempt,
    prepare_events,
)

from .conftest import events_df, level_event, t

INTERACTED = "http://example.org/verbs/interacted"


def _build_fixture_events(verbs):
    return [
        # s1 / loops_1: 1 intento, exito a la primera
        level_event("s1", "loops_1", verbs["init"], t(0)),
        level_event("s1", "loops_1", verbs["completed"], t(1), success=True),
        # s1 / loops_2: 2 intentos, exito en el segundo (no a la primera)
        level_event("s1", "loops_2", verbs["init"], t(2)),
        level_event("s1", "loops_2", verbs["completed"], t(3), success=False),
        level_event("s1", "loops_2", verbs["init"], t(4)),
        level_event("s1", "loops_2", verbs["completed"], t(5), success=True),
        # s1 / conditionals_1: 1 intento, fallo (no superado)
        level_event("s1", "conditionals_1", verbs["init"], t(6)),
        level_event("s1", "conditionals_1", verbs["completed"], t(7), success=False),
        # s2 / loops_1: 1 intento, exito a la primera
        level_event("s2", "loops_1", verbs["init"], t(0)),
        level_event("s2", "loops_1", verbs["completed"], t(1), success=True),
        # s2 / loops_2: 1 intento, exito a la primera
        level_event("s2", "loops_2", verbs["init"], t(2)),
        level_event("s2", "loops_2", verbs["completed"], t(3), success=True),
    ]


def _build_per_level(verbs):
    df = prepare_events(events_df(_build_fixture_events(verbs)))
    attempts, df_levels = build_attempts(df)
    return build_per_level(attempts, df_levels)


def test_build_student_summary_computes_expected_ratios(verbs):
    per_level = _build_per_level(verbs)
    resumen = build_student_summary(per_level).set_index("student_id")

    s1 = resumen.loc["s1"]
    assert s1["niveles_intentados"] == 3
    assert s1["niveles_superados"] == 2
    assert s1["intentos_totales"] == 4
    assert s1["niveles_superados_a_la_primera"] == 1
    assert s1["pct_superados"] == pytest.approx(66.67, abs=0.01)
    assert s1["pct_superados_a_la_primera"] == pytest.approx(33.33, abs=0.01)
    assert s1["intentos_por_nivel"] == pytest.approx(1.33, abs=0.01)

    s2 = resumen.loc["s2"]
    assert s2["niveles_intentados"] == 2
    assert s2["niveles_superados"] == 2
    assert s2["pct_superados"] == 100.0
    assert s2["pct_superados_a_la_primera"] == 100.0
    assert s2["intentos_por_nivel"] == 1.0


def test_build_block_summary_aggregates_across_students(verbs):
    per_level = _build_per_level(verbs)
    resumen = build_block_summary(per_level).set_index("bloque")

    bucles = resumen.loc["Bucles"]
    assert bucles["alumnos"] == 2
    assert bucles["niveles"] == 2
    # intentos por nivel: s1-loops_1=1, s1-loops_2=2, s2-loops_1=1, s2-loops_2=1
    assert bucles["intentos_mediana"] == 1.0
    assert bucles["tasa_exito_pct"] == 100.0  # los 4 niveles-alumno se superaron
    assert bucles["pct_a_la_primera_pct"] == 75.0  # 3 de 4 (s1-loops_2 no fue a la primera)

    condicionales = resumen.loc["Condicionales"]
    assert condicionales["alumnos"] == 1
    assert condicionales["niveles"] == 1
    assert condicionales["tasa_exito_pct"] == 0.0
    assert condicionales["pct_a_la_primera_pct"] == 0.0


def test_build_level_engagement_summary_distinguishes_interaction_from_attempt(verbs):
    """loops_2 tiene una interaccion registrada pero nunca un "initialized":
    debe contar como interactuado, pero no como intentado ni superado.
    """
    events = [
        level_event("s1", "loops_1", verbs["init"], t(0)),
        level_event("s1", "loops_1", verbs["completed"], t(1), success=True),
        level_event("s1", "loops_2", INTERACTED, t(2)),
    ]
    df = prepare_events(events_df(events))
    df_levels_raw = filter_level_interaction_events(df)
    attempts, _ = build_attempts(df)

    resumen = build_level_engagement_summary(df_levels_raw, attempts).set_index("student_id")
    row = resumen.loc["s1"]
    assert row["niveles_interactuados"] == 2
    assert row["niveles_intentados"] == 1
    assert row["niveles_superados"] == 1
    assert row["interactua_con_todos_los_niveles"] == True  # noqa: E712


def test_build_attempts_df_levels_already_excludes_interaction_only_levels(verbs):
    """Documenta explicitamente por que build_level_engagement_summary NO
    puede usar el df_levels que devuelve build_attempts: ese df_levels ya
    esta filtrado a partir del primer "initialized" de cada nivel, asi que
    loops_2 (solo interaccion, sin intento) no aparece en el.
    """
    events = [
        level_event("s1", "loops_1", verbs["init"], t(0)),
        level_event("s1", "loops_1", verbs["completed"], t(1), success=True),
        level_event("s1", "loops_2", INTERACTED, t(2)),
    ]
    df = prepare_events(events_df(events))
    _, df_levels_from_attempts = build_attempts(df)
    assert "loops_2" not in df_levels_from_attempts["level_name"].tolist()


def test_find_levels_with_interaction_but_no_attempt(verbs):
    events = [
        level_event("s1", "loops_1", verbs["init"], t(0)),
        level_event("s1", "loops_1", verbs["completed"], t(1), success=True),
        level_event("s1", "loops_2", INTERACTED, t(2)),
    ]
    df = prepare_events(events_df(events))
    df_levels_raw = filter_level_interaction_events(df)
    attempts, _ = build_attempts(df)

    result = find_levels_with_interaction_but_no_attempt(df_levels_raw, attempts)
    assert result == ["loops_2"]


def test_find_levels_with_interaction_but_no_attempt_empty_when_all_attempted(verbs):
    events = [
        level_event("s1", "loops_1", verbs["init"], t(0)),
        level_event("s1", "loops_1", verbs["completed"], t(1), success=True),
    ]
    df = prepare_events(events_df(events))
    df_levels_raw = filter_level_interaction_events(df)
    attempts, _ = build_attempts(df)

    assert find_levels_with_interaction_but_no_attempt(df_levels_raw, attempts) == []
