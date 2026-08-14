from __future__ import annotations

import pandas as pd

from src.xapi_report import (
    NAVIGATION_BLOCK_ORDER,
    assign_attempts_to_sessions,
    build_attempts,
    build_navigation_deviation_analysis,
    build_non_consecutive_transition_audit,
    build_sessions,
    infer_curriculum_order,
    prepare_events,
)

from .conftest import events_df, level_event, session_event, t


def test_infer_curriculum_order_sorts_by_block_then_by_numeric_suffix():
    levels = ["variables_2", "tutorials_1", "variables_1", "tutorials_2"]
    order = infer_curriculum_order(levels)
    assert order == ["tutorials_1", "tutorials_2", "variables_1", "variables_2"]


def test_infer_curriculum_order_respects_navigation_block_order():
    # variables (indice 1) siempre va antes que loops (indice 4) en NAVIGATION_BLOCK_ORDER,
    # con independencia del orden alfabetico de los nombres.
    assert NAVIGATION_BLOCK_ORDER.index("variables") < NAVIGATION_BLOCK_ORDER.index("loops")
    order = infer_curriculum_order(["loops_1", "variables_9"])
    assert order == ["variables_9", "loops_1"]


def test_infer_curriculum_order_handles_prefix_with_internal_underscore():
    # "basic_operators" tiene un guion bajo dentro del propio prefijo del bloque;
    # regresion especifica del bug detectado durante el desarrollo de P2.1.
    order = infer_curriculum_order(["basic_operators_2", "basic_operators_10", "basic_operators_1"])
    assert order == ["basic_operators_1", "basic_operators_2", "basic_operators_10"]


def test_infer_curriculum_order_places_unrecognized_names_last_alphabetically():
    order = infer_curriculum_order(["tutorials_1", "zzz_extra", "nivel_suelto"])
    assert order[0] == "tutorials_1"
    assert order[1:] == ["nivel_suelto", "zzz_extra"]


def test_infer_curriculum_order_ignores_non_string_values():
    assert infer_curriculum_order(["tutorials_1", None, 42]) == ["tutorials_1"]


def _attempts_for_sequence(student_id: str, level_names: list[str], verbs: dict[str, str]) -> pd.DataFrame:
    events = []
    for minute, level_name in enumerate(level_names):
        events.append(level_event(student_id, level_name, verbs["init"], t(minute * 10)))
        events.append(
            level_event(student_id, level_name, verbs["completed"], t(minute * 10 + 1), success=True)
        )
    df = prepare_events(events_df(events))
    attempts, _ = build_attempts(df)
    return attempts


def test_build_navigation_deviation_analysis_returns_empty_structure_for_empty_attempts():
    result = build_navigation_deviation_analysis(pd.DataFrame(columns=["student_id", "level_name", "t_inicio"]))
    assert result["orden_curriculo"] == []
    assert result["transiciones"].empty
    assert result["resumen_global"] == {}
    assert result["resumen_alumno"].empty
    assert result["niveles_omitidos"].empty
    assert result["top_desviaciones"].empty


def test_pure_forward_sequence_is_all_normal_progression(verbs):
    attempts = _attempts_for_sequence(
        "s1", ["tutorials_1", "tutorials_2", "tutorials_3", "variables_1"], verbs
    )
    result = build_navigation_deviation_analysis(attempts)

    transiciones = result["transiciones"]
    assert len(transiciones) == 3
    assert (transiciones["tipo"] == "progresion_normal").all()
    assert (transiciones["distancia_curriculo"] == 1).all()
    assert not transiciones["es_repeticion"].any()
    assert result["resumen_global"]["pct_progresion_normal"] == 100.0
    assert result["resumen_global"]["pct_salto_adelante"] == 0.0
    assert result["resumen_global"]["pct_retroceso"] == 0.0


def test_forward_skip_is_classified_as_salto_adelante(verbs):
    # tutorials_1 -> tutorials_4 salta tutorials_2 y tutorials_3. Un segundo
    # alumno visita esos niveles intermedios para que formen parte del
    # universo de niveles conocido (infer_curriculum_order solo ordena
    # niveles que aparecen en los datos).
    attempts_s1 = _attempts_for_sequence("s1", ["tutorials_1", "tutorials_4"], verbs)
    attempts_s2 = _attempts_for_sequence("s2", ["tutorials_2", "tutorials_3"], verbs)
    attempts = pd.concat([attempts_s1, attempts_s2], ignore_index=True)
    result = build_navigation_deviation_analysis(attempts)

    row = result["transiciones"][result["transiciones"]["student_id"] == "s1"].iloc[0]
    assert row["tipo"] == "salto_adelante"
    assert row["distancia_curriculo"] == 3


def test_backward_move_is_classified_as_retroceso(verbs):
    attempts_s1 = _attempts_for_sequence("s1", ["variables_3", "variables_1"], verbs)
    attempts_s2 = _attempts_for_sequence("s2", ["variables_2"], verbs)
    attempts = pd.concat([attempts_s1, attempts_s2], ignore_index=True)
    result = build_navigation_deviation_analysis(attempts)

    row = result["transiciones"][result["transiciones"]["student_id"] == "s1"].iloc[0]
    assert row["tipo"] == "retroceso"
    assert row["distancia_curriculo"] == -2


def test_revisited_level_is_flagged_as_repeticion(verbs):
    attempts = _attempts_for_sequence("s1", ["tutorials_1", "tutorials_2", "tutorials_1"], verbs)
    result = build_navigation_deviation_analysis(attempts)

    transiciones = result["transiciones"]
    assert transiciones.iloc[0]["es_repeticion"] == False  # noqa: E712, primera vez en tutorials_2
    assert transiciones.iloc[1]["es_repeticion"] == True  # noqa: E712, tutorials_1 ya se habia visitado
    assert result["resumen_global"]["pct_repeticion"] == 50.0


def test_immediate_retry_of_same_level_does_not_count_as_transition(verbs):
    events = [
        level_event("s1", "tutorials_1", verbs["init"], t(0)),
        level_event("s1", "tutorials_1", verbs["completed"], t(1), success=False),
        level_event("s1", "tutorials_1", verbs["init"], t(2)),
        level_event("s1", "tutorials_1", verbs["completed"], t(3), success=True),
        level_event("s1", "tutorials_2", verbs["init"], t(4)),
        level_event("s1", "tutorials_2", verbs["completed"], t(5), success=True),
    ]
    df = prepare_events(events_df(events))
    attempts, _ = build_attempts(df)
    result = build_navigation_deviation_analysis(attempts)

    # Solo una transicion real: tutorials_1 -> tutorials_2. El reintento sobre
    # tutorials_1 se colapsa y no genera una transicion "tutorials_1 -> tutorials_1".
    assert len(result["transiciones"]) == 1
    assert result["transiciones"].iloc[0]["nivel_destino"] == "tutorials_2"


def test_niveles_omitidos_reflects_levels_never_attempted_by_that_student(verbs):
    events = (
        [
            level_event("s1", level, verbs["init"], t(i))
            for i, level in enumerate(["tutorials_1", "tutorials_2", "tutorials_3"])
        ]
        + [
            level_event("s2", level, verbs["init"], t(i + 10))
            for i, level in enumerate(["tutorials_1", "tutorials_2"])
        ]
    )
    df = prepare_events(events_df(events))
    attempts, _ = build_attempts(df)
    result = build_navigation_deviation_analysis(attempts)

    omitidos_s2 = result["niveles_omitidos"]
    omitidos_s2 = omitidos_s2[omitidos_s2["student_id"] == "s2"]["level_name"].tolist()
    assert omitidos_s2 == ["tutorials_3"]

    omitidos_s1 = result["niveles_omitidos"]
    omitidos_s1 = omitidos_s1[omitidos_s1["student_id"] == "s1"]["level_name"].tolist()
    assert omitidos_s1 == []


def test_resumen_alumno_has_one_row_per_student_with_pct_niveles_omitidos(verbs):
    events = (
        [
            level_event("s1", level, verbs["init"], t(i))
            for i, level in enumerate(["tutorials_1", "tutorials_2"])
        ]
        + [level_event("s2", "tutorials_1", verbs["init"], t(20))]
    )
    df = prepare_events(events_df(events))
    attempts, _ = build_attempts(df)
    result = build_navigation_deviation_analysis(attempts)

    resumen = result["resumen_alumno"].set_index("student_id")
    assert set(resumen.index) == {"s1", "s2"}
    # s2 solo aparece en la secuencia de s1 y s2 combinadas: el curriculo
    # inferido tiene 2 niveles (tutorials_1, tutorials_2); s2 solo intento uno.
    assert resumen.loc["s2", "num_niveles_omitidos"] == 1
    assert resumen.loc["s2", "pct_niveles_omitidos"] == 50.0


def test_immediate_retries_are_counted_as_reintentos_consecutivos_not_as_transitions(verbs):
    """Revision manual del localhost: distingue "reintento consecutivo en el

    mismo nivel" (esta prueba) de "revisita a un nivel ya intentado" (ver
    test_revisited_level_is_flagged_as_repeticion) y de "vuelta a un nivel
    anterior" (tipo == "retroceso"): son tres nociones distintas.
    """
    events = [
        level_event("s1", "tutorials_1", verbs["init"], t(0)),
        level_event("s1", "tutorials_1", verbs["completed"], t(1), success=False),
        level_event("s1", "tutorials_1", verbs["init"], t(2)),
        level_event("s1", "tutorials_1", verbs["completed"], t(3), success=False),
        level_event("s1", "tutorials_1", verbs["init"], t(4)),
        level_event("s1", "tutorials_1", verbs["completed"], t(5), success=True),
        level_event("s1", "tutorials_2", verbs["init"], t(6)),
        level_event("s1", "tutorials_2", verbs["completed"], t(7), success=True),
    ]
    df = prepare_events(events_df(events))
    attempts, _ = build_attempts(df)
    result = build_navigation_deviation_analysis(attempts)

    resumen = result["resumen_alumno"].set_index("student_id")
    assert resumen.loc["s1", "num_reintentos_consecutivos"] == 2
    assert result["resumen_global"]["total_reintentos_consecutivos"] == 2
    # Solo una transicion real (tutorials_1 -> tutorials_2): los reintentos
    # consecutivos no generan filas en "transiciones".
    assert len(result["transiciones"]) == 1


def test_retroceso_and_revisita_can_overlap_and_are_reported_separately(verbs):
    # variables_1 -> variables_3 -> variables_1: la segunda transicion vuelve
    # a un nivel de posicion anterior (retroceso) que YA se habia intentado
    # (revisita): debe contar en ambas categorías, no repartirse entre ellas.
    attempts = _attempts_for_sequence(
        "s1", ["variables_1", "variables_3", "variables_1"], verbs
    )
    result = build_navigation_deviation_analysis(attempts)

    transiciones = result["transiciones"]
    segunda = transiciones.iloc[1]
    assert segunda["tipo"] == "retroceso"
    assert segunda["es_repeticion"] == True  # noqa: E712
    assert result["resumen_global"]["pct_retroceso"] == 50.0
    assert result["resumen_global"]["pct_repeticion"] == 50.0
    assert result["resumen_global"]["pct_retroceso_y_revisita"] == 50.0


def test_top_desviaciones_excludes_normal_progression_and_aggregates_across_students(verbs):
    # Dos alumnos con el mismo retroceso concreto: debe aparecer una sola fila con veces=2.
    attempts_s1 = _attempts_for_sequence("s1", ["variables_3", "variables_1"], verbs)
    attempts_s2 = _attempts_for_sequence("s2", ["variables_3", "variables_1"], verbs)
    attempts = pd.concat([attempts_s1, attempts_s2], ignore_index=True)

    result = build_navigation_deviation_analysis(attempts)
    top = result["top_desviaciones"]

    assert (top["tipo"] != "progresion_normal").all()
    row = top[(top["nivel_origen"] == "variables_3") & (top["nivel_destino"] == "variables_1")]
    assert row.iloc[0]["veces"] == 2


# --- Auditoria tecnica de transiciones hacia un nivel posterior no consecutivo ---


def test_non_consecutive_audit_returns_empty_for_empty_attempts():
    empty = pd.DataFrame(columns=["student_id", "level_name", "t_inicio"])
    result = build_non_consecutive_transition_audit(empty)
    assert result.empty
    assert "posible_explicacion_tecnica" in result.columns


def test_non_consecutive_audit_flags_missing_intermediate_events(verbs):
    # tutorials_1 -> tutorials_4 salta tutorials_2 y tutorials_3 en el orden
    # curricular; un segundo alumno los visita para que existan en el orden
    # inferido, pero s1 nunca tiene eventos registrados en ellos.
    attempts_s1 = _attempts_for_sequence("s1", ["tutorials_1", "tutorials_4"], verbs)
    attempts_s2 = _attempts_for_sequence("s2", ["tutorials_2", "tutorials_3"], verbs)
    attempts = pd.concat([attempts_s1, attempts_s2], ignore_index=True)

    audit = build_non_consecutive_transition_audit(attempts)
    row = audit[audit["student_id"] == "s1"].iloc[0]

    assert row["nivel_origen"] == "tutorials_1"
    assert row["nivel_destino"] == "tutorials_4"
    assert row["posicion_destino"] - row["posicion_origen"] == 3
    assert row["niveles_intermedios"] == "tutorials_2, tutorials_3"
    assert row["intermedios_con_evento_registrado"] == False  # noqa: E712
    assert "no hay eventos registrados" in row["posible_explicacion_tecnica"]
    assert "primer nivel con actividad registrada" in row["posible_explicacion_tecnica"]
    assert row["diferencia_minutos"] is not None


def test_non_consecutive_audit_detects_intermediate_events_present(verbs):
    # s1 SI tiene un evento en tutorials_2 (intermedio), aunque no justo antes
    # del salto: el resto de la secuencia lo separa de tutorials_1 -> tutorials_4.
    attempts_s1 = _attempts_for_sequence(
        "s1", ["tutorials_1", "tutorials_2", "tutorials_1", "tutorials_4"], verbs
    )
    attempts_s2 = _attempts_for_sequence("s2", ["tutorials_3"], verbs)
    attempts = pd.concat([attempts_s1, attempts_s2], ignore_index=True)

    audit = build_non_consecutive_transition_audit(attempts)
    salto = audit[
        (audit["student_id"] == "s1")
        & (audit["nivel_origen"] == "tutorials_1")
        & (audit["nivel_destino"] == "tutorials_4")
    ]
    assert len(salto) == 1
    assert salto.iloc[0]["intermedios_con_evento_registrado"] == True  # noqa: E712
    assert "no de forma consecutiva" in salto.iloc[0]["posible_explicacion_tecnica"]


def test_non_consecutive_audit_uses_session_columns_when_available(verbs):
    # Dos sesiones distintas para s1: la primera cubre tutorials_1 (t=0), la
    # segunda empieza justo antes de tutorials_4 (t=10), que queda como su
    # primer evento. build_sessions necesita el flujo completo de eventos
    # (marcadores de sesion + niveles) para estimar bien el fin de cada sesion.
    events = [
        session_event("s1", verbs["init"], t(-1)),
        level_event("s1", "tutorials_1", verbs["init"], t(0)),
        level_event("s1", "tutorials_1", verbs["completed"], t(1), success=True),
        session_event("s1", verbs["init"], t(9)),
        level_event("s1", "tutorials_4", verbs["init"], t(10)),
        level_event("s1", "tutorials_4", verbs["completed"], t(11), success=True),
        level_event("s2", "tutorials_2", verbs["init"], t(20)),
        level_event("s2", "tutorials_2", verbs["completed"], t(21), success=True),
        level_event("s2", "tutorials_3", verbs["init"], t(22)),
        level_event("s2", "tutorials_3", verbs["completed"], t(23), success=True),
    ]
    df = prepare_events(events_df(events))
    attempts, _ = build_attempts(df)
    sessions = build_sessions(df)
    attempts_with_sessions = assign_attempts_to_sessions(attempts, sessions)

    audit = build_non_consecutive_transition_audit(attempts_with_sessions)
    row = audit[audit["student_id"] == "s1"].iloc[0]
    assert "sesion_destino" in audit.columns
    assert bool(row["es_primer_evento_de_su_sesion"]) is True
