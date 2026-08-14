"""Tests de la comparación estructural entre soluciones (fase 3 del

rediseño hacia preguntas docentes). Todos los escenarios son sintéticos:
no dependen de `data/raw/traces.json`.

Ningún test comprueba comparación con el solucionario, evaluación
pedagógica, similitud entre alumnos, ni lenguaje causal/psicológico en
producción (eso se comprueba explícitamente aquí como algo que NO debe
aparecer, no que se implemente).
"""

from __future__ import annotations

import pandas as pd

from src.blockly_parser import parse_blockly_xml
from src.solution_diff import (
    CONTROL_STRUCTURE_TYPES,
    diff_consecutive_attempts,
    diff_solutions,
)
from src.solution_reconstruction import PROGRESSED
from src.xapi_report import COMPLETED, INIT, prepare_events

from .conftest import events_df, level_event, session_event, t

FORBIDDEN_WORDS = (
    "decisivo", "decisiva", "permitió resolver", "comprendió", "comprendio",
    "corrigió", "corrigio", "entendió", "entendio", "porque el alumno",
    "gracias a", "logró entender", "se dio cuenta",
)


def _assert_no_forbidden_language(text: str) -> None:
    lowered = text.lower()
    for word in FORBIDDEN_WORDS:
        assert word not in lowered, f"Lenguaje no permitido detectado: {word!r} en {text!r}"


# --- Fixtures XML sintéticas ---


def _xml(*, variables: str = "", body: str) -> str:
    return f"<xml><variables>{variables}</variables>{body}</xml>"


def _inner_chain(directions: list[str], id_prefix: str = "r") -> str:
    """Cadena `next` de bloques `movement_rotate` (uno por elemento de

    `directions`, en ese campo DIRECTION), SIN el envoltorio `<xml>`: para
    poder reutilizarla tanto colgada directamente de `start_start` como
    anidada dentro de un hueco `statement`/`value`."""
    inner = ""
    closing = ""
    for i, direction in enumerate(directions):
        inner += f'<block type="movement_rotate" id="{id_prefix}{i}"><field name="DIRECTION">{direction}</field>'
        if i < len(directions) - 1:
            inner += "<next>"
            closing = "</next></block>" + closing
        else:
            closing = "</block>" + closing
    return inner + closing


def _chain_xml(directions: list[str]) -> str:
    """Cadena `next` de N bloques `movement_rotate` colgando directamente

    de `start_start` (nivel superior). `len(directions)` bloques + 1
    (`start_start`) = `len(directions) + 1` bloques en total."""
    return _xml(body=f'<block type="start_start" id="s1"><next>{_inner_chain(directions)}</next></block>')


def _chain_in_statement_xml(directions: list[str]) -> str:
    """Una cadena `next` de N bloques anidada en el hueco `statement:DO` de

    un `controls_repeat` (que a su vez cuelga de `start_start`)."""
    return _xml(
        body=(
            '<block type="start_start" id="s1"><next>'
            '<block type="controls_repeat" id="cr1"><field name="TIMES">5</field>'
            f'<statement name="DO">{_inner_chain(directions)}</statement>'
            "</block></next></block>"
        )
    )


def _distinct_chain_xml(specs: list[tuple[str, dict[str, str]]]) -> str:
    """Cadena `next` de bloques de TIPOS DISTINTOS (a diferencia de

    `_chain_xml`, que repite `movement_rotate`): necesaria para probar
    inserción/eliminación en medio de una cadena, porque bloques del mismo
    tipo comparten firma estructural (el campo no participa en ella) y
    `SequenceMatcher` no puede distinguirlos entre sí sin usar IDs — con
    varios elementos indistinguibles, cuál se alinea con cuál al insertar
    o eliminar uno es ambiguo por diseño (no hay identificador que lo
    determine), así que el escenario deja de ser un test útil de inserción
    limpia. Con tipos distintos la alineación es inequívoca.
    """
    inner = ""
    closing = ""
    for i, (block_type, fields) in enumerate(specs):
        field_xml = "".join(f'<field name="{name}">{value}</field>' for name, value in fields.items())
        inner += f'<block type="{block_type}" id="c{i}">{field_xml}'
        if i < len(specs) - 1:
            inner += "<next>"
            closing = "</next></block>" + closing
        else:
            closing = "</block>" + closing
    return _xml(body=f'<block type="start_start" id="s1"><next>{inner}{closing}</next></block>')


def _chain_with_value_on_second_xml(amount: str) -> str:
    """Cadena de 2 bloques de nivel superior donde el SEGUNDO (no el

    primero) tiene un hueco `value:AMOUNT` con un `math_number`."""
    return _xml(
        body=(
            '<block type="start_start" id="s1"><next>'
            '<block type="movement_rotate" id="r0"><field name="DIRECTION">LEFT</field><next>'
            '<block type="movement_move" id="r1"><field name="DIRECTION">DOWN</field>'
            f'<value name="AMOUNT"><block type="math_number" id="n1"><field name="NUM">{amount}</field></block></value>'
            "</block></next></block></next></block>"
        )
    )


BASE = _xml(
    variables='<variable id="v1">contador</variable>',
    body=(
        '<block type="start_start" id="s1"><next>'
        '<block type="variables_set" id="vs1">'
        '<field name="VAR" id="v1" variableType="">contador</field>'
        '<value name="VALUE"><block type="math_number" id="n1">'
        '<field name="NUM">2</field></block></value>'
        '</block></next></block>'
    ),
)

BASE_REGENERATED_IDS = _xml(
    variables='<variable id="vZZZ">contador</variable>',
    body=(
        '<block type="start_start" id="sZZZ"><next>'
        '<block type="variables_set" id="vsZZZ">'
        '<field name="VAR" id="vZZZ" variableType="">contador</field>'
        '<value name="VALUE"><block type="math_number" id="nZZZ">'
        '<field name="NUM">2</field></block></value>'
        '</block></next></block>'
    ),
)

BASE_LITERAL_CHANGED = _xml(
    variables='<variable id="v1">contador</variable>',
    body=(
        '<block type="start_start" id="s1"><next>'
        '<block type="variables_set" id="vs1">'
        '<field name="VAR" id="v1" variableType="">contador</field>'
        '<value name="VALUE"><block type="math_number" id="n1">'
        '<field name="NUM">3</field></block></value>'
        '</block></next></block>'
    ),
)

BASE_VARIABLE_RENAMED = _xml(
    variables='<variable id="v1">total</variable>',
    body=(
        '<block type="start_start" id="s1"><next>'
        '<block type="variables_set" id="vs1">'
        '<field name="VAR" id="v1" variableType="">total</field>'
        '<value name="VALUE"><block type="math_number" id="n1">'
        '<field name="NUM">2</field></block></value>'
        '</block></next></block>'
    ),
)

BASE_BLOCK_ADDED = _xml(
    variables='<variable id="v1">contador</variable>',
    body=(
        '<block type="start_start" id="s1"><next>'
        '<block type="variables_set" id="vs1">'
        '<field name="VAR" id="v1" variableType="">contador</field>'
        '<value name="VALUE"><block type="math_number" id="n1">'
        '<field name="NUM">2</field></block></value>'
        '<next><block type="movement_rotate" id="mr1">'
        '<field name="DIRECTION">RIGHT</field></block></next>'
        '</block></next></block>'
    ),
)

# --- Escenario 6: bloque que se mueve de una rama (DO0) a otra (ELSE) ---
IF_ELSE_BODY_IN_DO = _xml(
    body=(
        '<block type="start_start" id="s1"><next>'
        '<block type="logic_ifelse" id="ie1">'
        '<value name="IF0"><block type="logic_boolean" id="b1">'
        '<field name="BOOL">TRUE</field></block></value>'
        '<statement name="DO0"><block type="movement_rotate" id="mr1">'
        '<field name="DIRECTION">LEFT</field></block></statement>'
        '</block></next></block>'
    )
)
IF_ELSE_BODY_IN_ELSE = _xml(
    body=(
        '<block type="start_start" id="s1"><next>'
        '<block type="logic_ifelse" id="ie1">'
        '<value name="IF0"><block type="logic_boolean" id="b1">'
        '<field name="BOOL">TRUE</field></block></value>'
        '<statement name="ELSE"><block type="movement_rotate" id="mr1">'
        '<field name="DIRECTION">LEFT</field></block></statement>'
        '</block></next></block>'
    )
)

# --- Escenario 7: if -> if-else (sin introducir ningún tipo no-control nuevo) ---
PLAIN_IF = _xml(
    body=(
        '<block type="start_start" id="s1"><next>'
        '<block type="logic_if" id="li1">'
        '<value name="IF0"><block type="logic_boolean" id="b1">'
        '<field name="BOOL">TRUE</field></block></value>'
        '<statement name="DO0"><block type="movement_rotate" id="mr1">'
        '<field name="DIRECTION">LEFT</field></block></statement>'
        '</block></next></block>'
    )
)
IF_ELSE_NO_NEW_TYPES = _xml(
    body=(
        '<block type="start_start" id="s1"><next>'
        '<block type="logic_ifelse" id="ie1">'
        '<value name="IF0"><block type="logic_boolean" id="b1">'
        '<field name="BOOL">TRUE</field></block></value>'
        '<statement name="DO0"><block type="movement_rotate" id="mr1">'
        '<field name="DIRECTION">LEFT</field></block></statement>'
        '</block></next></block>'
    )
)

# --- Escenario 8: cambia la condición de un bucle (mismo tipo de bloque condición) ---
LOOP_CONDITION_BLUE = _xml(
    body=(
        '<block type="start_start" id="s1"><next>'
        '<block type="controls_whileUntil" id="w1">'
        '<value name="BOOL"><block type="logic_cells_occupied" id="c1">'
        '<field name="TYPE">BLUE</field></block></value>'
        '<statement name="DO"><block type="movement_rotate" id="mr1">'
        '<field name="DIRECTION">LEFT</field></block></statement>'
        '</block></next></block>'
    )
)
LOOP_CONDITION_RED = _xml(
    body=(
        '<block type="start_start" id="s1"><next>'
        '<block type="controls_whileUntil" id="w1">'
        '<value name="BOOL"><block type="logic_cells_occupied" id="c1">'
        '<field name="TYPE">RED</field></block></value>'
        '<statement name="DO"><block type="movement_rotate" id="mr1">'
        '<field name="DIRECTION">LEFT</field></block></statement>'
        '</block></next></block>'
    )
)

# --- Escenario 9: misma lista de tipos, estructura diferente (nesting vs sibling) ---
SIBLINGS_NOT_NESTED = _xml(
    body=(
        '<block type="start_start" id="s1"><next>'
        '<block type="movement_move" id="mm1">'
        '<field name="DIRECTION">DOWN</field>'
        '<next><block type="logic_negate" id="ln1"/></next>'
        '</block>'
        '</next></block>'
    )
)
NESTED_INSTEAD_OF_SIBLING = _xml(
    body=(
        '<block type="start_start" id="s1"><next>'
        '<block type="movement_move" id="mm1">'
        '<field name="DIRECTION">DOWN</field>'
        '<value name="AMOUNT"><block type="logic_negate" id="ln1"/></value>'
        '</block></next></block>'
    )
)

MALFORMED_XML = "<xml><block type='broken'>"


def _parsed(xml_text: str):
    return parse_blockly_xml(xml_text)


# --- Escenario 1: XML iguales con IDs diferentes ---


def test_identical_content_different_ids_is_exactly_same():
    diff = diff_solutions(_parsed(BASE), _parsed(BASE_REGENERATED_IDS))
    assert diff["comparison_available"]
    assert diff["exactly_same"]
    assert diff["structurally_same"]
    assert diff["structure_change_category"] == "no_change"
    assert diff["block_count_delta"] == 0
    _assert_no_forbidden_language(" ".join(diff["summary_facts"]))


# --- Escenario 2: cambio solo en un literal ---


def test_literal_only_change():
    diff = diff_solutions(_parsed(BASE), _parsed(BASE_LITERAL_CHANGED))
    assert not diff["exactly_same"]
    assert diff["structurally_same"]
    assert diff["structure_change_category"] == "content_only_change"
    field_change = diff["field_changes"][0]
    assert field_change["field"] == "NUM"
    assert field_change["before"] == "2"
    assert field_change["after"] == "3"
    assert diff["variables_changed"] == []
    assert diff["block_types_added"] == []
    assert diff["block_types_removed"] == []


# --- Escenario 3: cambio solo en el nombre de una variable ---


def test_variable_rename_only():
    diff = diff_solutions(_parsed(BASE), _parsed(BASE_VARIABLE_RENAMED))
    assert not diff["exactly_same"]
    assert diff["structurally_same"]
    assert diff["structure_change_category"] == "content_only_change"
    assert diff["variables_changed"] == [("contador", "total")]
    assert diff["variables_added"] == []
    assert diff["variables_removed"] == []


# --- Escenario 4: adición de un bloque en next ---


def test_block_added_in_next_sequence():
    diff = diff_solutions(_parsed(BASE), _parsed(BASE_BLOCK_ADDED))
    assert not diff["exactly_same"]
    assert not diff["structurally_same"]
    assert diff["block_count_delta"] == 1
    assert diff["block_types_added"] == ["movement_rotate"]
    assert diff["block_types_removed"] == []
    assert diff["structure_change_category"] == "block_addition_or_removal"
    # El resto de la cadena (start_start, variables_set, math_number) debe
    # seguir alineado: no debe aparecer como eliminado y vuelto a añadir.
    assert "variables_set" not in diff["block_types_added"]
    assert "variables_set" not in diff["block_types_removed"]


# --- Escenario 5: eliminación de un bloque ---


def test_block_removed_from_next_sequence():
    diff = diff_solutions(_parsed(BASE_BLOCK_ADDED), _parsed(BASE))
    assert diff["block_count_delta"] == -1
    assert diff["block_types_removed"] == ["movement_rotate"]
    assert diff["block_types_added"] == []
    assert diff["structure_change_category"] == "block_addition_or_removal"


# --- Escenario 6: bloque que se mueve de una rama a otra ---


def test_block_moves_between_branches():
    diff = diff_solutions(_parsed(IF_ELSE_BODY_IN_DO), _parsed(IF_ELSE_BODY_IN_ELSE))
    assert diff["block_count_delta"] == 0
    assert diff["block_types_added"] == []
    assert diff["block_types_removed"] == []
    assert not diff["structurally_same"]
    assert diff["structure_change_category"] == "structural_reorganization"
    relation_labels_removed = {label for _parent, label, _child in diff["relations_removed"]}
    relation_labels_added = {label for _parent, label, _child in diff["relations_added"]}
    assert "statement:DO0" in relation_labels_removed
    assert "statement:ELSE" in relation_labels_added


# --- Escenario 7: cambio de if a if-else ---


def test_if_to_if_else_is_a_control_structure_change():
    diff = diff_solutions(_parsed(PLAIN_IF), _parsed(IF_ELSE_NO_NEW_TYPES))
    assert diff["block_types_removed"] == ["logic_if"]
    assert diff["block_types_added"] == ["logic_ifelse"]
    assert diff["structure_change_category"] == "control_structure_change"
    assert set(diff["block_types_added"]) | set(diff["block_types_removed"]) <= CONTROL_STRUCTURE_TYPES


# --- Escenario 8: cambia la condición de un bucle ---


def test_loop_condition_field_change():
    diff = diff_solutions(_parsed(LOOP_CONDITION_BLUE), _parsed(LOOP_CONDITION_RED))
    assert diff["structurally_same"]
    assert not diff["exactly_same"]
    assert diff["structure_change_category"] == "content_only_change"
    field_change = diff["field_changes"][0]
    assert field_change["field"] == "TYPE"
    assert field_change["before"] == "BLUE"
    assert field_change["after"] == "RED"


# --- Escenario 9: misma lista de tipos con estructura diferente ---


def test_same_type_multiset_different_structure():
    diff = diff_solutions(_parsed(SIBLINGS_NOT_NESTED), _parsed(NESTED_INSTEAD_OF_SIBLING))
    assert diff["block_count_delta"] == 0
    assert diff["block_types_added"] == []
    assert diff["block_types_removed"] == []
    assert not diff["structurally_same"]
    assert diff["structure_change_category"] == "structural_reorganization"
    assert diff["depth_delta"] == 1


# --- Escenario 10: varios cambios simultáneos ---


def test_multiple_simultaneous_changes():
    combined_before = _xml(
        variables='<variable id="v1">contador</variable>',
        body=(
            '<block type="start_start" id="s1"><next>'
            '<block type="variables_set" id="vs1">'
            '<field name="VAR" id="v1" variableType="">contador</field>'
            '<value name="VALUE"><block type="math_number" id="n1">'
            '<field name="NUM">2</field></block></value>'
            '</block></next></block>'
        ),
    )
    combined_after = _xml(
        variables='<variable id="v1">total</variable>',
        body=(
            '<block type="start_start" id="s1"><next>'
            '<block type="variables_set" id="vs1">'
            '<field name="VAR" id="v1" variableType="">total</field>'
            '<value name="VALUE"><block type="math_number" id="n1">'
            '<field name="NUM">5</field></block></value>'
            '<next><block type="controls_repeat" id="cr1">'
            '<field name="TIMES">10</field>'
            '<statement name="DO"><block type="movement_rotate" id="mr1">'
            '<field name="DIRECTION">LEFT</field></block></statement>'
            '</block></next>'
            '</block></next></block>'
        ),
    )
    diff = diff_solutions(_parsed(combined_before), _parsed(combined_after))
    assert diff["variables_changed"] == [("contador", "total")]
    assert "controls_repeat" in diff["block_types_added"]
    assert "movement_rotate" in diff["block_types_added"]
    assert diff["structure_change_category"] == "multiple_change_types"


# --- Escenario 11 y 12: XML malformado / solución ausente ---


def test_missing_or_unparseable_solution_is_not_comparable():
    diff_both_missing = diff_solutions(None, None)
    assert not diff_both_missing["comparison_available"]
    assert diff_both_missing["structure_change_category"] == "comparison_unavailable"
    assert diff_both_missing["summary_facts"]
    _assert_no_forbidden_language(" ".join(diff_both_missing["summary_facts"]))

    diff_before_missing = diff_solutions(None, _parsed(BASE))
    assert not diff_before_missing["comparison_available"]
    assert "origen" in diff_before_missing["limitations"]

    diff_after_missing = diff_solutions(_parsed(BASE), None)
    assert not diff_after_missing["comparison_available"]
    assert "destino" in diff_after_missing["limitations"]


def test_malformed_xml_never_reaches_diff_solutions_as_a_parsed_object():
    """`diff_solutions` recibe soluciones YA parseadas: un XML malformado se

    convierte en `None` antes de llegar aquí (ver `_row_solution` /
    `parse_blockly_xml`), nunca se le pasa un `ParsedSolution` a medias."""
    import pytest
    from src.blockly_parser import BlocklyParseError

    with pytest.raises(BlocklyParseError):
        parse_blockly_xml(MALFORMED_XML)


# --- Resumen factual (ejemplo del enunciado) ---


def test_summary_facts_use_factual_language_and_mirror_the_allowed_example():
    diff = diff_solutions(_parsed(BASE), _parsed(BASE_BLOCK_ADDED))
    joined = " ".join(diff["summary_facts"])
    _assert_no_forbidden_language(joined)
    assert "se añadió" in joined.lower() or "añadió" in joined.lower()


# --- Helpers para las transiciones (fase 3, `diff_consecutive_attempts`) ---


def _reconstruct(events: list[dict]) -> pd.DataFrame:
    df = prepare_events(events_df(events))
    return diff_consecutive_attempts(df)


# --- Escenario 13-16: los cuatro tipos de transición ---


def test_transition_failure_to_failure():
    events = [
        level_event("a0", "loops_1", INIT, t(0)),
        level_event("a0", "loops_1", PROGRESSED, t(1), extensions={"code": BASE}),
        level_event("a0", "loops_1", COMPLETED, t(2), success=False),
        level_event("a0", "loops_1", INIT, t(3)),
        level_event("a0", "loops_1", PROGRESSED, t(4), extensions={"code": BASE_LITERAL_CHANGED}),
        level_event("a0", "loops_1", COMPLETED, t(5), success=False),
    ]
    result = _reconstruct(events)
    assert len(result) == 1
    assert result.iloc[0]["transition_type"] == "failure_to_failure"
    assert result.iloc[0]["block"] == "Bucles"


def test_transition_failure_to_success():
    events = [
        level_event("a0", "loops_1", INIT, t(0)),
        level_event("a0", "loops_1", PROGRESSED, t(1), extensions={"code": BASE}),
        level_event("a0", "loops_1", COMPLETED, t(2), success=False),
        level_event("a0", "loops_1", INIT, t(3)),
        level_event("a0", "loops_1", PROGRESSED, t(4), extensions={"code": BASE_LITERAL_CHANGED}),
        level_event("a0", "loops_1", COMPLETED, t(5), success=True),
    ]
    result = _reconstruct(events)
    assert result.iloc[0]["transition_type"] == "failure_to_success"


def test_transition_success_to_failure():
    events = [
        level_event("a0", "loops_1", INIT, t(0)),
        level_event("a0", "loops_1", PROGRESSED, t(1), extensions={"code": BASE}),
        level_event("a0", "loops_1", COMPLETED, t(2), success=True),
        level_event("a0", "loops_1", INIT, t(3)),
        level_event("a0", "loops_1", PROGRESSED, t(4), extensions={"code": BASE_LITERAL_CHANGED}),
        level_event("a0", "loops_1", COMPLETED, t(5), success=False),
    ]
    result = _reconstruct(events)
    assert result.iloc[0]["transition_type"] == "success_to_failure"


def test_transition_success_to_success():
    events = [
        level_event("a0", "loops_1", INIT, t(0)),
        level_event("a0", "loops_1", PROGRESSED, t(1), extensions={"code": BASE}),
        level_event("a0", "loops_1", COMPLETED, t(2), success=True),
        level_event("a0", "loops_1", INIT, t(3)),
        level_event("a0", "loops_1", PROGRESSED, t(4), extensions={"code": BASE_LITERAL_CHANGED}),
        level_event("a0", "loops_1", COMPLETED, t(5), success=True),
    ]
    result = _reconstruct(events)
    assert result.iloc[0]["transition_type"] == "success_to_success"


# --- Escenario 17: varios intentos consecutivos ---


def test_several_consecutive_attempts_produce_one_row_per_transition():
    events = [
        level_event("a0", "loops_1", INIT, t(0)),
        level_event("a0", "loops_1", COMPLETED, t(1), success=False),
        level_event("a0", "loops_1", INIT, t(2)),
        level_event("a0", "loops_1", COMPLETED, t(3), success=False),
        level_event("a0", "loops_1", INIT, t(4)),
        level_event("a0", "loops_1", COMPLETED, t(5), success=False),
        level_event("a0", "loops_1", INIT, t(6)),
        level_event("a0", "loops_1", COMPLETED, t(7), success=True),
    ]
    result = _reconstruct(events)
    assert len(result) == 3  # 4 intentos -> 3 transiciones
    assert list(result["from_attempt_idx"]) == [1, 2, 3]
    assert list(result["to_attempt_idx"]) == [2, 3, 4]


# --- Escenario 18: transición inmediatamente anterior al primer éxito ---


def test_immediately_precedes_first_success_is_marked_exactly_once():
    events = [
        level_event("a0", "loops_1", INIT, t(0)),
        level_event("a0", "loops_1", COMPLETED, t(1), success=False),
        level_event("a0", "loops_1", INIT, t(2)),
        level_event("a0", "loops_1", COMPLETED, t(3), success=False),
        level_event("a0", "loops_1", INIT, t(4)),
        level_event("a0", "loops_1", COMPLETED, t(5), success=True),
        level_event("a0", "loops_1", INIT, t(6)),
        level_event("a0", "loops_1", COMPLETED, t(7), success=True),
    ]
    result = _reconstruct(events)
    marked = result[result["immediately_precedes_first_success"]]
    assert len(marked) == 1
    assert marked.iloc[0]["from_attempt_idx"] == 2
    assert marked.iloc[0]["to_attempt_idx"] == 3
    assert marked.iloc[0]["to_success"]


# --- Escenario 19: nivel superado al primer intento ---


def test_level_solved_on_first_attempt_has_no_transitions():
    events = [
        level_event("a0", "loops_1", INIT, t(0)),
        level_event("a0", "loops_1", COMPLETED, t(1), success=True),
        # Un segundo nivel con varios intentos, para comprobar que no
        # interfiere ni se pierde por el primero.
        level_event("a0", "loops_2", INIT, t(10)),
        level_event("a0", "loops_2", COMPLETED, t(11), success=False),
        level_event("a0", "loops_2", INIT, t(12)),
        level_event("a0", "loops_2", COMPLETED, t(13), success=True),
    ]
    result = _reconstruct(events)
    assert "loops_1" not in set(result["level_name"])
    assert len(result[result["level_name"] == "loops_2"]) == 1


# --- Escenario 20: IDs regenerados (a través del pipeline de transiciones) ---


def test_regenerated_ids_across_a_real_transition_are_exactly_same():
    events = [
        level_event("a0", "loops_1", INIT, t(0)),
        level_event("a0", "loops_1", PROGRESSED, t(1), extensions={"code": BASE}),
        level_event("a0", "loops_1", COMPLETED, t(2), success=False),
        level_event("a0", "loops_1", INIT, t(3)),
        level_event("a0", "loops_1", PROGRESSED, t(4), extensions={"code": BASE_REGENERATED_IDS}),
        level_event("a0", "loops_1", COMPLETED, t(5), success=True),
    ]
    result = _reconstruct(events)
    row = result.iloc[0]
    assert row["exactly_same"]
    assert row["structure_change_category"] == "no_change"


# --- same_session / elapsed_seconds en una transición real ---


def test_transition_reports_elapsed_seconds_and_same_session():
    events = [
        session_event("a0", INIT, t(-1)),
        level_event("a0", "loops_1", INIT, t(0)),
        level_event("a0", "loops_1", COMPLETED, t(1), success=False),
        level_event("a0", "loops_1", INIT, t(2)),
        level_event("a0", "loops_1", COMPLETED, t(122), success=True),
    ]
    result = _reconstruct(events)
    row = result.iloc[0]
    assert row["elapsed_seconds"] == 121.0 * 60  # t() está en minutos
    assert row["same_session"]


# --- multiple_completed no debe generar una transición falsa ---


def test_multiple_completed_does_not_create_a_spurious_transition():
    events = [
        level_event("a0", "loops_1", INIT, t(0)),
        level_event("a0", "loops_1", COMPLETED, t(1), success=False),
        level_event("a0", "loops_1", COMPLETED, t(2), success=False),  # multiple_completed
        level_event("a0", "loops_1", INIT, t(3)),
        level_event("a0", "loops_1", COMPLETED, t(4), success=True),
    ]
    result = _reconstruct(events)
    assert len(result) == 1
    assert result.iloc[0]["from_attempt_idx"] == 1
    assert result.iloc[0]["to_attempt_idx"] == 3


# --- Escenario 21: ningún resumen factual usa lenguaje causal/psicológico/diagnóstico ---


def test_no_summary_across_many_scenarios_uses_forbidden_language():
    scenarios = [
        (BASE, BASE_REGENERATED_IDS),
        (BASE, BASE_LITERAL_CHANGED),
        (BASE, BASE_VARIABLE_RENAMED),
        (BASE, BASE_BLOCK_ADDED),
        (BASE_BLOCK_ADDED, BASE),
        (IF_ELSE_BODY_IN_DO, IF_ELSE_BODY_IN_ELSE),
        (PLAIN_IF, IF_ELSE_NO_NEW_TYPES),
        (LOOP_CONDITION_BLUE, LOOP_CONDITION_RED),
        (SIBLINGS_NOT_NESTED, NESTED_INSTEAD_OF_SIBLING),
    ]
    for before_xml, after_xml in scenarios:
        diff = diff_solutions(_parsed(before_xml), _parsed(after_xml))
        _assert_no_forbidden_language(" ".join(diff["summary_facts"]))


def test_output_has_no_more_or_fewer_columns_than_documented():
    from src.solution_diff import TRANSITION_COLUMNS

    events = [
        level_event("a0", "loops_1", INIT, t(0)),
        level_event("a0", "loops_1", COMPLETED, t(1), success=False),
        level_event("a0", "loops_1", INIT, t(2)),
        level_event("a0", "loops_1", COMPLETED, t(3), success=True),
    ]
    result = _reconstruct(events)
    assert list(result.columns) == TRANSITION_COLUMNS


# =====================================================================
# Regresión: doble recorrido de cadenas `next` (auditoría de calidad)
#
# Estos tests reproducen exactamente la laguna encontrada en la auditoría:
# `_align_and_diff_block` volvía a aplanar y recorrer `.next` para cada
# elemento que YA estaba siendo iterado por el `_diff_block_sequence` que
# lo llamó, multiplicando `field_changes` de forma explosiva en cadenas
# largas (hasta 1040 cambios reportados sobre una solución de 41 bloques
# en datos reales). Cada test verifica no solo la CATEGORÍA resultante,
# sino el CONTEO EXACTO y la ausencia de rutas duplicadas.
# =====================================================================


def _field_change_keys(diff: dict) -> list[tuple]:
    return [(fc["context"], fc["field"], fc["before"], fc["after"]) for fc in diff["field_changes"]]


def _assert_field_changes_unique(diff: dict) -> None:
    keys = _field_change_keys(diff)
    assert len(keys) == len(set(keys)), f"field_changes contiene rutas duplicadas: {keys}"


def _assert_summary_facts_unique(diff: dict) -> None:
    facts = diff["summary_facts"]
    assert len(facts) == len(set(facts)), f"summary_facts contiene frases repetidas: {facts}"


# --- 1. Cadena de 3 bloques, cambio de campo únicamente en el segundo ---


def test_regression_chain_of_three_change_only_in_second():
    before = _chain_xml(["LEFT", "UP", "DOWN"])
    after = _chain_xml(["LEFT", "RIGHT", "DOWN"])
    diff = diff_solutions(_parsed(before), _parsed(after))
    assert len(diff["field_changes"]) == 1
    fc = diff["field_changes"][0]
    assert fc["field"] == "DIRECTION" and fc["before"] == "UP" and fc["after"] == "RIGHT"
    _assert_field_changes_unique(diff)
    assert diff["structure_change_category"] == "content_only_change"


# --- 2. Cadena de 4 bloques, cambio únicamente en el último ---


def test_regression_chain_of_four_change_only_in_last():
    before = _chain_xml(["LEFT", "UP", "DOWN", "RIGHT"])
    after = _chain_xml(["LEFT", "UP", "DOWN", "LEFT"])
    diff = diff_solutions(_parsed(before), _parsed(after))
    assert len(diff["field_changes"]) == 1
    fc = diff["field_changes"][0]
    assert fc["before"] == "RIGHT" and fc["after"] == "LEFT"
    _assert_field_changes_unique(diff)


# --- 3. Cadena de 4 bloques, dos cambios reales en posiciones distintas ---


def test_regression_chain_of_four_two_real_changes_exactly_two_reported():
    before = _chain_xml(["LEFT", "UP", "DOWN", "RIGHT"])
    after = _chain_xml(["RIGHT", "UP", "LEFT", "RIGHT"])  # posiciones 0 y 2 cambian
    diff = diff_solutions(_parsed(before), _parsed(after))
    assert len(diff["field_changes"]) == 2
    _assert_field_changes_unique(diff)
    values = {(fc["before"], fc["after"]) for fc in diff["field_changes"]}
    assert values == {("LEFT", "RIGHT"), ("DOWN", "LEFT")}


# --- 4. Cambio de literal en un bloque después del primer elemento ---


def test_regression_literal_change_after_first_element():
    before = _xml(
        body=(
            '<block type="start_start" id="s1"><next>'
            '<block type="movement_rotate" id="r0"><field name="DIRECTION">LEFT</field><next>'
            '<block type="math_number" id="n1"><field name="NUM">2</field></block>'
            "</next></block></next></block>"
        )
    )
    after = _xml(
        body=(
            '<block type="start_start" id="s1"><next>'
            '<block type="movement_rotate" id="r0"><field name="DIRECTION">LEFT</field><next>'
            '<block type="math_number" id="n1"><field name="NUM">9</field></block>'
            "</next></block></next></block>"
        )
    )
    diff = diff_solutions(_parsed(before), _parsed(after))
    assert len(diff["field_changes"]) == 1
    assert diff["field_changes"][0] == {
        "context": "top_level[0][2]", "block_type": "math_number", "field": "NUM", "before": "2", "after": "9",
    }
    _assert_field_changes_unique(diff)


# --- 5. Cambio en un bloque anidado en `statement`, cuya secuencia tiene varios elementos ---


def test_regression_field_change_inside_a_multi_element_statement_chain():
    before = _chain_in_statement_xml(["LEFT", "UP", "DOWN"])
    after = _chain_in_statement_xml(["LEFT", "RIGHT", "DOWN"])
    diff = diff_solutions(_parsed(before), _parsed(after))
    assert len(diff["field_changes"]) == 1
    fc = diff["field_changes"][0]
    assert fc["before"] == "UP" and fc["after"] == "RIGHT"
    assert "statement:DO" in fc["context"]
    _assert_field_changes_unique(diff)


# --- 6. Cambio en una relación `value` situada en un bloque no inicial de una cadena ---


def test_regression_value_change_on_a_non_initial_chain_block():
    before = _chain_with_value_on_second_xml("2")
    after = _chain_with_value_on_second_xml("7")
    diff = diff_solutions(_parsed(before), _parsed(after))
    assert len(diff["field_changes"]) == 1
    fc = diff["field_changes"][0]
    assert fc["before"] == "2" and fc["after"] == "7"
    assert "value:AMOUNT" in fc["context"]
    _assert_field_changes_unique(diff)


# --- 7. Varios bloques consecutivos estructuralmente iguales, cambio en uno solo ---


def test_regression_several_structurally_identical_consecutive_blocks_one_changes():
    # 4 movement_rotate consecutivos, misma firma estructural (el campo no
    # participa en ella): cambia solo el tercero.
    before = _chain_xml(["UP", "UP", "UP", "UP"])
    after = _chain_xml(["UP", "UP", "DOWN", "UP"])
    diff = diff_solutions(_parsed(before), _parsed(after))
    assert len(diff["field_changes"]) == 1
    fc = diff["field_changes"][0]
    assert fc["before"] == "UP" and fc["after"] == "DOWN"
    _assert_field_changes_unique(diff)
    assert diff["block_count_delta"] == 0
    assert diff["block_types_added"] == [] and diff["block_types_removed"] == []


# --- 8. Inserción en mitad de una cadena, sin duplicar cambios posteriores ---


def test_regression_insertion_in_the_middle_does_not_duplicate_later_changes():
    before = _distinct_chain_xml([
        ("movement_rotate", {"DIRECTION": "LEFT"}), ("logic_negate", {}), ("text", {"TEXT": "hola"}),
    ])
    after = _distinct_chain_xml([
        ("movement_rotate", {"DIRECTION": "LEFT"}), ("movement_move", {"DIRECTION": "DOWN"}),
        ("logic_negate", {}), ("text", {"TEXT": "hola"}),
    ])
    diff = diff_solutions(_parsed(before), _parsed(after))
    assert diff["block_count_delta"] == 1
    assert diff["block_types_added"] == ["movement_move"]
    _assert_field_changes_unique(diff)
    # movement_rotate, logic_negate y text no cambiaron: no debe haber
    # ningún field_change espurio sobre ellos por culpa de la inserción.
    assert diff["field_changes"] == []
    assert diff["structure_change_category"] == "block_addition_or_removal"


def test_regression_insertion_in_the_middle_alongside_a_real_change():
    before = _distinct_chain_xml([
        ("movement_rotate", {"DIRECTION": "LEFT"}), ("logic_negate", {}), ("text", {"TEXT": "hola"}),
    ])
    after = _distinct_chain_xml([
        ("movement_rotate", {"DIRECTION": "LEFT"}), ("movement_move", {"DIRECTION": "DOWN"}),
        ("logic_negate", {}), ("text", {"TEXT": "adios"}),
    ])
    diff = diff_solutions(_parsed(before), _parsed(after))
    _assert_field_changes_unique(diff)
    assert len(diff["field_changes"]) == 1
    assert diff["field_changes"][0]["before"] == "hola"
    assert diff["field_changes"][0]["after"] == "adios"


# --- 9. Eliminación en mitad de una cadena, sin duplicar cambios ---


def test_regression_deletion_in_the_middle_does_not_duplicate_later_changes():
    before = _distinct_chain_xml([
        ("movement_rotate", {"DIRECTION": "LEFT"}), ("movement_move", {"DIRECTION": "DOWN"}),
        ("logic_negate", {}), ("text", {"TEXT": "hola"}),
    ])
    after = _distinct_chain_xml([
        ("movement_rotate", {"DIRECTION": "LEFT"}), ("logic_negate", {}), ("text", {"TEXT": "hola"}),
    ])
    diff = diff_solutions(_parsed(before), _parsed(after))
    assert diff["block_count_delta"] == -1
    assert diff["block_types_removed"] == ["movement_move"]
    _assert_field_changes_unique(diff)
    assert diff["field_changes"] == []
    assert diff["structure_change_category"] == "block_addition_or_removal"


def test_regression_deletion_in_the_middle_alongside_a_real_change():
    before = _distinct_chain_xml([
        ("movement_rotate", {"DIRECTION": "LEFT"}), ("movement_move", {"DIRECTION": "DOWN"}),
        ("logic_negate", {}), ("text", {"TEXT": "hola"}),
    ])
    after = _distinct_chain_xml([
        ("movement_rotate", {"DIRECTION": "LEFT"}), ("logic_negate", {}), ("text", {"TEXT": "adios"}),
    ])
    diff = diff_solutions(_parsed(before), _parsed(after))
    _assert_field_changes_unique(diff)
    assert len(diff["field_changes"]) == 1
    assert diff["field_changes"][0]["before"] == "hola"
    assert diff["field_changes"][0]["after"] == "adios"


# --- 10. Caso mínimo equivalente a alu_a/tutorials_3 ---


def test_regression_minimal_case_equivalent_to_alu_a_tutorials_3():
    """Un único cambio real (en el segundo de dos bloques encadenados) debe

    producir una única entrada en `field_changes` — no dos, como ocurría
    con el error detectado en la auditoría real sobre este mismo caso."""
    before = _xml(
        body=(
            '<block type="start_start" id="s1"><next>'
            '<block type="movement_move_laser" id="a1"><field name="DIRECTION">RIGHT</field>'
            '<value name="AMOUNT"><block type="math_number" id="n1"><field name="NUM">2</field></block></value>'
            "<next>"
            '<block type="movement_laser_change_intensity" id="a2">'
            '<value name="AMOUNT"><block type="math_number" id="n2"><field name="NUM">0</field></block></value>'
            "</block></next></block></next></block>"
        )
    )
    after = before.replace(
        '<block type="math_number" id="n2"><field name="NUM">0</field></block>',
        '<block type="math_number" id="n2"><field name="NUM">1</field></block>',
    )
    diff = diff_solutions(_parsed(before), _parsed(after))
    assert len(diff["field_changes"]) == 1
    fc = diff["field_changes"][0]
    assert fc["block_type"] == "math_number" and fc["before"] == "0" and fc["after"] == "1"
    _assert_field_changes_unique(diff)
    assert diff["structure_change_category"] == "content_only_change"


# --- 11. Caso equivalente a alu_d/variables_2: 3 math_number, 1 cambia ---


def test_regression_three_math_number_blocks_only_one_changes():
    """Réplica mínima del caso real `alu_d/variables_2`: varios bloques

    `math_number` en distintas posiciones (no ambiguas: cada uno dentro de
    su propio hueco `value`), de los que solo uno cambia. No deben
    aparecer más de los cambios reales (el error real informaba de 32
    cambios sobre una solución con solo 3 bloques `math_number`)."""

    def build(v1: str, v2: str, v3: str) -> str:
        return _xml(
            body=(
                '<block type="start_start" id="s1"><next>'
                '<block type="movement_move" id="m1"><field name="DIRECTION">DOWN</field>'
                f'<value name="AMOUNT"><block type="math_number" id="n1"><field name="NUM">{v1}</field></block></value>'
                "<next>"
                '<block type="movement_move" id="m2"><field name="DIRECTION">UP</field>'
                f'<value name="AMOUNT"><block type="math_number" id="n2"><field name="NUM">{v2}</field></block></value>'
                "<next>"
                '<block type="movement_move" id="m3"><field name="DIRECTION">LEFT</field>'
                f'<value name="AMOUNT"><block type="math_number" id="n3"><field name="NUM">{v3}</field></block></value>'
                "</block></next></block></next></block></next></block>"
            )
        )

    before = build("2", "5", "2")
    after = build("2", "5", "1")  # solo el tercero cambia (2 -> 1)
    diff = diff_solutions(_parsed(before), _parsed(after))
    assert diff["blocks_before"] == diff["blocks_after"] == 7  # start_start + 3*(movement_move+math_number)
    assert len(diff["field_changes"]) == 1, (
        f"se esperaba exactamente 1 cambio real, se obtuvieron {len(diff['field_changes'])}: {diff['field_changes']}"
    )
    fc = diff["field_changes"][0]
    assert fc["before"] == "2" and fc["after"] == "1"
    _assert_field_changes_unique(diff)
    assert diff["summary_facts"].count(diff["summary_facts"][0]) == 1


# --- 12. Cadena larga: el número de operaciones no crece de forma explosiva ---


def test_regression_long_chain_does_not_blow_up():
    """Con una cadena larga (20 bloques) y un único cambio real, el número

    de `field_changes` reportados debe seguir siendo exactamente 1 — con
    el error de la auditoría, una cadena de esta longitud multiplicaba el
    cambio decenas de veces (hasta cientos en cadenas reales más largas)."""
    n = 20
    directions_before = ["UP"] * n
    directions_after = list(directions_before)
    directions_after[15] = "DOWN"  # un único cambio, cerca del final
    before = _chain_xml(directions_before)
    after = _chain_xml(directions_after)
    diff = diff_solutions(_parsed(before), _parsed(after))
    assert diff["blocks_before"] == diff["blocks_after"] == n + 1
    assert len(diff["field_changes"]) == 1
    _assert_field_changes_unique(diff)


# --- Invariantes globales de no-duplicación, aplicados a todos los escenarios de regresión ---


def test_regression_no_duplicate_field_change_routes_across_all_scenarios():
    scenarios = [
        (_chain_xml(["LEFT", "UP", "DOWN"]), _chain_xml(["LEFT", "RIGHT", "DOWN"])),
        (_chain_xml(["LEFT", "UP", "DOWN", "RIGHT"]), _chain_xml(["LEFT", "UP", "DOWN", "LEFT"])),
        (_chain_in_statement_xml(["LEFT", "UP", "DOWN"]), _chain_in_statement_xml(["LEFT", "RIGHT", "DOWN"])),
        (_chain_with_value_on_second_xml("2"), _chain_with_value_on_second_xml("7")),
        (_chain_xml(["UP"] * 10), _chain_xml(["UP"] * 8 + ["DOWN"] + ["UP"])),
    ]
    for before_xml, after_xml in scenarios:
        diff = diff_solutions(_parsed(before_xml), _parsed(after_xml))
        _assert_field_changes_unique(diff)
        _assert_summary_facts_unique(diff)


def test_regression_aggregate_changes_match_verifiable_xml_ground_truth():
    """Los cambios agregados (número de bloques, tipos añadidos/eliminados)

    deben coincidir con lo verificable directamente en el XML sintético,
    no solo con lo que informe `field_changes`."""
    before = _distinct_chain_xml([
        ("movement_rotate", {"DIRECTION": "LEFT"}), ("logic_negate", {}), ("text", {"TEXT": "hola"}),
    ])  # start_start + 3 = 4 bloques
    after = _distinct_chain_xml([
        ("movement_rotate", {"DIRECTION": "LEFT"}), ("movement_move", {"DIRECTION": "DOWN"}),
        ("logic_negate", {}), ("text", {"TEXT": "hola"}), ("logic_boolean", {"BOOL": "TRUE"}),
    ])  # start_start + 5 = 6 bloques, 2 insertados (movement_move, logic_boolean)
    diff = diff_solutions(_parsed(before), _parsed(after))
    assert diff["blocks_before"] == 4
    assert diff["blocks_after"] == 6
    assert diff["block_count_delta"] == 2
    _assert_field_changes_unique(diff)
    # movement_rotate, logic_negate y text reaparecen sin cambios: no deben
    # generar field_changes.
    assert diff["field_changes"] == []
