"""Tests del parser de soluciones Blockly (fase 1 del rediseño hacia

preguntas docentes): estructura extraída, y las dos representaciones
normalizadas (exacta y estructural) y sus hashes. No evalúa corrección
pedagógica ni compara con el solucionario docente (fuera de alcance de
esta fase).
"""

from __future__ import annotations

import pytest

from src.blockly_parser import (
    BlocklyParseError,
    exact_solution_hash,
    parse_blockly_xml,
    structural_solution_hash,
    summarize_solution,
)

SIMPLE_XML = """
<xml>
    <variables>
        <variable id="var1">contador</variable>
    </variables>
    <block type="start_start" id="start_a" x="10" y="-30">
        <next>
            <block type="variables_set" id="set_a">
                <field name="VAR" id="var1" variableType="">contador</field>
                <value name="VALUE">
                    <block type="math_number" id="num_a">
                        <field name="NUM">2</field>
                    </block>
                </value>
                <next>
                    <block type="movement_move" id="move_a">
                        <field name="DIRECTION">DOWN</field>
                        <value name="AMOUNT">
                            <block type="variables_get" id="get_a">
                                <field name="VAR" id="var1" variableType="">contador</field>
                            </block>
                        </value>
                    </block>
                </next>
            </block>
        </next>
    </block>
</xml>
"""


def _with_regenerated_ids(xml_text: str) -> str:
    """Mismo contenido lógico, IDs de bloque y de variable distintos

    (simula una recarga de workspace, ver auditoría: ~10% de los niveles
    regeneran IDs entre snapshots)."""
    replacements = {
        "start_a": "start_zzzz",
        "set_a": "set_zzzz",
        "num_a": "num_zzzz",
        "move_a": "move_zzzz",
        "get_a": "get_zzzz",
        "var1": "varZZZZ",
    }
    text = xml_text
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


# --- Estructura extraída ---


def test_parser_extracts_block_types_frequency_and_totals():
    parsed = parse_blockly_xml(SIMPLE_XML)
    summary = summarize_solution(parsed)
    assert summary["block_types"] == [
        "math_number", "movement_move", "start_start", "variables_get", "variables_set",
    ]
    assert summary["type_frequency"] == {
        "start_start": 1, "variables_set": 1, "math_number": 1, "movement_move": 1, "variables_get": 1,
    }
    assert summary["total_blocks"] == 5
    assert summary["top_level_blocks"] == ["start_start"]
    assert summary["top_level_block_count"] == 1


def test_parser_extracts_variables_declared_and_used():
    parsed = parse_blockly_xml(SIMPLE_XML)
    summary = summarize_solution(parsed)
    assert summary["variables_declared"] == ["contador"]
    assert summary["variables_used"] == ["contador", "contador"]


def test_parser_extracts_literals():
    parsed = parse_blockly_xml(SIMPLE_XML)
    summary = summarize_solution(parsed)
    assert summary["numeric_literals"] == ["2"]
    assert summary["text_literals"] == []


def test_parser_extracts_relations_next_statement_value():
    parsed = parse_blockly_xml(SIMPLE_XML)
    summary = summarize_solution(parsed)
    relation_types = {kind for _src, _dst, kind in summary["relations"]}
    assert "next" in relation_types
    assert "value:VALUE" in relation_types
    assert "value:AMOUNT" in relation_types


def test_parser_computes_max_depth():
    parsed = parse_blockly_xml(SIMPLE_XML)
    summary = summarize_solution(parsed)
    # start_start(1) -next-> variables_set(1) -value-> math_number(2)
    #                                          -next-> movement_move(1) -value-> variables_get(2)
    assert summary["max_depth"] == 2


def test_parser_detects_hanging_top_level_blocks():
    xml_with_hanging = SIMPLE_XML.replace(
        "</xml>",
        '<block type="text" id="loose_a"><field name="TEXT">suelto</field></block></xml>',
    )
    parsed = parse_blockly_xml(xml_with_hanging)
    summary = summarize_solution(parsed)
    assert summary["top_level_block_count"] == 2
    assert summary["top_level_blocks"] == ["start_start", "text"]


# --- Escenario 9: XML malformado ---


def test_malformed_xml_raises_parse_error():
    with pytest.raises(BlocklyParseError):
        parse_blockly_xml("<xml><block type='start_start'>")


def test_empty_or_missing_code_raises_parse_error():
    with pytest.raises(BlocklyParseError):
        parse_blockly_xml("")
    with pytest.raises(BlocklyParseError):
        parse_blockly_xml(None)  # type: ignore[arg-type]


def test_wrong_root_element_raises_parse_error():
    with pytest.raises(BlocklyParseError):
        parse_blockly_xml("<not_xml><block type='start_start'/></not_xml>")


# --- Escenario 5: XML equivalentes con IDs diferentes ---


def test_regenerated_ids_do_not_change_exact_or_structural_hash():
    parsed_a = parse_blockly_xml(SIMPLE_XML)
    parsed_b = parse_blockly_xml(_with_regenerated_ids(SIMPLE_XML))
    assert exact_solution_hash(parsed_a) == exact_solution_hash(parsed_b)
    assert structural_solution_hash(parsed_a) == structural_solution_hash(parsed_b)


# --- Escenario 6: misma lista de bloques, estructura diferente ---


def test_same_block_multiset_different_structure_changes_structural_hash():
    # Mismo conjunto de tipos (start_start, variables_set, math_number,
    # movement_move, variables_get) pero movement_move fuera de la cadena
    # `next` (como bloque de nivel superior, código suelto) en vez de
    # encadenado: la FORMA del árbol cambia aunque los tipos usados sean
    # los mismos.
    rearranged = """
    <xml>
        <variables><variable id="var1">contador</variable></variables>
        <block type="start_start" id="start_a" x="10" y="-30">
            <next>
                <block type="variables_set" id="set_a">
                    <field name="VAR" id="var1" variableType="">contador</field>
                    <value name="VALUE">
                        <block type="math_number" id="num_a"><field name="NUM">2</field></block>
                    </value>
                </block>
            </next>
        </block>
        <block type="movement_move" id="move_a">
            <field name="DIRECTION">DOWN</field>
            <value name="AMOUNT">
                <block type="variables_get" id="get_a">
                    <field name="VAR" id="var1" variableType="">contador</field>
                </block>
            </value>
        </block>
    </xml>
    """
    parsed_a = parse_blockly_xml(SIMPLE_XML)
    parsed_b = parse_blockly_xml(rearranged)
    summary_a = summarize_solution(parsed_a)
    summary_b = summarize_solution(parsed_b)
    assert summary_a["type_frequency"] == summary_b["type_frequency"], (
        "El escenario debe partir del mismo multiconjunto de tipos de bloque"
    )
    assert structural_solution_hash(parsed_a) != structural_solution_hash(parsed_b)
    assert exact_solution_hash(parsed_a) != exact_solution_hash(parsed_b)


# --- Escenario 7: cambio de nombre de variable ---


def test_variable_rename_changes_exact_hash_but_not_structural_hash():
    renamed = SIMPLE_XML.replace(">contador<", ">total<")
    parsed_a = parse_blockly_xml(SIMPLE_XML)
    parsed_b = parse_blockly_xml(renamed)
    assert exact_solution_hash(parsed_a) != exact_solution_hash(parsed_b)
    assert structural_solution_hash(parsed_a) == structural_solution_hash(parsed_b)


# --- Escenario 8: cambio de literal ---


def test_literal_change_changes_exact_hash_but_not_structural_hash():
    changed_literal = SIMPLE_XML.replace('<field name="NUM">2</field>', '<field name="NUM">5</field>')
    parsed_a = parse_blockly_xml(SIMPLE_XML)
    parsed_b = parse_blockly_xml(changed_literal)
    assert exact_solution_hash(parsed_a) != exact_solution_hash(parsed_b)
    assert structural_solution_hash(parsed_a) == structural_solution_hash(parsed_b)


def test_identical_solutions_produce_identical_hashes():
    parsed_a = parse_blockly_xml(SIMPLE_XML)
    parsed_b = parse_blockly_xml(SIMPLE_XML)
    assert exact_solution_hash(parsed_a) == exact_solution_hash(parsed_b)
    assert structural_solution_hash(parsed_a) == structural_solution_hash(parsed_b)
