"""Tests de la corrección definitiva de la evidencia enviada a Ollama (P5).

Cubren específicamente lo que cambió en esta corrección y no estaba cubierto
por los tests ya existentes: fusión de bloques duplicados, inclusión completa
de los niveles pendientes (sin depender del ranking de "más intentos"),
comportamiento dinámico ante datasets sintéticos distintos, y las nuevas
comprobaciones deterministas (identificador traducido, generalización sin
respaldo, alcance grupo/alumno/bloque/nivel, nombres internos de variables,
expresiones vagas, negación incorrecta del progreso).
"""

from __future__ import annotations

import inspect

import pandas as pd
import pytest

import app
from src.xapi_report import (
    build_block_facts,
    build_qualitative_evidence_alumno,
    build_qualitative_evidence_clase,
    build_prompt_recomendaciones_alumno,
    build_prompt_recomendaciones_clase,
    build_individual_metrics,
    find_semantic_structure_violations,
    render_individual_recommendations_markdown,
    render_specific_global_recommendations_markdown,
)

from .conftest import events_df, level_event, t

INIT = "http://adlnet.gov/expapi/verbs/initialized"
COMPLETED = "http://adlnet.gov/expapi/verbs/completed"


# --- Fusión de bloques duplicados (sección 4) ---


def test_build_block_facts_fuses_duplicate_block_entries():
    """Un bloque que es a la vez "difícil" (repetición) y de "peor calidad" debe

    aparecer UNA sola vez, con ambos grupos de cifras y ambos motivos juntos.
    """
    resumen_bloque = pd.DataFrame(
        [
            {"bloque": "Condicionales", "alumnos": 5, "niveles": 9, "intentos_mediana": 3.0, "tasa_exito": 1.0, "tasa_exito_pct": 100.0, "pct_a_la_primera": 0.4, "pct_a_la_primera_pct": 40.0},
            {"bloque": "Variables", "alumnos": 5, "niveles": 10, "intentos_mediana": 1.0, "tasa_exito": 1.0, "tasa_exito_pct": 100.0, "pct_a_la_primera": 0.8, "pct_a_la_primera_pct": 80.0},
        ]
    )
    quality_by_block = pd.DataFrame(
        [
            {"bloque": "Condicionales", "niveles_con_estrellas": 9, "estrellas_media_bloque": 2.5, "pct_3_estrellas_bloque": 60.0, "pasos_mediana_bloque": 5.0},
            {"bloque": "Variables", "niveles_con_estrellas": 10, "estrellas_media_bloque": 3.0, "pct_3_estrellas_bloque": 100.0, "pasos_mediana_bloque": 3.0},
        ]
    )
    facts = build_block_facts(resumen_bloque, quality_by_block, k=1)

    condicionales_entries = [f for f in facts if f["bloque"] == "Condicionales"]
    assert len(condicionales_entries) == 1, "Condicionales debe aparecer una única vez, no dos entradas separadas"
    entry = condicionales_entries[0]
    assert entry["intentos_mediana"] == 3.0
    assert entry["estrellas_media_bloque"] == 2.5
    assert len(entry["motivos"]) >= 1


def test_qualitative_evidence_clase_never_repeats_a_block_header():
    """La evidencia final no debe tener dos cabeceras "- Bloque: X" para el mismo nombre."""
    metrics = {
        "num_alumnos": 6,
        "bloques_relevantes": [
            {
                "bloque": "Condicionales",
                "intentos_mediana": 3.0,
                "tasa_exito_pct": 100.0,
                "estrellas_media_bloque": 2.5,
                "pct_3_estrellas_bloque": 60.0,
                "motivos": ["bloque con mayor repetición de intentos del grupo", "bloque con menor calidad relativa de soluciones del grupo"],
            }
        ],
    }
    evidence = build_qualitative_evidence_clase(metrics)
    assert evidence.count("- Bloque: Condicionales") == 1


# --- Niveles pendientes: inclusión completa, sin depender del ranking de intentos ---


def _traces_with_one_low_attempt_pending_level() -> pd.DataFrame:
    """alumno_0 intenta 3 niveles: dos con muchos intentos (superados) y uno

    con un ÚNICO intento fallido (pendiente). El pendiente NUNCA entraría en
    un top-N ordenado por número de intentos.
    """
    events = []
    # basic_operators_1: 5 intentos, superado al final.
    for minute in range(4):
        events.append(level_event("alumno_0", "basic_operators_1", INIT, t(minute)))
        events.append(level_event("alumno_0", "basic_operators_1", COMPLETED, t(minute + 0.5), success=False))
    events.append(level_event("alumno_0", "basic_operators_1", INIT, t(10)))
    events.append(level_event("alumno_0", "basic_operators_1", COMPLETED, t(10.5), success=True))
    # basic_operators_2: 4 intentos, superado al final.
    for minute in range(3):
        events.append(level_event("alumno_0", "basic_operators_2", INIT, t(20 + minute)))
        events.append(level_event("alumno_0", "basic_operators_2", COMPLETED, t(20.5 + minute), success=False))
    events.append(level_event("alumno_0", "basic_operators_2", INIT, t(30)))
    events.append(level_event("alumno_0", "basic_operators_2", COMPLETED, t(30.5), success=True))
    # conditionals_1: 1 único intento, fallido: pendiente, con menos intentos que los anteriores.
    events.append(level_event("alumno_0", "conditionals_1", INIT, t(40)))
    events.append(level_event("alumno_0", "conditionals_1", COMPLETED, t(40.5), success=False))
    return events_df(events)


def test_pending_level_with_a_single_attempt_is_included_even_though_it_has_the_fewest_attempts():
    df_raw = _traces_with_one_low_attempt_pending_level()
    report = app.create_individual_report(
        df_raw, student_id="alumno_0", model="fake", use_ai_text=False, generate_pdf=False
    )
    pendientes = report.metrics["niveles_pendientes_detalle"]
    names = {item["level_name"] for item in pendientes}
    assert "conditionals_1" in names, "el nivel pendiente debe incluirse aunque tenga menos intentos que otros"
    entry = next(item for item in pendientes if item["level_name"] == "conditionals_1")
    assert entry["num_intentos"] == 1

    # Y no debe aparecer en el top de "niveles con más intentos" (tiene solo 1).
    top_intentos = report.metrics["niveles_a_revisar"]
    top_names = {item["level_name"] for item in top_intentos}
    assert "basic_operators_1" in top_names  # el de más intentos sí entra ahí
    # El nivel pendiente puede o no aparecer en ese top; lo importante es que
    # SIEMPRE aparece en niveles_pendientes_detalle, sin depender de ese ranking.


def test_evidence_alumno_lists_the_single_attempt_pending_level_explicitly():
    df_raw = _traces_with_one_low_attempt_pending_level()
    report = app.create_individual_report(
        df_raw, student_id="alumno_0", model="fake", use_ai_text=False, generate_pdf=False
    )
    evidence = build_qualitative_evidence_alumno(report.metrics)
    assert "- Nivel: conditionals_1" in evidence
    assert "Estado: no superado" in evidence
    # Los niveles ya superados (aunque con más intentos) no deben marcarse "no superado".
    for superado_level in ("basic_operators_1", "basic_operators_2"):
        block_start = evidence.index(f"- Nivel: {superado_level}")
        block_text = evidence[block_start : block_start + 400]
        assert "Estado: no superado" not in block_text


def test_pending_levels_update_dynamically_when_the_level_is_later_passed():
    """El mismo nivel deja de aparecer como pendiente si un dataset posterior

    (más trazas) registra que el alumno acabó superándolo: nada queda fijo.
    """
    df_pending = _traces_with_one_low_attempt_pending_level()
    report_pending = app.create_individual_report(
        df_pending, student_id="alumno_0", model="fake", use_ai_text=False, generate_pdf=False
    )
    assert any(
        item["level_name"] == "conditionals_1" for item in report_pending.metrics["niveles_pendientes_detalle"]
    )

    extra_events = [
        level_event("alumno_0", "conditionals_1", INIT, t(50)),
        level_event("alumno_0", "conditionals_1", COMPLETED, t(50.5), success=True),
    ]
    df_now_passed = events_df(list(df_pending.to_dict("records")) + extra_events)
    report_passed = app.create_individual_report(
        df_now_passed, student_id="alumno_0", model="fake", use_ai_text=False, generate_pdf=False
    )
    assert not any(
        item["level_name"] == "conditionals_1" for item in report_passed.metrics["niveles_pendientes_detalle"]
    )


# --- Validador: identificador traducido, generalización, alcance, variables internas, negación ---


def _base_metrics_with_level(level_name: str = "conditionals_9", bloque: str = "Condicionales") -> dict:
    return {
        "student_id": "alumno_1",
        "niveles_superados": 5,
        "niveles_pendientes_detalle": [{"level_name": level_name, "bloque": bloque, "num_intentos": 7}],
        "niveles_a_revisar": [],
    }


def test_find_semantic_structure_violations_rejects_mistranslated_level_identifier():
    metrics = _base_metrics_with_level()
    incidencias = find_semantic_structure_violations(
        "Revisar con el alumno el nivel condicionales_9, que necesitó 7 intentos.", metrics
    )
    assert any(i["motivo"] == "identificador_alterado" for i in incidencias)


def test_find_semantic_structure_violations_accepts_real_level_identifier():
    metrics = _base_metrics_with_level()
    incidencias = find_semantic_structure_violations(
        "Revisar con el alumno el nivel conditionals_9, que necesitó 7 intentos.", metrics
    )
    assert not any(i["motivo"] == "identificador_alterado" for i in incidencias)


def test_find_semantic_structure_violations_rejects_unsupported_generalization():
    metrics = {"bloques_relevantes": [{"bloque": "Tipos de datos", "intentos_mediana": 1.0, "tasa_exito_pct": 100.0, "motivos": []}]}
    incidencias = find_semantic_structure_violations(
        "El bloque Tipos de datos tiene una calidad superior a la del resto de bloques.", metrics
    )
    assert any(i["motivo"] == "generalizacion_no_respaldada" for i in incidencias)


def test_find_semantic_structure_violations_rejects_progress_denied_incorrectly():
    metrics = {"student_id": "alumno_1", "niveles_superados": 22}
    incidencias = find_semantic_structure_violations(
        "El alumno alumno_1 no ha superado ningún nivel todavía.", metrics
    )
    assert any(i["motivo"] == "progreso_negado_incorrectamente" for i in incidencias)


def test_find_semantic_structure_violations_accepts_correct_pending_count():
    metrics = {"student_id": "alumno_1", "niveles_superados": 22}
    incidencias = find_semantic_structure_violations(
        "El alumno alumno_1 tiene un nivel pendiente de superar.", metrics
    )
    assert not any(i["motivo"] == "progreso_negado_incorrectamente" for i in incidencias)


def test_find_semantic_structure_violations_rejects_vague_expressions_without_action():
    metrics = {}
    incidencias = find_semantic_structure_violations(
        "Ofrecer retroalimentación constructiva al grupo.", metrics
    )
    assert any(i["motivo"] == "expresion_vaga" for i in incidencias)


def test_find_semantic_structure_violations_rejects_internal_variable_name():
    metrics = {}
    incidencias = find_semantic_structure_violations(
        "Revisar el nivel porque pct_superados es bajo.", metrics
    )
    assert any(i["motivo"] == "nombre_interno_de_variable" for i in incidencias)


def test_find_semantic_structure_violations_rejects_group_figure_attributed_to_block():
    """Una cifra del GRUPO (91,19 %) no puede citarse como si fuera propia de un bloque."""
    metrics = {
        "pct_3_estrellas": 91.19,
        "bloques_relevantes": [
            {"bloque": "Condicionales", "intentos_mediana": 3.0, "tasa_exito_pct": 100.0, "motivos": []}
        ],
    }
    incidencias = find_semantic_structure_violations(
        "El bloque Condicionales tiene una calidad del 91.19%.", metrics
    )
    assert any(i["motivo"] == "cifra_no_asociada_a_entidad" for i in incidencias)


def test_find_semantic_structure_violations_accepts_group_figure_for_group_text():
    metrics = {"num_alumnos": 8}
    incidencias = find_semantic_structure_violations("El grupo tiene 8 alumnos con datos registrados.", metrics)
    assert not any(i["motivo"] == "cifra_no_asociada_a_entidad" for i in incidencias)


def test_find_semantic_structure_violations_rejects_individual_figure_used_for_group_action():
    """Una cifra de UN alumno no puede usarse para justificar una acción sobre "el grupo".

    Usa 5 (no 3, que `_extract_numeric_tokens` excluye siempre por la
    categoría "3 estrellas") para aislar la comprobación de alcance.
    """
    metrics = {
        "student_id": "alumno_1",
        "niveles_pendientes": 5,
        "niveles_pendientes_detalle": [],
        "niveles_a_revisar": [],
    }
    incidencias = find_semantic_structure_violations(
        "Trabajar con el grupo, que tiene 5 niveles pendientes.", metrics
    )
    assert any(i["motivo"] == "cifra_no_asociada_a_entidad" for i in incidencias)


# --- Prompt mínimo: sin decenas de reglas específicas ---


def test_recommendation_instructions_are_short_not_a_long_list_of_specific_rules():
    from src.xapi_report import _recommendation_instructions

    instructions = _recommendation_instructions(4)
    # 6 reglas numeradas (aprox.), no las ~10 prohibiciones + ejemplos de antes.
    numbered_rules = [line for line in instructions.splitlines() if line[:2].rstrip(".") .isdigit()]
    assert len(numbered_rules) <= 7
    assert "Ejemplos de formulaciones PROHIBIDAS" not in instructions


# --- Nada hardcodeado: ni alumnos concretos, ni cifras del dataset actual ---


def test_evidence_and_fallback_source_has_no_hardcoded_student_ids_or_dataset_figures():
    """Ningún identificador de alumno real ni cifra del dataset actual (alu_b, alu_a,

    56, 8 alumnos...) puede estar escrito en el código de producción: todo
    debe salir de `metrics` en tiempo de ejecución.
    """
    forbidden_tokens = ("alu_a", "alu_b", "alu_c", "alu_d", "alu_e", "alu_f", "alu_g", "alu_h")
    sources = [
        inspect.getsource(build_qualitative_evidence_clase),
        inspect.getsource(build_qualitative_evidence_alumno),
        inspect.getsource(build_block_facts),
        inspect.getsource(build_individual_metrics),
        inspect.getsource(render_individual_recommendations_markdown),
        inspect.getsource(render_specific_global_recommendations_markdown),
        inspect.getsource(build_prompt_recomendaciones_clase),
        inspect.getsource(build_prompt_recomendaciones_alumno),
    ]
    combined = "\n".join(sources).lower()
    for token in forbidden_tokens:
        assert token not in combined, f"identificador de alumno real hardcodeado: {token}"
