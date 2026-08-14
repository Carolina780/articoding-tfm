"""Fase 10: validación con las trazas adicionales (no versionadas).

Este archivo NO depende de `data/raw/additional_traces/` (privado, fuera de
Git, y con student_id que no deben fijarse como obligatorios en la suite —
instrucción explícita de esta fase: "no escribas tests que fijen como
obligatorias distribuciones particulares de los cuatro alumnos nuevos").
Esa validación completa (301 alumnos auditados, muestra estratificada de
16 seleccionada con semilla 42, ejecución 8/16/24) vive en una carpeta de
validación temporal fuera de control de versiones (ver el informe de esta
fase para la ruta exacta), no aquí.

Lo que SÍ se fija aquí, con datos ya committeados (`data/raw/traces.json`,
los 8 alumnos originales) o sintéticos:

1. Estabilidad de las cifras históricas de la muestra original (regresión):
   si una futura fase cambia el algoritmo de reconstrucción/emparejamiento
   de forma que estos números cambien, debe ser una decisión explícita, no
   un efecto colateral silencioso.
2. Propiedades generales del pipeline que la fase 10 necesitó (colisión de
   student_id al combinar fuentes, concatenación de varios orígenes) — sin
   depender de qué alumnos concretos aparecen en las trazas adicionales.
"""

from __future__ import annotations

import pandas as pd

from src.solution_diff import diff_consecutive_attempts
from src.solution_reconstruction import reconstruct_attempt_solutions
from src.post_success_retries import find_post_success_retries
from src.teacher_evidence import build_teacher_evidence
from src.xapi_report import COMPLETED, INIT, load_xapi_jsonl, prepare_events
from src.config import DEFAULT_CONFIG

from .conftest import events_df, level_event, requires_private_traces, t

SOLUTION_A = '<xml><variables/><block type="start_start" id="s1"/></xml>'
SOLUTION_B = (
    '<xml><variables/><block type="start_start" id="s2"/>'
    '<block type="text" id="t1"><field name="TEXT">b</field></block></xml>'
)


# --- 1. Estabilidad de la muestra original (8 alumnos) ------------------
# Mismos valores citados en el encargo de la fase 10 y ya validados en
# fases anteriores. Un cambio aquí exige investigar la causa, no
# actualizar el número sin más.


@requires_private_traces
def test_original_eight_students_reconstruction_stability():
    df = prepare_events(load_xapi_jsonl(DEFAULT_CONFIG.input_path))
    recon = reconstruct_attempt_solutions(df)
    counts = recon["pairing_status"].value_counts()

    assert len(recon) == 555
    assert counts.get("matched", 0) == 497
    assert counts.get("missing_solution", 0) == 34
    assert counts.get("multiple_completed", 0) == 24


@requires_private_traces
def test_original_eight_students_retries_and_transitions_stability():
    df = prepare_events(load_xapi_jsonl(DEFAULT_CONFIG.input_path))

    retries = find_post_success_retries(df)
    assert len(retries) == 22

    transitions = diff_consecutive_attempts(df)
    assert len(transitions) == 208


@requires_private_traces
def test_original_eight_students_evidence_stability():
    df = prepare_events(load_xapi_jsonl(DEFAULT_CONFIG.input_path))
    evidence = build_teacher_evidence(df)
    assert len(evidence) == 175


# --- 2. Colisión de student_id al combinar fuentes -----------------------


def test_concatenated_sources_with_overlapping_student_id_merge_into_one_student():
    """Si dos fuentes de trazas se concatenan y comparten un student_id

    (como ocurrió con un alumno presente en dos de los cuatro archivos
    adicionales, ver la auditoría de entrada de esta fase), el pipeline no
    debe fallar ni tratarlos como alumnos distintos: deben fusionarse en el
    mismo historial, ordenado cronológicamente, igual que si todos los
    eventos vinieran de un único archivo desde el principio.
    """
    fuente_1 = events_df(
        [
            level_event("alumno_compartido", "loops_1", INIT, t(0)),
            level_event(
                "alumno_compartido", "loops_1", "http://adlnet.gov/expapi/verbs/progressed", t(1),
                extensions={"code": SOLUTION_A},
            ),
            level_event("alumno_compartido", "loops_1", COMPLETED, t(2), success=False),
        ]
    )
    fuente_2 = events_df(
        [
            level_event("alumno_compartido", "loops_1", INIT, t(10)),
            level_event(
                "alumno_compartido", "loops_1", "http://adlnet.gov/expapi/verbs/progressed", t(11),
                extensions={"code": SOLUTION_B},
            ),
            level_event("alumno_compartido", "loops_1", COMPLETED, t(12), success=True),
        ]
    )

    combined = pd.concat([fuente_1, fuente_2], ignore_index=True)
    df = prepare_events(combined)

    assert df["student_id"].nunique() == 1
    assert df["student_id"].iloc[0] == "alumno_compartido"

    recon = reconstruct_attempt_solutions(df)
    assert len(recon) == 2
    assert list(recon["pairing_status"]) == ["matched", "matched"]
    assert list(recon["success"]) == [False, True]


# --- 3. Concatenación de varios orígenes --------------------------------


def test_prepare_events_accepts_concatenation_of_two_raw_sources_with_different_columns():
    """Las trazas adicionales tienen columnas distintas de las originales

    (sin `id`/`stored`/`authority`/`version`, con `_id` en su lugar): al
    concatenar, pandas rellena con NaN donde falten columnas. `prepare_events`
    solo usa `actor`/`timestamp`/`verb`/`object`/`result` (más `stored` como
    respaldo si falta `timestamp`), así que debe funcionar igual con o sin
    esas columnas adicionales."""
    origen_a = events_df(
        [level_event("alumno_a", "tutorials_1", INIT, t(0)), level_event("alumno_a", "tutorials_1", COMPLETED, t(1), success=True)]
    )
    origen_b_sin_columnas_extra = events_df(
        [level_event("alumno_b", "tutorials_1", INIT, t(0)), level_event("alumno_b", "tutorials_1", COMPLETED, t(1), success=True)]
    )
    # Simula la columna extra ("_id") que sí tienen las trazas adicionales,
    # ausente en la primera fuente: la concatenación debe seguir funcionando.
    origen_b_sin_columnas_extra["_id"] = ["mongo_1", "mongo_2"]

    combined = pd.concat([origen_a, origen_b_sin_columnas_extra], ignore_index=True)
    df = prepare_events(combined)

    assert set(df["student_id"].unique()) == {"alumno_a", "alumno_b"}
    assert len(df) == 4


# --- 4. Anonimización: el pipeline nunca necesita más que el pseudónimo --


def test_pipeline_never_reads_actor_name_fields_other_than_account_name():
    """El pipeline (prepare_events) solo lee actor.account.name; nunca

    intenta leer actor.name, actor.mbox ni actor.account.username, aunque
    esos campos estén presentes en el evento (como en las trazas
    adicionales, donde actor.name/actor.account.username sí existen). Esto
    evita que un dato identificativo adicional que pudiera colarse en esos
    campos en el futuro se propague a ningún informe."""
    events = [
        {
            "actor": {
                "name": "nombre_no_deberia_usarse",
                "mbox": "mailto:no_deberia_usarse@example.org",
                "account": {"name": "alumno_pseudonimo", "username": "no_deberia_usarse"},
            },
            "verb": {"id": INIT},
            "object": {
                "definition": {"type": "https://w3id.org/xapi/seriousgames/activity-types/level"},
                "id": "https://example.org/activities/demo/tutorials_1",
            },
            "result": {},
            "timestamp": t(0),
        }
    ]
    df = prepare_events(events_df(events))
    assert df["student_id"].tolist() == ["alumno_pseudonimo"]
