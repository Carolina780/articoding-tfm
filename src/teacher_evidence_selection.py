"""Selección determinista del contenido docente que llega al informe individual.

Fase 6 del rediseño hacia preguntas docentes. Este módulo NO genera texto
nuevo ni recalcula nada: elige, con reglas de prioridad explícitas y
reproducibles, QUÉ filas de `src/teacher_evidence.py` (ya generadas para
todos los alumnos) se muestran en el informe individual de un alumno
concreto — el informe no puede ser un volcado de todas las evidencias.

Tres selecciones, siempre a partir de la misma tabla de evidencias:

- `select_levels_to_review`: hasta 3 niveles "que conviene revisar", cada
  uno con su motivo explícito (uno o varios de los 6 criterios de
  prioridad de `SELECTION_PRIORITY`), sus métricas relevantes, las
  evidencias que lo respaldan y sus limitaciones — nunca solo por número
  de intentos (eso ya lo cubre `metrics["niveles_a_revisar"]`, sin tocar,
  para las recomendaciones).
- `select_process_evidences`: entre 2 y 4 filas de evidencia (tal cual,
  con su `teacher_facing_text`), con la misma prioridad, evitando que
  todas correspondan al mismo nivel salvo que no haya alternativa.
- `select_progress_observed`: mejoras verificables (reducción de pasos,
  aumento de estrellas, criterio de estrella ganado, cambio de solución
  antes del éxito), presentadas siempre como progreso, nunca como alerta
  — instrucción explícita: una mejora posterior al éxito no debe
  aparecer en "Niveles para revisar".

Ninguna de las tres usa una puntuación numérica arbitraria: el orden es
(a) el nivel de prioridad más alto que cumple cada candidato, (b) el
número de criterios distintos que cumple (más razones, más relevante) y
(c) un desempate alfabético por `level_id`/`evidence_type`, siempre
reproducible con la misma entrada (ver `test_deterministic_selection`).

`select_process_evidences` y `select_progress_observed` nunca repiten la
misma fila de evidencia entre sí (clave `(student_id, level_id,
from_attempt_idx, to_attempt_idx, evidence_type)`, la misma que usa
`teacher_evidence.validate_teacher_evidence` para detectar duplicados):
cada evidencia mostrada en el informe aparece como máximo una vez en todo
el documento.
"""

from __future__ import annotations

import copy
from typing import Any

import pandas as pd

# Umbral explícito y documentado para "varios intentos" (prioridad 1): no es
# una puntuación, es un criterio único, fijo y justificable (3 intentos o
# más ya implica al menos dos repeticiones tras un primer fallo).
MIN_ATTEMPTS_FOR_COMPARISON_UNAVAILABLE = 3

MAX_LEVELS_TO_REVIEW = 3
MIN_PROCESS_EVIDENCES = 2
MAX_PROCESS_EVIDENCES = 4
MAX_PROGRESS_OBSERVED = 4

# Orden de prioridad orientativo del encargo, de mayor a menor: el índice en
# esta tupla ES la prioridad (0 = más prioritario). Se usa tanto para
# seleccionar niveles como evidencias sueltas.
SELECTION_PRIORITY = (
    "comparison_unavailable_with_several_attempts",
    "repeated_solution_before_success",
    "change_immediately_before_success",
    "failed_retry_after_success",
    "improvement_after_success",
    "relevant_structural_change",
)

_STRUCTURAL_CATEGORIES = frozenset({
    "block_addition_or_removal", "structural_reorganization",
    "control_structure_change", "multiple_change_types",
})

_REASON_TEMPLATES = {
    "comparison_unavailable_with_several_attempts": (
        "No se dispone de una solución comparable en uno de los intentos, y este nivel registra "
        "varios intentos."
    ),
    "repeated_solution_before_success": (
        "Se registraron dos soluciones consecutivas iguales antes de superar este nivel."
    ),
    "change_immediately_before_success": (
        "La solución cambió inmediatamente antes de superar este nivel."
    ),
    "failed_retry_after_success": (
        "Tras superar este nivel, un reintento posterior no tuvo éxito registrado."
    ),
    "improvement_after_success": (
        "Tras superar este nivel, un reintento posterior mostró una mejora medible (pasos o estrellas)."
    ),
    "relevant_structural_change": (
        "Se observó un cambio estructural relevante en la solución antes de superar este nivel."
    ),
}


def _evidence_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row.get("student_id"), row.get("level_id"),
        row.get("from_attempt_idx"), row.get("to_attempt_idx"), row.get("evidence_type"),
    )


def _student_rows(evidence_df: pd.DataFrame, student_id: str) -> list[dict[str, Any]]:
    """Filas del alumno como diccionarios independientes.

    `DataFrame.to_dict("records")` conserva la MISMA referencia de objeto
    para las celdas de tipo lista (`observed_facts`, `limitations`, ...);
    sin una copia profunda, mutar el resultado de una selección corrompería
    `evidence_df` (o una selección posterior sobre la misma tabla)."""
    if evidence_df is None or evidence_df.empty:
        return []
    subset = evidence_df[evidence_df["student_id"] == student_id]
    return [copy.deepcopy(record) for record in subset.to_dict("records")]


def _level_tiers(rows: list[dict[str, Any]], num_attempts: int | None) -> dict[str, list[dict[str, Any]]]:
    """Para las filas de evidencia de UN nivel, qué criterios de

    `SELECTION_PRIORITY` cumple y con qué filas concretas los respalda."""
    tiers: dict[str, list[dict[str, Any]]] = {}

    for row in rows:
        etype = row.get("evidence_type")

        if etype == "comparison_unavailable" and num_attempts is not None and num_attempts >= MIN_ATTEMPTS_FOR_COMPARISON_UNAVAILABLE:
            tiers.setdefault("comparison_unavailable_with_several_attempts", []).append(row)

        if etype in ("pre_first_success_no_change", "repeated_solution_no_change"):
            tiers.setdefault("repeated_solution_before_success", []).append(row)

        if etype == "pre_first_success_change":
            tiers.setdefault("change_immediately_before_success", []).append(row)
            if row.get("evidence_status") != "comparison_unavailable":
                # `observed_facts` incluye la frase de resumen estructural
                # (`solution_diff.build_summary_facts`); una comprobación
                # ligera por palabra clave basta para no duplicar aquí la
                # lógica de clasificación estructural de la fase 3.
                facts_text = " ".join(row.get("observed_facts") or []).lower()
                if "estructura" in facts_text or "condicional" in facts_text or "bucle" in facts_text:
                    tiers.setdefault("relevant_structural_change", []).append(row)

        if etype == "post_success_retry_failed":
            tiers.setdefault("failed_retry_after_success", []).append(row)

        if etype == "post_success_retry_improvement":
            tiers.setdefault("improvement_after_success", []).append(row)

    return tiers


def _level_metadata_from_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    first = rows[0]
    return {
        "level_id": first.get("level_id"),
        "document_code": first.get("document_code"),
        "level_title": first.get("level_title"),
        "category_id": first.get("category_id"),
        "category_name": first.get("category_name"),
        "main_concept": first.get("main_concept"),
    }


def select_levels_to_review(
    evidence_df: pd.DataFrame,
    student_id: str,
    level_attempts: dict[str, int] | None = None,
    max_levels: int = MAX_LEVELS_TO_REVIEW,
) -> list[dict[str, Any]]:
    """Hasta `max_levels` niveles "que conviene revisar", con motivo trazable.

    `level_attempts` es un diccionario `{level_id: número de intentos}` (ya
    calculado por las fases anteriores, p. ej. `per_level`); solo se usa
    para el criterio de prioridad 1 ("varios intentos"). Sin él, ese
    criterio simplemente no puede activarse (nunca se inventa un número de
    intentos).
    """
    level_attempts = level_attempts or {}
    rows = _student_rows(evidence_df, student_id)
    if not rows:
        return []

    by_level: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_level.setdefault(row["level_id"], []).append(row)

    candidates = []
    for level_id, level_rows in by_level.items():
        tiers = _level_tiers(level_rows, level_attempts.get(level_id))
        if not tiers:
            continue
        best_priority = min(SELECTION_PRIORITY.index(t) for t in tiers)
        candidates.append((best_priority, -len(tiers), level_id, level_rows, tiers))

    # Determinista: prioridad mas alta primero, mas criterios cumplidos
    # despues, y por ultimo orden alfabetico del level_id (nunca una
    # puntuacion continua).
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))

    selected = []
    for best_priority, _neg_count, level_id, level_rows, tiers in candidates[:max_levels]:
        meta = _level_metadata_from_rows(level_rows)
        matched_tier_names = sorted(tiers, key=SELECTION_PRIORITY.index)
        reason = " ".join(_REASON_TEMPLATES[name] for name in matched_tier_names[:2])
        related_keys = sorted({_evidence_key(r) for tier_rows in tiers.values() for r in tier_rows})
        limitations = sorted({
            lim
            for tier_rows in tiers.values()
            for r in tier_rows
            for lim in (r.get("limitations") or [])
        })
        selected.append({
            **meta,
            "num_intentos": level_attempts.get(level_id),
            "reason": reason,
            "matched_criteria": matched_tier_names,
            "related_evidence_keys": related_keys,
            "limitations": limitations,
        })

    return selected


def _select_prioritized_evidences(
    rows: list[dict[str, Any]],
    allowed_types: frozenset[str] | set[str],
    max_items: int,
    exclude_keys: set[tuple[Any, ...]],
) -> list[dict[str, Any]]:
    """Núcleo compartido de selección con prioridad + diversidad de nivel,

    usado tanto por `select_process_evidences` como por
    `select_progress_observed` (misma mecánica, distinto conjunto de tipos
    de evidencia permitidos)."""

    def priority_of(row: dict[str, Any]) -> int:
        etype = row.get("evidence_type")
        if etype == "comparison_unavailable":
            return SELECTION_PRIORITY.index("comparison_unavailable_with_several_attempts")
        if etype in ("pre_first_success_no_change", "repeated_solution_no_change"):
            return SELECTION_PRIORITY.index("repeated_solution_before_success")
        if etype == "pre_first_success_change":
            return SELECTION_PRIORITY.index("change_immediately_before_success")
        if etype == "post_success_retry_failed":
            return SELECTION_PRIORITY.index("failed_retry_after_success")
        if etype in ("post_success_retry_improvement", "post_success_solution_change"):
            return SELECTION_PRIORITY.index("improvement_after_success")
        return len(SELECTION_PRIORITY)

    candidates = [
        row for row in rows
        if row.get("evidence_type") in allowed_types and _evidence_key(row) not in exclude_keys
    ]
    candidates.sort(key=lambda row: (priority_of(row), row["level_id"], row["evidence_type"], row["from_attempt_idx"], row["to_attempt_idx"]))

    selected: list[dict[str, Any]] = []
    used_levels: set[str] = set()

    # Primera pasada: como mucho una evidencia por nivel (diversidad).
    for row in candidates:
        if len(selected) >= max_items:
            break
        if row["level_id"] in used_levels:
            continue
        selected.append(row)
        used_levels.add(row["level_id"])

    # Segunda pasada: si aun no se alcanza max_items y no hay mas niveles
    # distintos disponibles, se completa con el resto de candidatos en el
    # mismo orden de prioridad (instruccion explicita: la diversidad se
    # respeta "salvo que no existan alternativas").
    if len(selected) < max_items:
        selected_keys = {_evidence_key(r) for r in selected}
        for row in candidates:
            if len(selected) >= max_items:
                break
            if _evidence_key(row) in selected_keys:
                continue
            selected.append(row)
            selected_keys.add(_evidence_key(row))

    return selected


_PROCESS_EVIDENCE_TYPES = frozenset({
    "comparison_unavailable",
    "pre_first_success_no_change", "repeated_solution_no_change",
    "pre_first_success_change",
    "post_success_retry_failed",
})

_PROGRESS_OBSERVED_TYPES = frozenset({
    "post_success_retry_improvement", "post_success_solution_change",
})


def select_process_evidences(
    evidence_df: pd.DataFrame,
    student_id: str,
    max_evidences: int = MAX_PROCESS_EVIDENCES,
    exclude_keys: set[tuple[Any, ...]] | None = None,
) -> list[dict[str, Any]]:
    """Entre `MIN_PROCESS_EVIDENCES` y `max_evidences` filas de evidencia

    (nunca una lista larga): prioridades 1-4 (comparación no disponible,
    repetición, cambio antes del éxito, reintento fallido), sin mezclar
    todas del mismo nivel salvo que no haya alternativa. Las mejoras
    posteriores al éxito NO entran aquí (van a `select_progress_observed`,
    para no presentarlas como si fueran un problema)."""
    rows = _student_rows(evidence_df, student_id)
    return _select_prioritized_evidences(
        rows, _PROCESS_EVIDENCE_TYPES, max_evidences, exclude_keys or set(),
    )


def select_progress_observed(
    evidence_df: pd.DataFrame,
    student_id: str,
    max_items: int = MAX_PROGRESS_OBSERVED,
    exclude_keys: set[tuple[Any, ...]] | None = None,
) -> list[dict[str, Any]]:
    """Mejoras verificables tras el primer éxito (estrellas, pasos, cambio de

    solución), presentadas siempre como progreso: nunca se seleccionan
    reintentos fallidos ni retrocesos aquí (esos son `post_success_retry_failed`
    / `post_success_retry_regression`, fuera del conjunto permitido)."""
    rows = _student_rows(evidence_df, student_id)
    return _select_prioritized_evidences(
        rows, _PROGRESS_OBSERVED_TYPES, max_items, exclude_keys or set(),
    )


def build_report_evidence_selection(
    evidence_df: pd.DataFrame,
    student_id: str,
    level_attempts: dict[str, int] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Orquesta las tres selecciones para el informe individual, con la

    exclusión mutua ya aplicada entre "evidencias del proceso" y "progreso
    observado" (ninguna evidencia se muestra dos veces en el documento)."""
    niveles = select_levels_to_review(evidence_df, student_id, level_attempts)
    evidencias = select_process_evidences(evidence_df, student_id)
    used_keys = {_evidence_key(row) for row in evidencias}
    progreso = select_progress_observed(evidence_df, student_id, exclude_keys=used_keys)
    return {
        "niveles_para_revisar": niveles,
        "evidencias_del_proceso": evidencias,
        "progreso_observado": progreso,
    }
