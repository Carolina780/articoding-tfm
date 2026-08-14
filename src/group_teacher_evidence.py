"""Agregación determinista de evidencias docentes a nivel de grupo.

Fase 7 del rediseño hacia preguntas docentes. Consume la tabla ya
construida por `src/teacher_evidence.py` (TODOS los alumnos, no filtrada a
uno) y produce tres cosas para el informe global, sin volver a parsear XML
ni reconstruir intentos con un criterio distinto:

- `select_categories_and_levels_to_review`: hasta 3 categorías y 5 niveles
  "que conviene revisar", con reglas de prioridad discretas (nunca AHP, ver
  `GROUP_SELECTION_PRIORITY`) y una exigencia dura: ningún criterio puede
  activarse con un solo alumno (`MIN_STUDENTS_FOR_GROUP_SELECTION = 2`) —
  un nivel con muchísimos eventos de un único alumno nunca aparece aquí
  como si fuera un patrón del grupo.
- `build_group_patterns`: hasta 4 "patrones del proceso" — un patrón solo
  se considera grupal si aparece en más de un alumno (`MIN_STUDENTS_FOR_PATTERN
  = 2`); con un único alumno, esa evidencia queda fuera de esta función (el
  informe la presenta como ejemplo individual, no como patrón).
- `select_group_examples`: hasta 3 ejemplos anonimizados y diversos.

Claves de deduplicación (evita doble conteo, instrucción explícita)
---------------------------------------------------------------------
- **Alumnos afectados** = `len({fila["student_id"] for fila in filas})`:
  conjunto, nunca una suma de filas. Un alumno con 2 evidencias del mismo
  patrón (p. ej. una fila `post_success_retry_improvement` y otra
  `post_success_solution_change` del MISMO reintento — representan hechos
  distintos, ver `build_post_success_evidence`) cuenta una sola vez como
  alumno.
- **Niveles afectados** = `len({fila["level_id"] for fila in filas})`:
  mismo principio, conjunto.
- **Eventos** = `len(filas)`: cada fila de `teacher_evidence` es un hecho
  distinto y verificable por construcción (fase 5); si dos filas
  describen el mismo reintento desde ángulos distintos (resultado vs.
  cambio de solución), SON dos eventos, no uno duplicado — nunca se
  fusionan aquí.
- **Transiciones únicas** = `len({(student_id, level_id, from_attempt_idx,
  to_attempt_idx) for fila en filas})`: cuando hace falta distinguir
  "cuántos reintentos/transiciones distintas hay" de "cuántas evidencias
  hay sobre ellas" (p. ej. un reintento con mejora Y cambio de solución
  son 2 eventos pero 1 sola transición).

Ningún patrón ni categoría/nivel usa una puntuación numérica continua: el
orden es siempre (prioridad discreta, desempates documentados).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

MIN_STUDENTS_FOR_GROUP_SELECTION = 2
MIN_STUDENTS_FOR_PATTERN = 2
FREQUENT_CHANGE_MIN_EVENTS = 4

MAX_CATEGORIES_TO_REVIEW = 3
MAX_LEVELS_TO_REVIEW = 5
MAX_GROUP_PATTERNS = 4
MAX_GROUP_EXAMPLES = 3

GROUP_SELECTION_PRIORITY = (
    "comparison_unavailable",
    "repeated_solution_no_change",
    "change_before_success",
    "frequent_change_before_success",
    "failed_retry_after_success",
    "shared_structural_change",
)

_SELECTION_LABELS = {
    "comparison_unavailable": "comparación no disponible en varios alumnos",
    "repeated_solution_no_change": "soluciones repetidas sin cambios en varios alumnos",
    "change_before_success": "cambios antes del primer éxito en varios alumnos",
    "frequent_change_before_success": "cambios frecuentes antes del primer éxito",
    "failed_retry_after_success": "reintentos fallidos posteriores al éxito en varios alumnos",
    "shared_structural_change": "cambios estructurales compartidos",
}

PATTERN_TYPES = (
    "comparison_unavailable",
    "repeated_solution_no_change",
    "content_only_change",
    "structural_reorganization",
    "block_change",
    "post_success_retry",
)

_PATTERN_LABELS = {
    "comparison_unavailable": "Transiciones sin solución comparable",
    "repeated_solution_no_change": "Soluciones repetidas sin cambios",
    "content_only_change": "Cambios únicamente de contenido (variables o literales)",
    "structural_reorganization": "Reorganizaciones estructurales",
    "block_change": "Incorporación o eliminación de bloques",
    "post_success_retry": "Reintentos posteriores al éxito",
}

_PATTERN_INTERPRETATIONS = {
    "comparison_unavailable": (
        "Las trazas no permiten comparar la solución en estas transiciones; no se puede "
        "describir qué cambió en ellas."
    ),
    "repeated_solution_no_change": (
        "La solución se mantuvo exactamente igual entre dos intentos consecutivos. Las trazas "
        "no permiten conocer por qué se repitió."
    ),
    "content_only_change": (
        "La solución cambió en valores de variables o literales, sin añadir ni quitar bloques."
    ),
    "structural_reorganization": (
        "La estructura del árbol de bloques cambió manteniendo el mismo conjunto de tipos de bloque."
    ),
    "block_change": (
        "La solución incorporó o dejó de tener algún bloque entre un intento y el siguiente."
    ),
    "post_success_retry": (
        "El alumno volvió a intentar un nivel ya superado. Esto es un comportamiento previsto "
        "por el propio juego (rejugabilidad para conseguir más estrellas), no necesariamente una "
        "dificultad."
    ),
}


def _is_true(value: Any) -> bool:
    return value is not None and bool(value)


def _event_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row.get("student_id"), row.get("level_id"),
        row.get("from_attempt_idx"), row.get("to_attempt_idx"), row.get("evidence_type"),
    )


def _transition_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (row.get("student_id"), row.get("level_id"), row.get("from_attempt_idx"), row.get("to_attempt_idx"))


def _document_code_sort_key(document_code: Any) -> tuple[int, int]:
    """Orden curricular a partir del código documental ya verificado del

    catálogo (p. ej. "6-3" -> (6, 3)), sin volver a derivar el orden a
    partir del identificador técnico: el código documental YA es la
    numeración curricular (fase 4), y así se evita importar utilidades de
    `src/xapi_report.py` aquí (que a su vez depende de este módulo,
    evitando un ciclo de imports)."""
    if not document_code or not isinstance(document_code, str) or "-" not in document_code:
        return (999, 999)
    category_part, _, level_part = document_code.partition("-")
    try:
        return (int(category_part), int(level_part))
    except ValueError:
        return (999, 999)


def _all_rows(evidence_df: pd.DataFrame) -> list[dict[str, Any]]:
    if evidence_df is None or evidence_df.empty:
        return []
    return evidence_df.to_dict("records")


def _has_block_change(row: dict[str, Any]) -> bool:
    return bool(row.get("technical_block_types"))


def _facts_text(row: dict[str, Any]) -> str:
    return " ".join(row.get("observed_facts") or []).lower()


def _pattern_types_for_row(row: dict[str, Any]) -> list[str]:
    """Uno o varios tipos de patrón que aplican a esta fila de evidencia.

    Se basa en `evidence_type` y en frases ya generadas de forma
    determinista por la fase 5 (`observed_facts`), nunca en volver a
    analizar el XML: el mismo principio que ya usa
    `teacher_evidence_selection._level_tiers` para el informe individual.
    """
    etype = row.get("evidence_type")
    types: list[str] = []

    if etype == "comparison_unavailable":
        types.append("comparison_unavailable")
    if etype in ("pre_first_success_no_change", "repeated_solution_no_change"):
        types.append("repeated_solution_no_change")
    if etype == "pre_first_success_change":
        if _has_block_change(row):
            types.append("block_change")
        else:
            facts = _facts_text(row)
            if "la estructura del árbol de bloques cambió" in facts:
                types.append("structural_reorganization")
            elif "variable" in facts or "literal" in facts:
                types.append("content_only_change")
    if etype.startswith("post_success_"):
        types.append("post_success_retry")

    return types


# --- Patrones del proceso ----------------------------------------------------


def build_group_patterns(evidence_df: pd.DataFrame, max_patterns: int = MAX_GROUP_PATTERNS) -> list[dict[str, Any]]:
    """Hasta `max_patterns` patrones grupales, ordenados por (nº de alumnos

    únicos desc., nº de eventos desc., orden fijo de `PATTERN_TYPES` como
    desempate final). Un tipo de patrón con menos de
    `MIN_STUDENTS_FOR_PATTERN` alumnos únicos no se incluye: no es un
    patrón del grupo, es (como mucho) un caso individual."""
    rows = _all_rows(evidence_df)
    by_type: dict[str, list[dict[str, Any]]] = {t: [] for t in PATTERN_TYPES}
    for row in rows:
        for pattern_type in _pattern_types_for_row(row):
            by_type[pattern_type].append(row)

    candidates = []
    for pattern_type in PATTERN_TYPES:
        matching = by_type[pattern_type]
        students = sorted({r["student_id"] for r in matching})
        if len(students) < MIN_STUDENTS_FOR_PATTERN:
            continue
        levels = sorted({r["level_id"] for r in matching})
        transitions = {_transition_key(r) for r in matching}
        example_levels = levels[:3]
        candidates.append({
            "pattern_type": pattern_type,
            "label": _PATTERN_LABELS[pattern_type],
            "num_students": len(students),
            "num_levels": len(levels),
            "num_events": len(matching),
            "num_transitions": len(transitions),
            "example_levels": example_levels,
            "interpretation": _PATTERN_INTERPRETATIONS[pattern_type],
            "source_fields": ["evidence_type", "technical_block_types", "observed_facts", "student_id", "level_id"],
        })

    candidates.sort(
        key=lambda c: (-c["num_students"], -c["num_events"], PATTERN_TYPES.index(c["pattern_type"]))
    )
    return candidates[:max_patterns]


# --- Categorías y niveles para revisar ---------------------------------------


def _tiers_for_group(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    tiers: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        etype = row.get("evidence_type")
        if etype == "comparison_unavailable":
            tiers.setdefault("comparison_unavailable", []).append(row)
        if etype in ("pre_first_success_no_change", "repeated_solution_no_change"):
            tiers.setdefault("repeated_solution_no_change", []).append(row)
        if etype == "pre_first_success_change":
            tiers.setdefault("change_before_success", []).append(row)
            if _has_block_change(row) or "estructura" in _facts_text(row):
                tiers.setdefault("shared_structural_change", []).append(row)
        if etype == "post_success_retry_failed":
            tiers.setdefault("failed_retry_after_success", []).append(row)

    # "Cambios frecuentes" reutiliza las mismas filas que "change_before_success"
    # pero solo cuenta si ademas hay volumen (>= FREQUENT_CHANGE_MIN_EVENTS).
    change_rows = tiers.get("change_before_success")
    if change_rows and len(change_rows) >= FREQUENT_CHANGE_MIN_EVENTS:
        tiers["frequent_change_before_success"] = change_rows

    # Cada criterio exige varios alumnos únicos, nunca uno solo con muchos eventos.
    return {
        tier: matching
        for tier, matching in tiers.items()
        if len({r["student_id"] for r in matching}) >= MIN_STUDENTS_FOR_GROUP_SELECTION
    }


def _build_entry(key: str, group_key_field: str, rows: list[dict[str, Any]], tiers: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    first = rows[0]
    matched = sorted(tiers, key=GROUP_SELECTION_PRIORITY.index)
    all_matching_rows = {id(r): r for tier_rows in tiers.values() for r in tier_rows}.values()
    students = sorted({r["student_id"] for r in all_matching_rows})
    levels = sorted({r["level_id"] for r in all_matching_rows})
    limitations = sorted({lim for r in all_matching_rows for lim in (r.get("limitations") or [])})
    return {
        group_key_field: key,
        "category_id": first.get("category_id"),
        "category_name": first.get("category_name"),
        "num_students": len(students),
        "num_levels": len(levels),
        "num_events": len(all_matching_rows),
        "matched_criteria": matched,
        "criteria_labels": [_SELECTION_LABELS[t] for t in matched],
        "limitations": limitations,
    }


def select_categories_and_levels_to_review(
    evidence_df: pd.DataFrame,
    max_categories: int = MAX_CATEGORIES_TO_REVIEW,
    max_levels: int = MAX_LEVELS_TO_REVIEW,
) -> dict[str, list[dict[str, Any]]]:
    """Hasta `max_categories` categorías y `max_levels` niveles "que conviene

    revisar", con las reglas de prioridad de `GROUP_SELECTION_PRIORITY` y
    desempate por (nº de alumnos únicos, nº de eventos, orden curricular
    vía código documental, orden alfabético). Nunca usa la señal de apoyo
    AHP."""
    rows = _all_rows(evidence_df)

    by_level: dict[str, list[dict[str, Any]]] = {}
    by_category: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_level.setdefault(row["level_id"], []).append(row)
        if row.get("category_id"):
            by_category.setdefault(row["category_id"], []).append(row)

    level_entries = []
    for level_id, level_rows in by_level.items():
        tiers = _tiers_for_group(level_rows)
        if not tiers:
            continue
        entry = _build_entry(level_id, "level_id", level_rows, tiers)
        entry["level_title"] = level_rows[0].get("level_title")
        entry["document_code"] = level_rows[0].get("document_code")
        level_entries.append(entry)

    level_entries.sort(
        key=lambda e: (
            -e["num_students"], -e["num_events"],
            _document_code_sort_key(e.get("document_code")), e["level_id"],
        )
    )

    category_entries = []
    for category_id, category_rows in by_category.items():
        tiers = _tiers_for_group(category_rows)
        if not tiers:
            continue
        entry = _build_entry(category_id, "category_id", category_rows, tiers)
        category_entries.append(entry)

    # Orden curricular de categorías: posición del primer código documental
    # visto en esa categoría (todas las filas de una categoría comparten el
    # mismo primer componente del código documental).
    def _category_order(entry: dict[str, Any]) -> tuple[int, int]:
        rows_for_cat = by_category[entry["category_id"]]
        codes = [r.get("document_code") for r in rows_for_cat if r.get("document_code")]
        if not codes:
            return (999, 999)
        return (_document_code_sort_key(min(codes, key=_document_code_sort_key))[0], 0)

    category_entries.sort(
        key=lambda e: (-e["num_students"], -e["num_events"], _category_order(e), e["category_id"])
    )

    return {
        "categories": category_entries[:max_categories],
        "levels": level_entries[:max_levels],
    }


# --- Progreso observado (agregado) -------------------------------------------


def build_group_progress_summary(evidence_df: pd.DataFrame) -> dict[str, Any]:
    """Resumen agregado de mejoras verificables tras el primer éxito.

    Aclara siempre que varios eventos pueden pertenecer al mismo alumno
    (`num_retry_events` puede superar a `num_students_with_retries`), y no
    afirma que las mejoras demuestren aprendizaje: solo cuenta hechos ya
    calculados por la fase 5 (`post_success_retry_improvement`)."""
    rows = _all_rows(evidence_df)
    retry_rows = [r for r in rows if r.get("evidence_type", "").startswith("post_success_retry")]
    improvement_rows = [r for r in rows if r.get("evidence_type") == "post_success_retry_improvement"]

    students_with_retries = sorted({r["student_id"] for r in retry_rows})
    students_with_improvement = sorted({r["student_id"] for r in improvement_rows})

    steps_reduced = [r for r in improvement_rows if any("número de pasos pasó de" in f for f in (r.get("observed_facts") or []))]
    stars_increased = [r for r in improvement_rows if any("número de estrellas pasó de" in f for f in (r.get("observed_facts") or []))]
    criterion_gained = [r for r in improvement_rows if any("pasó de no cumplido a cumplido" in f for f in (r.get("observed_facts") or []))]

    return {
        "num_students_with_retries": len(students_with_retries),
        "num_retry_events": len(retry_rows),
        "num_students_with_improvement": len(students_with_improvement),
        "num_improvement_events": len(improvement_rows),
        "num_steps_reduced_events": len(steps_reduced),
        "num_stars_increased_events": len(stars_increased),
        "num_criterion_gained_events": len(criterion_gained),
    }


# --- Ejemplos representativos -------------------------------------------------

_EXAMPLE_PRIORITY = (
    "repeated_solution_no_change",
    "pre_first_success_no_change",
    "pre_first_success_change",
    "post_success_retry_improvement",
    "comparison_unavailable",
)


def select_group_examples(evidence_df: pd.DataFrame, max_examples: int = MAX_GROUP_EXAMPLES) -> list[dict[str, Any]]:
    """Hasta `max_examples` ejemplos anonimizados y diversos: como mucho uno

    por tipo de evidencia (para no repetir el mismo patrón 3 veces),
    priorizando solución repetida / cambio antes del éxito / mejora
    posterior / comparación no disponible, en ese orden. Cada fila ya trae
    `observed_facts` (hecho), `pedagogical_context` (contexto) y
    `limitations` (limitación) separados por construcción (fase 5)."""
    rows = _all_rows(evidence_df)
    by_type: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_type.setdefault(row["evidence_type"], []).append(row)

    selected: list[dict[str, Any]] = []
    for evidence_type in _EXAMPLE_PRIORITY:
        if len(selected) >= max_examples:
            break
        candidates = by_type.get(evidence_type) or []
        if not candidates:
            continue
        candidates = sorted(candidates, key=lambda r: (r["student_id"], r["level_id"]))
        selected.append(candidates[0])

    return selected[:max_examples]


def build_group_coverage_summary(evidence_df: pd.DataFrame) -> dict[str, Any]:
    """Cobertura de soluciones comparables: numerador y denominador, nunca

    solo un porcentaje suelto (instrucción explícita de esta fase, sección
    "RESUMEN DEL GRUPO")."""
    rows = _all_rows(evidence_df)
    total = len(rows)
    unavailable = sum(1 for r in rows if r.get("evidence_status") == "comparison_unavailable")
    return {
        "total_events": total,
        "comparable_events": total - unavailable,
        "comparison_unavailable_events": unavailable,
    }


def build_group_evidence_summary(evidence_df: pd.DataFrame) -> dict[str, Any]:
    """Orquesta las selecciones/agregaciones para el informe global."""
    selection = select_categories_and_levels_to_review(evidence_df)
    return {
        "categories_to_review": selection["categories"],
        "levels_to_review": selection["levels"],
        "group_patterns": build_group_patterns(evidence_df),
        "progress_summary": build_group_progress_summary(evidence_df),
        "examples": select_group_examples(evidence_df),
        "coverage_summary": build_group_coverage_summary(evidence_df),
    }
