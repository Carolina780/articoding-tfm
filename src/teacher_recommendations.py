"""Recomendaciones docentes deterministas, trazables y prudentes.

Fase 8 del rediseño hacia preguntas docentes. Traduce lo que las fases
anteriores ya seleccionaron como relevante — `src/teacher_evidence_selection.py`
(individual, fase 6) y `src/group_teacher_evidence.py` (grupo, fase 7) — en
ACCIONES CONCRETAS que un profesor puede realizar. No repite la selección
de evidencias (eso ya está hecho y probado en las fases 6 y 7): esta fase
es una capa de traducción "evidencia seleccionada → qué hacer al respecto",
nunca vuelve a decidir qué evidencia importa.

No parsea XML, no reconstruye intentos, no recalcula la señal de apoyo
(AHP): la LEE tal cual desde `metrics` (`senal_apoyo`/`senal_apoyo_score`
individual, `senal_apoyo_ponderada` grupal) solo para matizar la
PRIORIDAD de una recomendación ya generada por evidencia — nunca para
decidir si esa recomendación existe, y nunca la convierte en diagnóstico
("La señal de apoyo... aconseja examinar este nivel", nunca "demuestra
que...").

Principio central (igual que las fases 5-7): cada recomendación separa
siempre tres cosas, en campos distintos:
1. `observed_basis` — el hecho observado (reutiliza el texto ya generado
   por las fases 6/7, nunca lo reescribe desde cero).
2. `suggested_action` — una acción concreta y realista para el profesor
   (plantilla fija por `recommendation_type`, nunca "practicar más").
3. `limitations` — qué no puede concluirse de las trazas.

`teacher_facing_text` es la concatenación breve de las tres (o de dos,
cuando no hay limitación relevante que añadir), nunca las tres fundidas en
una sola frase causal.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

SCOPES = ("individual", "group")

RECOMMENDATION_TYPES = (
    "review_repeated_solution",
    "review_missing_comparison",
    "inspect_pre_success_change",
    "follow_up_failed_retry",
    "reinforce_category_with_group",
    "compare_multiple_strategies",
    "acknowledge_observed_progress",
    "no_specific_action",
)

PRIORITIES = ("high", "medium", "low", "informational")

MAX_INDIVIDUAL_RECOMMENDATIONS = 3
MAX_GROUP_RECOMMENDATIONS = 4

RECOMMENDATION_COLUMNS = [
    "recommendation_id",
    "scope",
    "student_id",
    "level_id",
    "document_code",
    "level_title",
    "category_id",
    "category_name",
    "recommendation_type",
    "priority",
    "observed_basis",
    "suggested_action",
    "teacher_facing_text",
    "source_evidence_ids",
    "source_fields",
    "evidence_status",
    "limitations",
]

# Mapa criterio de selección (fases 6/7) -> tipo de recomendación. Un mismo
# criterio significa lo mismo en alcance individual o grupal (el nombre del
# tier es idéntico en `teacher_evidence_selection.SELECTION_PRIORITY` y en
# `group_teacher_evidence.GROUP_SELECTION_PRIORITY`, salvo los dos nombres
# marcados abajo que solo existen en uno de los dos módulos).
_CRITERION_TO_TYPE = {
    "comparison_unavailable_with_several_attempts": "review_missing_comparison",  # individual
    "comparison_unavailable": "review_missing_comparison",  # grupo
    "repeated_solution_before_success": "review_repeated_solution",  # individual
    "repeated_solution_no_change": "review_repeated_solution",  # grupo
    "change_immediately_before_success": "inspect_pre_success_change",  # individual
    "change_before_success": "inspect_pre_success_change",  # grupo
    "frequent_change_before_success": "inspect_pre_success_change",  # grupo
    "failed_retry_after_success": "follow_up_failed_retry",  # individual y grupo
    "relevant_structural_change": "compare_multiple_strategies",  # individual
    "shared_structural_change": "compare_multiple_strategies",  # grupo
    "improvement_after_success": "acknowledge_observed_progress",  # individual (tier de baja prioridad)
}

# Prioridad interna de cada tipo (para elegir el criterio "dominante" de un
# nivel/categoría que cumple varios): mismo orden que
# `teacher_evidence_selection.SELECTION_PRIORITY` /
# `group_teacher_evidence.GROUP_SELECTION_PRIORITY` (comparación no
# disponible primero, mejora al final).
_TYPE_PRIORITY_ORDER = (
    "review_missing_comparison",
    "review_repeated_solution",
    "inspect_pre_success_change",
    "follow_up_failed_retry",
    "compare_multiple_strategies",
    "acknowledge_observed_progress",
)

_SUGGESTED_ACTIONS_INDIVIDUAL = {
    "review_repeated_solution": (
        "Pedir al alumno que explique la estrategia seguida en {level_id} y proponerle probar una "
        "modificación concreta antes de continuar."
    ),
    "review_missing_comparison": (
        "Revisar {level_id} en directo con el alumno, o pedirle que conserve y explique la solución "
        "la próxima vez."
    ),
    "inspect_pre_success_change": (
        "Pedir al alumno que compare los dos intentos consecutivos de {level_id} y explique el cambio "
        "observado antes del primer éxito."
    ),
    "follow_up_failed_retry": (
        "Comprobar si el alumno puede reproducir la solución de {level_id} y pedirle que explique la "
        "variación introducida en el reintento."
    ),
    "compare_multiple_strategies": (
        "Comparar con el alumno las estrategias empleadas en {level_id} antes y después del cambio "
        "estructural observado."
    ),
    "acknowledge_observed_progress": (
        "Invitar al alumno a explicar cómo consiguió la mejora observada en {level_id} tras superarlo."
    ),
}

_SUGGESTED_ACTIONS_GROUP = {
    "review_repeated_solution": (
        "Revisar en grupo {target}: puede ser útil pedir a algún alumno que explique su estrategia y "
        "proponer una variante para el resto."
    ),
    "review_missing_comparison": (
        "Repetir una breve demostración sobre {target}, ya que varias comparaciones de solución no están "
        "disponibles."
    ),
    "inspect_pre_success_change": (
        "Realizar una puesta en común breve sobre los cambios observados en {target} antes del primer "
        "éxito, sin presentar una única solución como obligatoria."
    ),
    "follow_up_failed_retry": (
        "Comprobar en grupo si los alumnos afectados pueden reproducir su solución en {target} tras el "
        "reintento fallido posterior al éxito."
    ),
    "compare_multiple_strategies": (
        "Mostrar en clase dos estrategias distintas observadas en {target}, sin señalar una como la única "
        "válida."
    ),
    "reinforce_category_with_group": (
        "Dedicar un breve repaso colectivo a {target}: mostrar dos estrategias distintas observadas o "
        "realizar una puesta en común sobre los cambios registrados."
    ),
    "acknowledge_observed_progress": (
        "Reconocer en grupo las mejoras observadas en {target} tras reintentos posteriores al éxito "
        "(reducción de pasos o estrellas adicionales)."
    ),
}

_NO_ACTION_TEXT = (
    "No se dispone de evidencias suficientes para proponer una acción específica basada en cambios de "
    "solución. Puede revisarse el recorrido general y observar al alumno en futuros intentos."
)

_NO_ACTION_TEXT_GROUP = (
    "No se dispone de evidencias suficientes en al menos 2 alumnos para proponer una acción grupal "
    "específica basada en cambios de solución. Puede revisarse el recorrido general del grupo."
)


def _is_true(value: Any) -> bool:
    return value is not None and bool(value)


def _fmt_criteria(criteria_labels: list[str] | None, limit: int = 2) -> str:
    labels = (criteria_labels or [])[:limit]
    return "; ".join(labels)


# Frase breve por criterio de selección individual (fase 6), usada SOLO para
# `observed_basis` en recomendaciones. Deliberadamente distinta del texto de
# `level["reason"]` ya mostrado en "Niveles para revisar": ambas resumen el
# mismo `matched_criteria` ya verificado por la fase 6, pero con palabras
# distintas, para que la recomendación no repita literalmente una sección ya
# visible en el mismo informe.
_CRITERION_SHORT_LABEL = {
    "comparison_unavailable_with_several_attempts": "sin solución comparable en algún intento",
    "repeated_solution_before_success": "solución repetida sin cambios antes del éxito",
    "change_immediately_before_success": "cambio de solución justo antes del éxito",
    "failed_retry_after_success": "reintento sin éxito tras haber superado el nivel",
    "relevant_structural_change": "cambio estructural relevante en la solución",
    "improvement_after_success": "mejora medible en un reintento posterior al éxito",
}

# Frase breve por `evidence_type` de una fila de `progreso_observado` (fase 6).
# Mismo motivo que `_CRITERION_SHORT_LABEL`: evitar repetir `observed_facts`
# tal cual, que ya se muestra íntegro en "Progreso observado".
_PROGRESS_SHORT_LABEL = {
    "post_success_retry_improvement": "mejora medible (pasos o estrellas) en un reintento posterior al éxito",
    "post_success_solution_change": "cambio de solución en un reintento posterior al éxito",
}


# --- Recomendaciones individuales --------------------------------------------


def _dominant_type(matched_criteria: list[str], fallback: str = "review_missing_comparison") -> str:
    """El tipo de recomendación del criterio de MAYOR prioridad entre los

    que cumple un nivel/categoría (mismo orden que las fases 6/7); nunca
    una puntuación, un índice fijo en `_TYPE_PRIORITY_ORDER`."""
    types = {_CRITERION_TO_TYPE.get(c) for c in matched_criteria}
    types.discard(None)
    for candidate_type in _TYPE_PRIORITY_ORDER:
        if candidate_type in types:
            return candidate_type
    return fallback


def _assign_individual_priority(recommendation_type: str, has_support_signal: bool | None) -> str:
    """Relación con la señal AHP (instrucción explícita, nunca la recalcula):

    - `acknowledge_observed_progress`/`no_specific_action`: siempre
      `informational` (una mejora nunca se convierte en alerta priorizada;
      regla 3: "sin prioridad de revisión pero con mejora... informativa").
    - `review_missing_comparison` (sin evidencia de SOLUCIÓN, solo de que
      falta): `medium` con señal, `low` sin ella (regla 2: "prioridad alta
      sin evidencia de solución -> observación").
    - el resto (evidencia concreta de cambio/repetición/reintento/
      estructura): `high` con señal, `low` sin ella (reglas 1 y 4).
    """
    if recommendation_type in ("acknowledge_observed_progress", "no_specific_action"):
        return "informational"
    if recommendation_type == "review_missing_comparison":
        return "medium" if has_support_signal else "low"
    return "high" if has_support_signal else "low"


def _individual_review_recommendation(
    level: dict[str, Any], student_id: str, has_support_signal: bool | None, sequence: int,
) -> dict[str, Any]:
    matched_criteria = level.get("matched_criteria") or []
    recommendation_type = _dominant_type(matched_criteria)
    level_id = level["level_id"]
    action_template = _SUGGESTED_ACTIONS_INDIVIDUAL[recommendation_type]
    suggested_action = action_template.format(level_id=level_id)
    short_labels = [_CRITERION_SHORT_LABEL[c] for c in matched_criteria if c in _CRITERION_SHORT_LABEL]
    observed_basis = (
        f"Nivel {level_id} ya señalado para revisión ({_fmt_criteria(short_labels)})."
        if short_labels
        else f"Nivel {level_id} ya señalado para revisión."
    )
    priority = _assign_individual_priority(recommendation_type, has_support_signal)
    limitations = list(level.get("limitations") or [])
    return {
        "recommendation_id": f"individual_{student_id}_{level_id}_{recommendation_type}_{sequence}",
        "scope": "individual",
        "student_id": student_id,
        "level_id": level_id,
        "document_code": level.get("document_code"),
        "level_title": level.get("level_title"),
        "category_id": level.get("category_id"),
        "category_name": level.get("category_name"),
        "recommendation_type": recommendation_type,
        "priority": priority,
        "observed_basis": observed_basis,
        "suggested_action": suggested_action,
        "teacher_facing_text": _join_text(observed_basis, suggested_action, limitations),
        "source_evidence_ids": list(level.get("related_evidence_keys") or []),
        "source_fields": ["niveles_para_revisar", "matched_criteria", "related_evidence_keys", "limitations"],
        "evidence_status": "partially_available",
        "limitations": limitations,
    }


def _individual_progress_recommendation(
    evidence_row: dict[str, Any], student_id: str, sequence: int,
) -> dict[str, Any]:
    """`evidence_row` puede ser `post_success_retry_improvement` (mejora

    numérica real: pasos/estrellas) o `post_success_solution_change`
    (la solución cambió, o se mantuvo exactamente igual, tras el éxito,
    SIN que eso implique necesariamente una mejora medible). Usar la
    misma frase de "mejora observada" para ambos sería inexacto -bug real
    encontrado en la validación con datos reales de esta fase, ver
    `alu_a/basic_operators_5` (un `post_success_solution_change` con
    `exactly_same`, ninguna mejora numérica)-: solo el primer caso usa la
    plantilla de reconocimiento de mejora.

    `observed_basis` usa una frase breve por `evidence_type`
    (`_PROGRESS_SHORT_LABEL`), no `observed_facts` completo: ese texto
    íntegro ya se muestra tal cual en "Progreso observado", y repetirlo aquí
    dejaría la acción (lo único nuevo de esta sección) en segundo plano."""
    level_id = evidence_row["level_id"]
    evidence_type = evidence_row.get("evidence_type")
    short_label = _PROGRESS_SHORT_LABEL.get(evidence_type, "cambio observado en un reintento posterior al éxito")
    observed_basis = f"Nivel {level_id}: {short_label}."
    if evidence_type == "post_success_retry_improvement":
        suggested_action = _SUGGESTED_ACTIONS_INDIVIDUAL["acknowledge_observed_progress"].format(level_id=level_id)
    else:
        suggested_action = (
            f"Comentar brevemente con el alumno el cambio de solución observado en el reintento de "
            f"{level_id}, sin presentarlo como una corrección obligatoria."
        )
    limitations = list(evidence_row.get("limitations") or [])
    key = (
        evidence_row.get("student_id"), evidence_row.get("level_id"),
        evidence_row.get("from_attempt_idx"), evidence_row.get("to_attempt_idx"), evidence_row.get("evidence_type"),
    )
    return {
        "recommendation_id": f"individual_{student_id}_{level_id}_acknowledge_observed_progress_{sequence}",
        "scope": "individual",
        "student_id": student_id,
        "level_id": level_id,
        "document_code": evidence_row.get("document_code"),
        "level_title": evidence_row.get("level_title"),
        "category_id": evidence_row.get("category_id"),
        "category_name": evidence_row.get("category_name"),
        "recommendation_type": "acknowledge_observed_progress",
        "priority": "informational",
        "observed_basis": observed_basis,
        "suggested_action": suggested_action,
        "teacher_facing_text": _join_text(observed_basis, suggested_action, limitations),
        "source_evidence_ids": [key],
        "source_fields": ["progreso_observado", "observed_facts"],
        "evidence_status": evidence_row.get("evidence_status") or "partially_available",
        "limitations": limitations,
    }


def _no_specific_action_individual(student_id: str) -> dict[str, Any]:
    return {
        "recommendation_id": f"individual_{student_id}_no_specific_action_0",
        "scope": "individual",
        "student_id": student_id,
        "level_id": None,
        "document_code": None,
        "level_title": None,
        "category_id": None,
        "category_name": None,
        "recommendation_type": "no_specific_action",
        "priority": "informational",
        "observed_basis": "No hay evidencias de cambios de solución seleccionadas para este alumno.",
        "suggested_action": _NO_ACTION_TEXT,
        "teacher_facing_text": _NO_ACTION_TEXT,
        "source_evidence_ids": [],
        "source_fields": [],
        "evidence_status": "comparison_unavailable",
        "limitations": [],
    }


def build_individual_recommendations(
    student_id: str,
    niveles_para_revisar: list[dict[str, Any]] | None,
    progreso_observado: list[dict[str, Any]] | None,
    senal_apoyo: bool | None,
    max_recommendations: int = MAX_INDIVIDUAL_RECOMMENDATIONS,
) -> list[dict[str, Any]]:
    """Hasta `max_recommendations` recomendaciones para UN alumno, a partir de

    la selección ya hecha por la fase 6 (`niveles_para_revisar`,
    `progreso_observado` de `metrics`) — nunca vuelve a decidir qué nivel
    es relevante. Reserva siempre un hueco para una mejora observada si
    existe (instrucción explícita: "no sustituir una mejora observada por
    una alerta"), diversifica niveles entre el resto de recomendaciones, y
    cae en `no_specific_action` si no hay evidencia seleccionada de ningún
    tipo."""
    niveles_para_revisar = niveles_para_revisar or []
    progreso_observado = progreso_observado or []

    review_candidates = [
        _individual_review_recommendation(level, student_id, senal_apoyo, index)
        for index, level in enumerate(niveles_para_revisar)
    ]

    # Como mucho 1 recomendación de reconocimiento por nivel (si un mismo
    # reintento generó 2 filas de evidencia -mejora y cambio de solución-,
    # no se duplica la recomendación: se queda con la primera, ya la de
    # mayor prioridad por construcción de `select_progress_observed`).
    seen_progress_levels: set[str] = set()
    progress_candidates = []
    for index, row in enumerate(progreso_observado):
        if row["level_id"] in seen_progress_levels:
            continue
        seen_progress_levels.add(row["level_id"])
        progress_candidates.append(_individual_progress_recommendation(row, student_id, index))

    if not review_candidates and not progress_candidates:
        return [_no_specific_action_individual(student_id)]

    selected: list[dict[str, Any]] = []
    if progress_candidates:
        selected.append(progress_candidates[0])

    used_levels = {r["level_id"] for r in selected}
    remaining = [r for r in review_candidates if r["level_id"] not in used_levels]
    for rec in remaining:
        if len(selected) >= max_recommendations:
            break
        selected.append(rec)
        used_levels.add(rec["level_id"])

    # Si sobran huecos y la diversidad de niveles ya se agotó, se completa
    # con el resto de candidatos de revisión (nunca se deja un hueco vacío
    # si hay evidencia disponible para llenarlo).
    if len(selected) < max_recommendations:
        for rec in review_candidates:
            if len(selected) >= max_recommendations:
                break
            if rec in selected:
                continue
            selected.append(rec)

    if len(selected) < max_recommendations:
        for rec in progress_candidates[1:]:
            if len(selected) >= max_recommendations:
                break
            selected.append(rec)

    return selected[:max_recommendations]


# --- Recomendaciones grupales -------------------------------------------------


def _group_target_text(entry: dict[str, Any], is_category: bool) -> str:
    if is_category:
        return f"la categoría {entry['category_name']}"
    return f"el nivel {entry['level_id']} ({entry['category_name']})"


def _group_observed_basis(entry: dict[str, Any], total_alumnos: int, is_category: bool) -> str:
    label = entry["category_name"] if is_category else entry["level_id"]
    criterios = _fmt_criteria(entry.get("criteria_labels"))
    return (
        f"{entry['num_students']} de {total_alumnos} alumnos registran evidencia en {label} "
        f"({entry['num_events']} eventos): {criterios}."
    )


def _affected_students(evidence_df: pd.DataFrame | None, *, level_id: str | None = None, category_id: str | None = None) -> set[str]:
    if evidence_df is None or evidence_df.empty:
        return set()
    if level_id is not None:
        subset = evidence_df[evidence_df["level_id"] == level_id]
    else:
        subset = evidence_df[evidence_df["category_id"] == category_id]
    return set(subset["student_id"])


def _assign_group_priority(has_support_overlap: bool) -> str:
    """Mismo espíritu que la versión individual, adaptado a grupo: la señal

    de apoyo (por alumno) se cruza con los alumnos realmente afectados por
    esta recomendación (nunca se recalcula, solo se lee)."""
    return "high" if has_support_overlap else "medium"


def _group_category_recommendation(
    entry: dict[str, Any], total_alumnos: int, support_student_ids: set[str], evidence_df: pd.DataFrame | None, sequence: int,
) -> dict[str, Any]:
    category_id = entry["category_id"]
    affected = _affected_students(evidence_df, category_id=category_id)
    has_support_overlap = bool(affected & support_student_ids)
    observed_basis = _group_observed_basis(entry, total_alumnos, is_category=True)
    suggested_action = _SUGGESTED_ACTIONS_GROUP["reinforce_category_with_group"].format(
        target=_group_target_text(entry, is_category=True)
    )
    limitations = list(entry.get("limitations") or [])
    return {
        "recommendation_id": f"group_category_{category_id}_reinforce_category_with_group_{sequence}",
        "scope": "group",
        "student_id": None,
        "level_id": None,
        "document_code": None,
        "level_title": None,
        "category_id": category_id,
        "category_name": entry.get("category_name"),
        "recommendation_type": "reinforce_category_with_group",
        "priority": _assign_group_priority(has_support_overlap),
        "observed_basis": observed_basis,
        "suggested_action": suggested_action,
        "teacher_facing_text": _join_text(observed_basis, suggested_action, limitations),
        "source_evidence_ids": [],
        "source_fields": ["categorias_para_revisar", "criteria_labels", "num_students", "num_events"],
        "evidence_status": "partially_available",
        "limitations": limitations,
    }


def _group_level_recommendation(
    entry: dict[str, Any], total_alumnos: int, support_student_ids: set[str], evidence_df: pd.DataFrame | None, sequence: int,
) -> dict[str, Any]:
    level_id = entry["level_id"]
    recommendation_type = _dominant_type(entry.get("matched_criteria") or [], fallback="review_missing_comparison")
    affected = _affected_students(evidence_df, level_id=level_id)
    has_support_overlap = bool(affected & support_student_ids)
    observed_basis = _group_observed_basis(entry, total_alumnos, is_category=False)
    action_key = recommendation_type if recommendation_type in _SUGGESTED_ACTIONS_GROUP else "review_missing_comparison"
    suggested_action = _SUGGESTED_ACTIONS_GROUP[action_key].format(target=_group_target_text(entry, is_category=False))
    limitations = list(entry.get("limitations") or [])
    return {
        "recommendation_id": f"group_level_{level_id}_{recommendation_type}_{sequence}",
        "scope": "group",
        "student_id": None,
        "level_id": level_id,
        "document_code": entry.get("document_code"),
        "level_title": entry.get("level_title"),
        "category_id": entry.get("category_id"),
        "category_name": entry.get("category_name"),
        "recommendation_type": recommendation_type,
        "priority": _assign_group_priority(has_support_overlap),
        "observed_basis": observed_basis,
        "suggested_action": suggested_action,
        "teacher_facing_text": _join_text(observed_basis, suggested_action, limitations),
        "source_evidence_ids": [],
        "source_fields": ["niveles_para_revisar_evidencia", "matched_criteria", "num_students", "num_events"],
        "evidence_status": "partially_available",
        "limitations": limitations,
    }


_PATTERN_TYPE_TO_RECOMMENDATION = {
    "comparison_unavailable": "review_missing_comparison",
    "repeated_solution_no_change": "review_repeated_solution",
    "content_only_change": "inspect_pre_success_change",
    "structural_reorganization": "compare_multiple_strategies",
    "block_change": "compare_multiple_strategies",
}


def _group_pattern_recommendation(pattern: dict[str, Any], total_alumnos: int, sequence: int) -> dict[str, Any] | None:
    pattern_type = pattern["pattern_type"]
    if pattern_type == "post_success_retry":
        return None  # el reconocimiento de progreso se construye aparte, con progreso_grupal
    recommendation_type = _PATTERN_TYPE_TO_RECOMMENDATION.get(pattern_type)
    if recommendation_type is None:
        return None
    examples = pattern.get("example_levels") or []
    target = f"los niveles {', '.join(examples)}" if examples else "los niveles afectados"
    observed_basis = (
        f"{pattern['num_students']} alumnos, {pattern['num_levels']} niveles, {pattern['num_events']} eventos "
        f"({', '.join(examples) if examples else 'sin ejemplos disponibles'}). {pattern['interpretation']}"
    )
    suggested_action = _SUGGESTED_ACTIONS_GROUP[recommendation_type].format(target=target)
    return {
        "recommendation_id": f"group_pattern_{pattern_type}_{recommendation_type}_{sequence}",
        "scope": "group",
        "student_id": None,
        "level_id": None,
        "document_code": None,
        "level_title": None,
        "category_id": None,
        "category_name": None,
        "recommendation_type": recommendation_type,
        "priority": "medium",
        "observed_basis": observed_basis,
        "suggested_action": suggested_action,
        "teacher_facing_text": _join_text(observed_basis, suggested_action, []),
        "source_evidence_ids": [],
        "source_fields": ["patrones_grupales", "pattern_type", "num_students", "num_events", "example_levels"],
        "evidence_status": "partially_available",
        "limitations": [],
    }


def _group_progress_recommendation(progreso_grupal: dict[str, Any], total_alumnos: int) -> dict[str, Any] | None:
    n_students = progreso_grupal.get("num_students_with_improvement") or 0
    if not n_students:
        return None
    observed_basis = (
        f"{n_students} de {total_alumnos} alumnos obtuvieron una mejora medible en reintentos posteriores "
        f"al éxito ({progreso_grupal.get('num_improvement_events', 0)} eventos: "
        f"{progreso_grupal.get('num_steps_reduced_events', 0)} con reducción de pasos, "
        f"{progreso_grupal.get('num_stars_increased_events', 0)} con aumento de estrellas)."
    )
    suggested_action = _SUGGESTED_ACTIONS_GROUP["acknowledge_observed_progress"].format(
        target="los niveles con mejoras observadas"
    )
    return {
        "recommendation_id": "group_progress_acknowledge_observed_progress_0",
        "scope": "group",
        "student_id": None,
        "level_id": None,
        "document_code": None,
        "level_title": None,
        "category_id": None,
        "category_name": None,
        "recommendation_type": "acknowledge_observed_progress",
        "priority": "informational",
        "observed_basis": observed_basis,
        "suggested_action": suggested_action,
        "teacher_facing_text": _join_text(observed_basis, suggested_action, []),
        "source_evidence_ids": [],
        "source_fields": ["progreso_grupal", "num_students_with_improvement", "num_improvement_events"],
        "evidence_status": "partially_available",
        "limitations": [],
    }


def _no_specific_action_group() -> dict[str, Any]:
    return {
        "recommendation_id": "group_no_specific_action_0",
        "scope": "group",
        "student_id": None,
        "level_id": None,
        "document_code": None,
        "level_title": None,
        "category_id": None,
        "category_name": None,
        "recommendation_type": "no_specific_action",
        "priority": "informational",
        "observed_basis": "No hay categorías, niveles ni patrones con evidencia en al menos 2 alumnos.",
        "suggested_action": _NO_ACTION_TEXT_GROUP,
        "teacher_facing_text": _NO_ACTION_TEXT_GROUP,
        "source_evidence_ids": [],
        "source_fields": [],
        "evidence_status": "comparison_unavailable",
        "limitations": [],
    }


def build_group_recommendations(
    categorias_para_revisar: list[dict[str, Any]] | None,
    niveles_para_revisar: list[dict[str, Any]] | None,
    patrones_grupales: list[dict[str, Any]] | None,
    progreso_grupal: dict[str, Any] | None,
    senal_apoyo_ponderada: list[dict[str, Any]] | None,
    total_alumnos: int,
    group_evidence: pd.DataFrame | None = None,
    max_recommendations: int = MAX_GROUP_RECOMMENDATIONS,
) -> list[dict[str, Any]]:
    """Hasta `max_recommendations` recomendaciones grupales, a partir de la

    selección ya hecha por la fase 7 (`categorias_para_revisar`,
    `niveles_para_revisar_evidencia`, `patrones_grupales`,
    `progreso_grupal` de `metrics`) — todas ya exigen ≥2 alumnos únicos por
    construcción, así que un caso individual nunca llega aquí. Prioridad:
    categorías primero (más alcance), luego niveles no cubiertos ya por una
    categoría seleccionada, luego patrones no cubiertos, y una mejora de
    grupo si existe. `group_evidence` (la tabla completa, opcional) solo se
    usa para cruzar alumnos afectados con la señal de apoyo (prioridad),
    nunca para volver a seleccionar evidencia."""
    categorias_para_revisar = categorias_para_revisar or []
    niveles_para_revisar = niveles_para_revisar or []
    patrones_grupales = patrones_grupales or []
    progreso_grupal = progreso_grupal or {}
    senal_apoyo_ponderada = senal_apoyo_ponderada or []

    support_student_ids = {row["student_id"] for row in senal_apoyo_ponderada if _is_true(row.get("senal_apoyo"))}

    selected: list[dict[str, Any]] = []
    covered_category_ids: set[str] = set()

    for index, entry in enumerate(categorias_para_revisar):
        if len(selected) >= max_recommendations:
            break
        rec = _group_category_recommendation(entry, total_alumnos, support_student_ids, group_evidence, index)
        selected.append(rec)
        covered_category_ids.add(entry["category_id"])

    for index, entry in enumerate(niveles_para_revisar):
        if len(selected) >= max_recommendations:
            break
        if entry.get("category_id") in covered_category_ids:
            continue  # ya cubierto a nivel de categoría: evita 2 recomendaciones sobre el mismo hecho
        selected.append(_group_level_recommendation(entry, total_alumnos, support_student_ids, group_evidence, index))

    for index, pattern in enumerate(patrones_grupales):
        if len(selected) >= max_recommendations:
            break
        rec = _group_pattern_recommendation(pattern, total_alumnos, index)
        if rec is None:
            continue
        # Evita duplicar la misma acción ya cubierta por categoría/nivel.
        if any(s["recommendation_type"] == rec["recommendation_type"] for s in selected):
            continue
        selected.append(rec)

    if len(selected) < max_recommendations:
        progress_rec = _group_progress_recommendation(progreso_grupal, total_alumnos)
        if progress_rec is not None:
            selected.append(progress_rec)

    if not selected:
        return [_no_specific_action_group()]

    return selected[:max_recommendations]


# --- Utilidades compartidas ---------------------------------------------------


def format_limitation_sentence(limitation: str) -> str:
    """Presentación uniforme de una limitación: "Limitación: Frase con

    mayúscula inicial y punto final." Única fuente de verdad para el
    formato, usada tanto por `_join_text` (informe determinista/PDF) como
    por `app._render_recommendation_cards` (tarjetas de Streamlit), para
    que ambos coincidan (microcorrección de presentación, sección 2): antes
    Streamlit mostraba la limitación cruda, sin la etiqueta "Limitación:"
    que ya llevaba el PDF/Markdown.
    """
    if not limitation:
        return ""
    sentence = limitation[0].upper() + limitation[1:]
    if not sentence.endswith((".", "!", "?")):
        sentence += "."
    return f"Limitación: {sentence}"


def _join_text(observed_basis: str, suggested_action: str, limitations: list[str]) -> str:
    """`teacher_facing_text`: hecho + acción + (como mucho) una limitación,

    2-3 frases, nunca las tres fundidas en una única afirmación causal.

    Cuando hay varias limitaciones disponibles se elige la más breve (más
    concreta), no la primera alfabética: las entradas de grupo agregan
    limitaciones de varias filas de evidencia, y una advertencia pedagógica
    genérica (larga, casi idéntica entre categorías) puede ordenar antes que
    otras más específicas y mucho más cortas, repitiendo el mismo texto
    largo en varias recomendaciones sin aportar información adicional.
    """
    parts = [p for p in (observed_basis, suggested_action) if p]
    if limitations:
        formatted = format_limitation_sentence(min(limitations, key=len))
        if formatted:
            parts.append(formatted)
    return " ".join(parts)


RECOMMENDATION_FORBIDDEN_VOCABULARY = [
    "comprendió", "comprendio", "comprendieron",
    "no comprendió", "no comprendio", "no comprendieron",
    "no entiende", "no entienden",
    "corrigió su error", "corrigio su error", "corrigieron sus errores",
    "se dio cuenta",
    "domina", "no domina", "dominó", "domino", "dominaron",
    "tiene dificultad", "tienen dificultad", "tiene dificultades", "tienen dificultades",
    "carece de conocimientos",
    "solución correcta", "solucion correcta",
    "solución incorrecta", "solucion incorrecta",
    "solución óptima", "solucion optima",
    "gracias a este cambio",
    "este cambio permitió", "este cambio permitio", "cambio permitió superar",
    "debe esforzarse más", "debe esforzarse mas",
]


def validate_recommendations(recommendations: list[dict[str, Any]]) -> list[str]:
    """Valida la estructura y el vocabulario de una lista de recomendaciones.

    Devuelve una lista de problemas (vacía si no hay ninguno). No lanza
    excepciones."""
    problems: list[str] = []
    seen_ids: set[str] = set()
    for index, rec in enumerate(recommendations):
        prefix = f"recomendación #{index} ({rec.get('recommendation_id')})"
        missing = [c for c in RECOMMENDATION_COLUMNS if c not in rec]
        if missing:
            problems.append(f"{prefix}: faltan campos {missing}")
            continue
        if rec["scope"] not in SCOPES:
            problems.append(f"{prefix}: scope inválido ({rec['scope']!r})")
        if rec["recommendation_type"] not in RECOMMENDATION_TYPES:
            problems.append(f"{prefix}: recommendation_type inválido ({rec['recommendation_type']!r})")
        if rec["priority"] not in PRIORITIES:
            problems.append(f"{prefix}: priority inválida ({rec['priority']!r})")
        if rec["recommendation_id"] in seen_ids:
            problems.append(f"{prefix}: recommendation_id duplicado")
        seen_ids.add(rec["recommendation_id"])

        for field in ("teacher_facing_text", "observed_basis", "suggested_action"):
            value = rec.get(field) or ""
            lowered = value.lower()
            for term in RECOMMENDATION_FORBIDDEN_VOCABULARY:
                if term in lowered:
                    problems.append(f"{prefix}: campo '{field}' contiene vocabulario prohibido {term!r}")

    return problems
