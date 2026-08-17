"""Capa determinista de evidencias docentes contextualizadas.

Fase 5 del rediseño hacia preguntas docentes. Combina, de forma trazable y
SIN LLM, tres fuentes ya construidas y validadas en fases anteriores:

- `src/solution_diff.py` (transiciones estructurales entre intentos
  consecutivos, en particular las que preceden inmediatamente al primer
  éxito);
- `src/post_success_retries.py` (intentos posteriores al primer éxito de
  cada alumno en cada nivel);
- `src/articoding_pedagogy.py` (catálogo pedagógico mínimo de los 56
  niveles).

Este módulo NO vuelve a parsear XML de Blockly ni a reconstruir intentos:
consume las tablas ya generadas por `diff_consecutive_attempts` y
`find_post_success_retries` tal cual. No compara con el solucionario, no
clasifica soluciones como correctas/incorrectas/óptimas, no genera
recomendaciones docentes y no usa ningún modelo de lenguaje: toda la
generación de texto es determinista (formateo de cadenas sobre datos ya
calculados).

Principio central: cada evidencia separa siempre tres cosas, en campos
distintos, sin mezclarlas en una única afirmación causal:
1. Hecho observado (`observed_facts`, derivado únicamente de columnas de
   `solution_diff`/`post_success_retries`).
2. Contexto pedagógico documentado (`pedagogical_context`, derivado
   únicamente del catálogo de `articoding_pedagogy`, con la fórmula "La
   categoría trabaja..." cuando el dato procede de la categoría —
   siempre, porque el catálogo actual no documenta objetivos específicos
   por nivel).
3. Limitaciones de interpretación (`limitations`).

Tipos de evidencia
-------------------
Los siete tipos mínimos pedidos, más dos añadidos y documentados aquí
explícitamente porque los siete no bastan para cumplir instrucciones
literales del encargo:

- `pre_first_success_change` / `pre_first_success_no_change` /
  `post_success_retry_improvement` / `post_success_retry_same_result` /
  `post_success_retry_failed` / `post_success_solution_change` /
  `comparison_unavailable`: los siete tipos mínimos pedidos.
- `repeated_solution_no_change` (AÑADIDO): la sección "REPETICIÓN SIN
  CAMBIOS" del encargo pide conservar el hecho también para transiciones
  fallo→fallo con `no_change`, no solo para la que precede inmediatamente
  al primer éxito (esa es siempre fallo→éxito, nunca fallo→fallo, así que
  `pre_first_success_no_change` no puede cubrir este caso). Se limita a
  fallo→fallo para no solaparse con `post_success_retry_*` (que ya cubre,
  con su propio anclaje al primer éxito, los intentos posteriores a él).
- `post_success_retry_regression` (AÑADIDO): la sección "REINTENTOS
  POSTERIORES AL ÉXITO" enumera mejora/mismo resultado/fallo, pero un
  reintento CON éxito puede obtener MENOS estrellas o perder un criterio
  respecto al primer éxito (p. ej. dejar de cumplir "pasos mínimos"); no
  hay instrucción que pida ocultar ese caso, y etiquetarlo como "mismo
  resultado" sería inexacto. Nunca se usa la palabra "empeorar" ni
  "peor": el nombre describe la dirección del cambio medido (estrellas o
  criterio perdido), no un juicio.

`build_transition_evidence` NUNCA genera evidencia para transiciones
posteriores al primer éxito salvo el caso `repeated_solution_no_change`
(fallo→fallo): las que sí implican un cambio de resultado tras el primer
éxito ya las cubre `build_post_success_evidence`, anclada correctamente al
primer éxito (no al intento inmediatamente anterior); generarlas también
aquí duplicaría la misma información con dos criterios de comparación
distintos.

Traducción de bloques: reutiliza `label_for_block_type` de
`src/solution_diff.py` (la correspondencia pequeña y conservadora ya
construida en la fase 3) en vez de duplicarla.
"""

from __future__ import annotations

import copy
from typing import Any

import pandas as pd

from src.articoding_pedagogy import get_level_metadata
from src.post_success_retries import find_post_success_retries
from src.solution_diff import diff_consecutive_attempts, label_for_block_type

EVIDENCE_TYPES = (
    "pre_first_success_change",
    "pre_first_success_no_change",
    "post_success_retry_improvement",
    "post_success_retry_same_result",
    "post_success_retry_failed",
    "post_success_retry_regression",
    "post_success_solution_change",
    "repeated_solution_no_change",
    "comparison_unavailable",
)

EVIDENCE_STATUSES = ("verified", "partially_available", "comparison_unavailable")

EVIDENCE_COLUMNS = [
    "student_id",
    "level_id",
    "document_code",
    "level_title",
    "category_id",
    "category_name",
    "main_concept",
    "evidence_type",
    "from_attempt_idx",
    "to_attempt_idx",
    "from_success",
    "to_success",
    "timestamp",
    "same_session",
    "elapsed_seconds",
    "observed_facts",
    "pedagogical_context",
    "teacher_facing_text",
    "technical_block_types",
    "readable_block_labels",
    "source_fields",
    "evidence_status",
    "limitations",
]

# Vocabulario explícitamente prohibido por el encargo: causal, psicológico o
# evaluativo. Se comprueba en minúsculas y sin acentuar como variante
# adicional (la generación propia nunca produce acentos incorrectos, pero
# `validate_teacher_evidence` debe detectar también texto pegado a mano en
# los tests).
#
# "no entiende" se añadió en la fase del informe individual (encargo con un
# ejemplo explícito de vocabulario no permitido, "El alumno no entiende las
# variables."), que reutiliza esta misma lista para validar la selección de
# evidencias (`src/teacher_evidence_selection.py`) — no había sustituto por
# substring ya cubierto (ni "comprendió" ni "dificultad" lo detectan).
#
# Las variantes en plural ("comprendieron", "corrigieron sus errores",
# "dominaron", "tienen dificultad", "cambio permitió superar", "mayoría
# aprendió") se añadieron en la fase del informe global (encargo con esos
# ejemplos textuales, referidos al GRUPO en plural): las formas en singular
# ya listadas no son substring de la conjugación en plural (p. ej.
# "comprendió" no aparece dentro de "comprendieron"), así que
# `src/group_teacher_evidence.py` los necesitaba explícitos para que
# `validate_teacher_evidence` los siga detectando.
FORBIDDEN_VOCABULARY = [
    "comprendió", "comprendio", "comprendieron",
    "no comprendió", "no comprendio", "no comprendieron",
    "no entiende",
    "corrigió su error", "corrigio su error", "corrigieron sus errores",
    "se dio cuenta",
    "dominó", "domino", "dominaron",
    "tiene dificultad", "tienen dificultad",
    "solución incorrecta", "solucion incorrecta",
    "solución correcta", "solucion correcta",
    "gracias a este cambio",
    "este cambio permitió", "este cambio permitio", "cambio permitió superar",
    "mejor solución", "mejor solucion",
    "solución óptima", "solucion optima",
    "mayoría aprendió",
]

_STAR_CRITERION_LABELS = {
    "minimum_steps_change": "pasos mínimos",
    "special_block_change": "uso del bloque especial",
    "no_hanging_code_change": "código sin dejar bloques sueltos",
}

_SOLUTION_CHANGE_FACTS = {
    "exactly_same": (
        "La solución del reintento es exactamente igual a la del primer intento con éxito."
    ),
    "same_structure_different_content": (
        "La solución del reintento tiene la misma estructura que la del primer éxito, "
        "con contenido distinto (variables, literales o campos)."
    ),
    "different_structure": (
        "La solución del reintento tiene una estructura distinta a la del primer éxito."
    ),
}

_NO_CHANGE_LIMITATION = (
    "Las trazas no permiten conocer por qué se repitió la solución ni qué acciones "
    "realizó el alumno fuera del espacio de trabajo registrado."
)

_IMPROVEMENT_INTENT_LIMITATION = (
    "Este patrón es compatible con una revisión de la solución, pero las trazas no "
    "permiten conocer la intención del alumno."
)

_FAILED_RETRY_LIMITATION = (
    "El reintento no tiene éxito registrado: no se interpreta como retroceso ni como "
    "dificultad, solo se registra el resultado."
)


def _as_sentence(fragment: str) -> str:
    """Convierte un fragmento crudo (p. ej. el `limitations` de

    `src/solution_diff.py`, en minúscula y sin punto final: "solución del
    intento de origen no disponible o no interpretable") en una frase bien
    formada, para que nunca quede como texto suelto al concatenarse con
    otras frases (`_build_teacher_text` aquí, `_join_text` en
    `teacher_recommendations.py`). No cambia el campo original de
    `solution_diff.py` (que ya tiene su propio uso correcto, ver
    `describe_diff`), solo esta copia derivada."""
    if not fragment:
        return fragment
    sentence = fragment[0].upper() + fragment[1:]
    if not sentence.endswith((".", "!", "?")):
        sentence += "."
    return sentence


def _fmt_number(value: Any) -> Any:
    """Formatea un número para texto docente: pandas convierte columnas

    `int` con algún `None` mezclado (reintentos fallidos sin pasos/estrellas
    registrados) a `float64` completo, así que un valor entero real como 7
    llega aquí como `7.0`; se muestra como `7` para no sugerir precisión
    decimal donde no la hay. No cambia el valor almacenado, solo su
    representación en el texto."""
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _is_true(value: Any) -> bool:
    """`value is True` que también funciona con `numpy.bool_` (ver el mismo

    helper duplicado, por el mismo motivo, en `solution_diff.py` y
    `post_success_retries.py`: celdas de un DataFrame de pandas devuelven
    `numpy.bool_`, no `bool`)."""
    return value is not None and bool(value)


def _level_context(level_id: str) -> dict[str, Any]:
    """Contexto pedagógico de un nivel, o un contexto vacío con limitación

    explícita si el nivel no está en el catálogo (nunca se inventa
    categoría ni concepto)."""
    try:
        level = get_level_metadata(level_id)
    except KeyError:
        return {
            "document_code": None,
            "level_title": None,
            "category_id": None,
            "category_name": None,
            "main_concept": None,
            "pedagogical_context": None,
            "catalog_limitation": (
                f"El nivel '{level_id}' no está presente en el catálogo pedagógico; "
                "no hay contexto de categoría ni concepto verificado disponible."
            ),
            "catalog_source_status": None,
        }

    pedagogical_context = (
        f"El nivel «{level['title']}» pertenece a la categoría {level['category_name']} "
        f"(código {level['document_code']})."
    )
    if level["main_concept"]:
        pedagogical_context += f" La categoría trabaja: {level['main_concept']}."

    return {
        "document_code": level["document_code"],
        "level_title": level["title"],
        "category_id": level["category_id"],
        "category_name": level["category_name"],
        "main_concept": level["main_concept"],
        "pedagogical_context": pedagogical_context,
        "catalog_limitation": level["limitations"],
        "catalog_source_status": level["source_status"],
    }


def _evidence_status(catalog_source_status: str | None) -> str:
    """`verified` solo si el propio catálogo certifica el nivel como

    `verified` (hoy ningún nivel lo es: todos son `partially_verified` o
    `manual_review_required`, ver fase 4); en cualquier otro caso,
    `partially_available`. Nunca se inventa un estado mejor del que
    respalda la fuente."""
    if catalog_source_status == "verified":
        return "verified"
    return "partially_available"


def _build_teacher_text(
    facts: list[str],
    pedagogical_sentence: str | None,
    limitation_sentence: str | None,
    max_facts: int = 4,
) -> str:
    """Concatenación determinista y breve: como mucho `max_facts` hechos,

    luego la frase de contexto pedagógico, luego (si aplica) una única
    frase de limitación relevante. Nunca repite una frase ya incluida."""
    parts: list[str] = []
    seen: set[str] = set()
    for fact in facts[:max_facts]:
        if fact and fact not in seen:
            parts.append(fact)
            seen.add(fact)
    if pedagogical_sentence and pedagogical_sentence not in seen:
        parts.append(pedagogical_sentence)
        seen.add(pedagogical_sentence)
    if limitation_sentence and limitation_sentence not in seen:
        parts.append(limitation_sentence)
    return " ".join(parts)


def _finish_row(
    *,
    student_id: str,
    level_id: str,
    ctx: dict[str, Any],
    evidence_type: str,
    from_attempt_idx: Any,
    to_attempt_idx: Any,
    from_success: Any,
    to_success: Any,
    timestamp: Any,
    same_session: Any,
    elapsed_seconds: Any,
    observed_facts: list[str],
    technical_block_types: list[str],
    source_fields: list[str],
    limitations: list[str],
    limitation_sentence: str | None,
) -> dict[str, Any]:
    readable_block_labels = [label_for_block_type(t) for t in technical_block_types]
    evidence_status = (
        "comparison_unavailable"
        if evidence_type == "comparison_unavailable"
        else _evidence_status(ctx["catalog_source_status"])
    )
    teacher_facing_text = _build_teacher_text(
        observed_facts, ctx["pedagogical_context"], limitation_sentence
    )
    return {
        "student_id": student_id,
        "level_id": level_id,
        "document_code": ctx["document_code"],
        "level_title": ctx["level_title"],
        "category_id": ctx["category_id"],
        "category_name": ctx["category_name"],
        "main_concept": ctx["main_concept"],
        "evidence_type": evidence_type,
        "from_attempt_idx": from_attempt_idx,
        "to_attempt_idx": to_attempt_idx,
        "from_success": from_success,
        "to_success": to_success,
        "timestamp": timestamp,
        "same_session": same_session,
        "elapsed_seconds": elapsed_seconds,
        "observed_facts": observed_facts,
        "pedagogical_context": ctx["pedagogical_context"],
        "teacher_facing_text": teacher_facing_text,
        "technical_block_types": technical_block_types,
        "readable_block_labels": readable_block_labels,
        "source_fields": sorted(set(source_fields)),
        "evidence_status": evidence_status,
        "limitations": limitations,
    }


# --- Evidencias de transición (solution_diff.py) ----------------------------


def _transition_evidence_row(row: pd.Series, evidence_type: str) -> dict[str, Any]:
    level_id = row["level_name"]
    ctx = _level_context(level_id)

    from_word = "éxito" if _is_true(row["from_success"]) else "fallo"
    to_word = "éxito" if _is_true(row["to_success"]) else "fallo"
    lead_fact = (
        f"Intento {row['from_attempt_idx']} ({from_word}) → "
        f"intento {row['to_attempt_idx']} ({to_word})."
    )

    source_fields = [
        "from_attempt_idx", "to_attempt_idx", "from_success", "to_success",
        "transition_type", "immediately_precedes_first_success",
    ]

    technical_block_types: list[str] = []
    limitation_sentence: str | None = None

    if evidence_type == "comparison_unavailable":
        observed_facts = [lead_fact, *row["summary_facts"]]
        source_fields.append("comparison_available")
    else:
        observed_facts = [lead_fact, *row["summary_facts"]]
        source_fields += [
            "structure_change_category", "exactly_same", "structurally_same",
            "block_types_added", "block_types_removed", "field_changes",
            "variables_changed", "literals_added", "literals_removed",
            "summary_facts",
        ]
        technical_block_types = sorted(
            set(row["block_types_added"]) | set(row["block_types_removed"])
        )
        if evidence_type in ("pre_first_success_no_change", "repeated_solution_no_change"):
            limitation_sentence = _NO_CHANGE_LIMITATION

    limitations: list[str] = []
    if row.get("limitations"):
        limitations.append(_as_sentence(row["limitations"]))
    if limitation_sentence:
        limitations.append(limitation_sentence)
    if ctx["catalog_limitation"]:
        limitations.append(ctx["catalog_limitation"])
        source_fields.append("catalog.limitations")
    if ctx["category_name"]:
        source_fields += ["catalog.category_name", "catalog.main_concept"]

    return _finish_row(
        student_id=row["student_id"],
        level_id=level_id,
        ctx=ctx,
        evidence_type=evidence_type,
        from_attempt_idx=row["from_attempt_idx"],
        to_attempt_idx=row["to_attempt_idx"],
        from_success=row["from_success"],
        to_success=row["to_success"],
        timestamp=row["to_timestamp"],
        same_session=row["same_session"],
        elapsed_seconds=row["elapsed_seconds"],
        observed_facts=observed_facts,
        technical_block_types=technical_block_types,
        source_fields=source_fields,
        limitations=limitations,
        limitation_sentence=limitation_sentence,
    )


def build_transition_evidence(transitions_df: pd.DataFrame) -> pd.DataFrame:
    """Evidencias derivadas de `diff_consecutive_attempts`.

    Genera una fila cuando:
    - la transición precede inmediatamente al primer éxito
      (`immediately_precedes_first_success=True`): `pre_first_success_change`,
      `pre_first_success_no_change` o `comparison_unavailable` según
      corresponda (ver docstring del módulo);
    - es una transición fallo→fallo con la misma solución
      (`no_change`) o sin comparación posible: `repeated_solution_no_change`
      o `comparison_unavailable` (ver docstring del módulo: cubre el caso
      "fallo→fallo... no_change" que `pre_first_success_no_change` no puede
      representar, sin solaparse con `build_post_success_evidence`).

    No genera fila para el resto de transiciones (p. ej. fallo→fallo CON
    cambio que no precede al primer éxito, o cualquier transición que
    involucre un éxito posterior al primero): no son "acontecimientos"
    que este encargo pida cubrir aquí, y las segundas ya las cubre, con un
    ancla más correcta (el primer éxito, no el intento inmediatamente
    anterior), `build_post_success_evidence`.
    """
    rows: list[dict[str, Any]] = []
    for _, row in transitions_df.iterrows():
        immediately = _is_true(row["immediately_precedes_first_success"])
        comparison_available = _is_true(row["comparison_available"])
        no_change = comparison_available and _is_true(row["exactly_same"])

        evidence_type: str | None = None
        if immediately:
            if not comparison_available:
                evidence_type = "comparison_unavailable"
            elif no_change:
                evidence_type = "pre_first_success_no_change"
            else:
                evidence_type = "pre_first_success_change"
        elif row["transition_type"] == "failure_to_failure":
            if not comparison_available:
                evidence_type = "comparison_unavailable"
            elif no_change:
                evidence_type = "repeated_solution_no_change"

        if evidence_type is None:
            continue
        rows.append(_transition_evidence_row(row, evidence_type))

    return pd.DataFrame(rows, columns=EVIDENCE_COLUMNS)


# --- Evidencias de reintento posterior al éxito (post_success_retries.py) ---


def _classify_post_success_result(row: pd.Series) -> str:
    if not _is_true(row["retry_success"]):
        return "post_success_retry_failed"

    stars_status = row["comparison_status"]
    steps_delta = row["steps_delta"]
    changes = [
        row["minimum_steps_change"], row["special_block_change"], row["no_hanging_code_change"],
    ]
    any_gained = "gained" in changes
    any_lost = "lost" in changes
    steps_reduced = steps_delta is not None and steps_delta < 0

    if stars_status == "comparison_unavailable" and steps_delta is None and not any_gained and not any_lost:
        return "comparison_unavailable"
    if stars_status == "increase" or any_gained or steps_reduced:
        return "post_success_retry_improvement"
    if stars_status == "decrease" or any_lost:
        return "post_success_retry_regression"
    return "post_success_retry_same_result"


def _post_success_result_row(row: pd.Series) -> dict[str, Any]:
    level_id = row["level_name"]
    ctx = _level_context(level_id)
    evidence_type = _classify_post_success_result(row)
    retry_success = _is_true(row["retry_success"])

    lead_fact = (
        f"Intento posterior al primer éxito (nº {row['retry_sequence_number']}, "
        f"intento {row['retry_attempt_idx']}): "
        f"{'éxito' if retry_success else 'sin éxito registrado'}."
    )
    facts = [lead_fact]
    source_fields = [
        "retry_sequence_number", "retry_attempt_idx", "retry_success",
        "first_success_attempt_idx",
    ]

    fs_steps, retry_steps = row["first_success_steps"], row["retry_steps"]
    if fs_steps is not None and retry_steps is not None:
        facts.append(
            f"El número de pasos pasó de {_fmt_number(fs_steps)} a {_fmt_number(retry_steps)}."
        )
        source_fields += ["first_success_steps", "retry_steps", "steps_delta"]

    fs_stars, retry_stars = row["first_success_stars"], row["retry_stars"]
    if fs_stars is not None and retry_stars is not None:
        facts.append(
            f"El número de estrellas pasó de {_fmt_number(fs_stars)} a {_fmt_number(retry_stars)}."
        )
        source_fields += ["first_success_stars", "retry_stars", "stars_delta", "comparison_status"]

    for change_col, label in _STAR_CRITERION_LABELS.items():
        change = row[change_col]
        if change == "gained":
            facts.append(f"El criterio '{label}' pasó de no cumplido a cumplido.")
            source_fields.append(change_col)
        elif change == "lost":
            facts.append(f"El criterio '{label}' pasó de cumplido a no cumplido.")
            source_fields.append(change_col)

    limitation_sentence: str | None = None
    if evidence_type == "post_success_retry_improvement":
        limitation_sentence = _IMPROVEMENT_INTENT_LIMITATION
    elif evidence_type == "post_success_retry_failed":
        limitation_sentence = _FAILED_RETRY_LIMITATION

    limitations: list[str] = []
    if row.get("limitations"):
        limitations.append(_as_sentence(row["limitations"]))
    if limitation_sentence:
        limitations.append(limitation_sentence)
    if ctx["catalog_limitation"]:
        limitations.append(ctx["catalog_limitation"])
        source_fields.append("catalog.limitations")
    if ctx["category_name"]:
        source_fields += ["catalog.category_name", "catalog.main_concept"]

    return _finish_row(
        student_id=row["student_id"],
        level_id=level_id,
        ctx=ctx,
        evidence_type=evidence_type,
        from_attempt_idx=row["first_success_attempt_idx"],
        to_attempt_idx=row["retry_attempt_idx"],
        from_success=True,
        to_success=row["retry_success"],
        timestamp=row["retry_timestamp"],
        same_session=row["same_session"],
        elapsed_seconds=row["elapsed_seconds"],
        observed_facts=facts,
        technical_block_types=[],
        source_fields=source_fields,
        limitations=limitations,
        limitation_sentence=limitation_sentence,
    )


def _post_success_solution_row(row: pd.Series) -> dict[str, Any]:
    level_id = row["level_name"]
    ctx = _level_context(level_id)
    status = row["solution_change_status"]
    evidence_type = "comparison_unavailable" if status == "comparison_unavailable" else "post_success_solution_change"

    lead_fact = (
        f"Comparación de solución (intento {row['retry_attempt_idx']} frente al "
        f"primer éxito, intento {row['first_success_attempt_idx']})."
    )
    facts = [lead_fact]
    if status in _SOLUTION_CHANGE_FACTS:
        facts.append(_SOLUTION_CHANGE_FACTS[status])
    else:
        facts.append("No se puede comparar la solución del reintento con la del primer éxito.")

    source_fields = [
        "solution_change_status", "first_success_exact_hash", "retry_exact_hash",
        "first_success_structural_hash", "retry_structural_hash",
        "first_success_attempt_idx", "retry_attempt_idx",
    ]

    limitations: list[str] = []
    if row.get("limitations"):
        limitations.append(_as_sentence(row["limitations"]))
    if ctx["catalog_limitation"]:
        limitations.append(ctx["catalog_limitation"])
        source_fields.append("catalog.limitations")
    if ctx["category_name"]:
        source_fields += ["catalog.category_name", "catalog.main_concept"]

    return _finish_row(
        student_id=row["student_id"],
        level_id=level_id,
        ctx=ctx,
        evidence_type=evidence_type,
        from_attempt_idx=row["first_success_attempt_idx"],
        to_attempt_idx=row["retry_attempt_idx"],
        from_success=True,
        to_success=row["retry_success"],
        timestamp=row["retry_timestamp"],
        same_session=row["same_session"],
        elapsed_seconds=row["elapsed_seconds"],
        observed_facts=facts,
        technical_block_types=[],
        source_fields=source_fields,
        limitations=limitations,
        limitation_sentence=None,
    )


def build_post_success_evidence(retries_df: pd.DataFrame) -> pd.DataFrame:
    """Evidencias derivadas de `find_post_success_retries`.

    Genera DOS filas por reintento (no son duplicados: cada una describe
    un hecho distinto, con su propio `evidence_type`, y ambas comparten
    `(student_id, level_id, from_attempt_idx, to_attempt_idx)` pero nunca
    el mismo `evidence_type`, ver `validate_teacher_evidence`):
    - una sobre el RESULTADO del reintento (estrellas/pasos/criterios):
      `post_success_retry_improvement` / `_same_result` / `_failed` /
      `_regression` / `comparison_unavailable`;
    - una sobre el CAMBIO DE SOLUCIÓN respecto al primer éxito:
      `post_success_solution_change` / `comparison_unavailable`.
    """
    rows: list[dict[str, Any]] = []
    for _, row in retries_df.iterrows():
        rows.append(_post_success_result_row(row))
        rows.append(_post_success_solution_row(row))
    return pd.DataFrame(rows, columns=EVIDENCE_COLUMNS)


# --- Orquestación, validación y consultas -----------------------------------


def build_teacher_evidence(df: pd.DataFrame) -> pd.DataFrame:
    """Construye la capa de evidencias completa a partir de un DataFrame de

    eventos ya preparado (`prepare_events`). Reutiliza `diff_consecutive_attempts`
    y `find_post_success_retries` (fases 2 y 3) sin volver a parsear XML ni
    reconstruir intentos con un criterio distinto."""
    transitions = diff_consecutive_attempts(df)
    retries = find_post_success_retries(df)
    transition_evidence = build_transition_evidence(transitions)
    post_success_evidence = build_post_success_evidence(retries)
    # `pd.concat` con un lado vacío está pendiente de deprecación (avisa al
    # decidir dtypes con columnas vacías/todo-NA); con cualquiera de los dos
    # lados vacío el resultado es sencillamente el otro tal cual, sin
    # necesidad de concatenar.
    if transition_evidence.empty and post_success_evidence.empty:
        return pd.DataFrame(columns=EVIDENCE_COLUMNS)
    if transition_evidence.empty:
        return post_success_evidence[EVIDENCE_COLUMNS]
    if post_success_evidence.empty:
        return transition_evidence[EVIDENCE_COLUMNS]
    combined = pd.concat([transition_evidence, post_success_evidence], ignore_index=True)
    return combined[EVIDENCE_COLUMNS]


def validate_teacher_evidence(evidence_df: pd.DataFrame) -> list[str]:
    """Valida la estructura y el vocabulario de una tabla de evidencias.

    Devuelve una lista de problemas (vacía si no hay ninguno). No lanza
    excepciones por sí misma."""
    problems: list[str] = []

    missing_columns = [c for c in EVIDENCE_COLUMNS if c not in evidence_df.columns]
    if missing_columns:
        problems.append(f"faltan columnas: {missing_columns}")
        return problems

    seen_keys: set[tuple[Any, ...]] = set()
    for idx, row in evidence_df.iterrows():
        prefix = f"fila #{idx} ({row['student_id']}/{row['level_id']})"

        if row["evidence_type"] not in EVIDENCE_TYPES:
            problems.append(f"{prefix}: evidence_type inválido ({row['evidence_type']!r})")
        if row["evidence_status"] not in EVIDENCE_STATUSES:
            problems.append(f"{prefix}: evidence_status inválido o ausente ({row['evidence_status']!r})")

        for field in ("teacher_facing_text", "pedagogical_context"):
            value = row[field]
            if not value:
                continue
            lowered = value.lower()
            for term in FORBIDDEN_VOCABULARY:
                if term in lowered:
                    problems.append(f"{prefix}: campo '{field}' contiene vocabulario prohibido {term!r}")

        if not row["source_fields"]:
            problems.append(f"{prefix}: source_fields vacío (no se puede trazar el origen de la evidencia)")

        key = (
            row["student_id"], row["level_id"], row["from_attempt_idx"],
            row["to_attempt_idx"], row["evidence_type"],
        )
        if key in seen_keys:
            problems.append(f"{prefix}: evidencia duplicada para la clave {key!r}")
        seen_keys.add(key)

    return problems


def _deep_copy_evidence_df(evidence_df: pd.DataFrame) -> pd.DataFrame:
    """Copia profunda de una tabla de evidencias: las celdas con listas

    (`observed_facts`, `source_fields`, etc.) no deben compartir objeto con
    la tabla original, o una mutación tras la consulta corrompería la
    tabla original (o una consulta posterior)."""
    records = [copy.deepcopy(record) for record in evidence_df.to_dict("records")]
    return pd.DataFrame(records, columns=EVIDENCE_COLUMNS)


def get_student_evidence(student_id: str, evidence_df: pd.DataFrame) -> pd.DataFrame:
    """Evidencias de un alumno concreto (copia independiente, ver

    `_deep_copy_evidence_df`). Un `student_id` sin evidencias devuelve una
    tabla vacía, no un error: las trazas no vienen de un catálogo cerrado
    de alumnos."""
    filtered = evidence_df[evidence_df["student_id"] == student_id].reset_index(drop=True)
    return _deep_copy_evidence_df(filtered)


def get_level_evidence(student_id: str, level_id: str, evidence_df: pd.DataFrame) -> pd.DataFrame:
    """Evidencias de un alumno en un nivel concreto (copia independiente).

    Lanza `KeyError` con un mensaje claro si `level_id` no existe en el
    catálogo pedagógico (a diferencia de `student_id`, los niveles sí
    vienen de un catálogo cerrado y verificable: un `level_id` desconocido
    casi siempre es un error de quien llama, no una ausencia legítima de
    datos)."""
    try:
        get_level_metadata(level_id)
    except KeyError as exc:
        raise KeyError(
            f"level_id desconocido en el catálogo pedagógico: {level_id!r}"
        ) from exc
    mask = (evidence_df["student_id"] == student_id) & (evidence_df["level_id"] == level_id)
    filtered = evidence_df[mask].reset_index(drop=True)
    return _deep_copy_evidence_df(filtered)
