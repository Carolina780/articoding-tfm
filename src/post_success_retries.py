"""Reintentos posteriores al primer éxito en un nivel de Articoding.

Fase 2 del rediseño hacia preguntas docentes (pregunta 5 de la auditoría:
"¿qué ocurre cuando un alumno repite un nivel ya superado?"). Este módulo
identifica, para cada (alumno, nivel), el primer intento con éxito y todos
los intentos posteriores a él, y describe lo que cambió entre uno y otro:
solución (vía los hashes de `blockly_parser`), estrellas, pasos y tiempo.
No calcula un diff de bloques, no compara con el solucionario, no mide
similitud entre alumnos y no toca informes, recomendaciones ni memoria.

Base pedagógica (Guía Docente de Articoding, ver
`referencias_articoding_local/GuiaDocenteArticoding_3.16.4.pdf`): el juego
permite rejugar niveles ya superados explícitamente para intentar
conseguir las tres estrellas que falten; el tiempo empleado NO forma parte
de la puntuación. Por eso este módulo:
- nunca interpreta un reintento como señal de dificultad;
- nunca afirma que el alumno repite "para mejorar las estrellas" (eso es
  una intención, no un hecho observable);
- limita sus resultados a hechos medibles (qué cambió, cuánto tiempo pasó,
  si fue en la misma sesión) y a un vocabulario que distingue el hecho
  observado de un patrón "compatible con" una explicación.

Relación con la fase 1
-----------------------
Reutiliza `reconstruct_attempt_solutions` (`src/solution_reconstruction.py`)
tal cual, sin reimplementar el pareo intento↔solución ni el parseo de
Blockly. Solo añade un segundo paso de LECTURA sobre su salida: localizar,
por (alumno, nivel), la primera fila con éxito y comparar cada fila
posterior contra ella. `src/solution_reconstruction.py` no se modifica.

Las estrellas y los pasos (`minimum_steps`/`special_block`/
`no_hanging_code`/`steps`) NO están en la salida de
`reconstruct_attempt_solutions` (esa fase no los necesitaba). Viven en la
extensión de xAPI del propio evento `completed`, en el `DataFrame` ya
preparado (`prepare_events`) que también usa `reconstruct_attempt_solutions`.
Este módulo vuelve a localizar esas extensiones por (alumno, nivel,
timestamp del `completed`) — el mismo `timestamp` que ya identifica esa
fila en la reconstrucción — en vez de pedirle a `solution_reconstruction.py`
que las exponga: así la fase 1 quedaba "terminada" tal y como se dejó, y la
fase 2 no depende de tocarla.

Qué cuenta como "intento" para esta secuencia
-----------------------------------------------
Solo las filas de `reconstruct_attempt_solutions` con `pairing_status` en
`{"matched", "missing_solution", "ambiguous", "incomplete"}`: todas tienen
un `initialized` propio que abrió ese intento. Se excluyen explícitamente:
- `orphan_completed` (ningún `initialized` que lo abra: no hay forma
  fiable de saber si fue un reintento real);
- `multiple_completed` (un `completed` adicional sobre un intento que ya
  se había cerrado, sin una reapertura real de por medio — instrucción
  explícita de esta fase: "no deben generar falsos reintentos si no
  existe una nueva apertura real").

`solution_change_status` — cuatro categorías, definidas por los hashes
------------------------------------------------------------------------
- `exactly_same`: mismo hash exacto (mismo tipo, campos, variables,
  literales y estructura; ignorando IDs de bloque y coordenadas).
- `same_structure_different_content`: mismo hash estructural pero hash
  exacto distinto (misma secuencia de tipos de bloque, pero cambian
  nombres de variable, literales o ambos).
- `different_structure`: hash estructural distinto.
- `comparison_unavailable`: no se puede calcular alguno de los dos lados
  (solución no disponible, o no se pudo parsear el XML).

Ninguna clasificación usa el `id` interno de un bloque como criterio.

`comparison_status` (estrellas) y `*_change` (por criterio)
--------------------------------------------------------------
`comparison_status` resume `stars_delta` en `"increase"` / `"same"` /
`"decrease"` / `"comparison_unavailable"` (cuando no hay estrellas en
alguno de los dos lados, típicamente porque el reintento falló). Cada uno
de los tres criterios de estrella tiene su propia columna de cambio
(`minimum_steps_change`, etc.) con valores `"gained"`, `"lost"`,
`"unchanged_true"`, `"unchanged_false"` o `"comparison_unavailable"`: más
preciso que un simple "cambió/no cambió", y sin calificar ningún cambio
como "mejor" solo por existir (instrucción explícita: "no califiques una
solución como mejor únicamente porque haya cambiado su estructura").
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.solution_reconstruction import reconstruct_attempt_solutions
from src.xapi_report import COMPLETED, LEVEL_TYPE

_ELIGIBLE_STATUSES = {"matched", "missing_solution", "ambiguous", "incomplete"}
_STAR_KEYS = ("minimum_steps", "special_block", "no_hanging_code")

OUTPUT_COLUMNS = [
    "student_id",
    "level_name",
    "block",
    "first_success_attempt_idx",
    "retry_attempt_idx",
    "retry_sequence_number",
    "first_success_timestamp",
    "retry_timestamp",
    "elapsed_seconds",
    "same_session",
    "retry_success",
    "first_success_solution_available",
    "retry_solution_available",
    "first_success_exact_hash",
    "retry_exact_hash",
    "first_success_structural_hash",
    "retry_structural_hash",
    "exact_solution_same",
    "structural_solution_same",
    "solution_change_status",
    "first_success_steps",
    "retry_steps",
    "steps_delta",
    "first_success_stars",
    "retry_stars",
    "stars_delta",
    "first_success_minimum_steps",
    "first_success_special_block",
    "first_success_no_hanging_code",
    "retry_minimum_steps",
    "retry_special_block",
    "retry_no_hanging_code",
    "minimum_steps_change",
    "special_block_change",
    "no_hanging_code_change",
    "comparison_status",
    "limitations",
]


def _completed_extensions_lookup(df: pd.DataFrame) -> dict[tuple[str, str, pd.Timestamp], dict[str, Any]]:
    """Mapa (alumno, nivel, timestamp del completed) -> extensions del evento.

    Mismo `timestamp` que ya usa `reconstruct_attempt_solutions` como
    `t_fin`, así que una fila de la reconstrucción y su evento `completed`
    original se pueden volver a enlazar sin ambigüedad.
    """
    level_events = df[(df["object_type"] == LEVEL_TYPE) & (df["verb_id"] == COMPLETED)]
    lookup: dict[tuple[str, str, pd.Timestamp], dict[str, Any]] = {}
    for _, row in level_events.iterrows():
        object_id = row["object_id"]
        level_name = object_id.split("/")[-1] if isinstance(object_id, str) else None
        if level_name is None:
            continue
        result = row["result"]
        extensions = result.get("extensions") if isinstance(result, dict) else None
        lookup[(row["student_id"], level_name, row["timestamp"])] = (
            extensions if isinstance(extensions, dict) else {}
        )
    return lookup


def _quality_for(
    lookup: dict[tuple[str, str, pd.Timestamp], dict[str, Any]],
    student_id: str,
    level_name: str,
    t_fin: pd.Timestamp | None,
) -> dict[str, Any]:
    """Estrellas/pasos del evento `completed` de una fila, o todo `None` si

    la fila no tiene `t_fin` (intento incompleto) o no hay extensiones de
    calidad registradas (típico de un intento fallido: ver auditoría de la
    fase 1 — `steps`/los tres criterios de estrella solo se han observado
    en completados con éxito en las trazas reales de este proyecto).
    """
    empty = {
        "steps": None, "stars": None,
        "minimum_steps": None, "special_block": None, "no_hanging_code": None,
    }
    if t_fin is None or pd.isna(t_fin):
        return empty
    extensions = lookup.get((student_id, level_name, t_fin))
    if extensions is None:
        return empty

    minimum_steps = extensions.get("minimum_steps")
    special_block = extensions.get("special_block")
    no_hanging_code = extensions.get("no_hanging_code")
    has_quality = any(key in extensions for key in _STAR_KEYS)

    steps_raw = extensions.get("steps")
    steps = int(steps_raw) if isinstance(steps_raw, (int, float)) else None
    stars = (
        int(bool(minimum_steps)) + int(bool(special_block)) + int(bool(no_hanging_code))
        if has_quality
        else None
    )
    return {
        "steps": steps, "stars": stars,
        "minimum_steps": minimum_steps if isinstance(minimum_steps, bool) else None,
        "special_block": special_block if isinstance(special_block, bool) else None,
        "no_hanging_code": no_hanging_code if isinstance(no_hanging_code, bool) else None,
    }


def _is_true(value: Any) -> bool:
    """`value is True` que también funciona con `numpy.bool_` (las celdas de

    un DataFrame de pandas devuelven `numpy.bool_`, no `bool`, en cuanto la
    columna no mezcla `None` en ese subconjunto de filas; `numpy.bool_(True)
    is True` es `False`, así que un `is True` literal falla de forma
    silenciosa ahí)."""
    return value is not None and bool(value)


def _classify_solution_change(
    fs_available: bool, retry_available: bool,
    fs_parse_ok: Any, retry_parse_ok: Any,
    fs_exact: str | None, retry_exact: str | None,
    fs_structural: str | None, retry_structural: str | None,
) -> str:
    if not (fs_available and retry_available and _is_true(fs_parse_ok) and _is_true(retry_parse_ok)):
        return "comparison_unavailable"
    if fs_exact == retry_exact:
        return "exactly_same"
    if fs_structural == retry_structural:
        return "same_structure_different_content"
    return "different_structure"


def _criterion_change(fs_value: bool | None, retry_value: bool | None) -> str:
    if fs_value is None or retry_value is None:
        return "comparison_unavailable"
    if fs_value and not retry_value:
        return "lost"
    if not fs_value and retry_value:
        return "gained"
    return "unchanged_true" if fs_value else "unchanged_false"


def _star_comparison_status(fs_stars: int | None, retry_stars: int | None) -> str:
    if fs_stars is None or retry_stars is None:
        return "comparison_unavailable"
    if retry_stars > fs_stars:
        return "increase"
    if retry_stars < fs_stars:
        return "decrease"
    return "same"


def _same_session(fs_session_idx: Any, retry_session_idx: Any) -> bool | None:
    if pd.isna(fs_session_idx) or pd.isna(retry_session_idx):
        return None
    return bool(fs_session_idx == retry_session_idx)


def find_post_success_retries(df: pd.DataFrame) -> pd.DataFrame:
    """Reconstruye los intentos (vía `reconstruct_attempt_solutions`) y

    devuelve una fila por cada intento posterior al primer éxito de cada
    (alumno, nivel). `df` debe venir de `prepare_events` (mismo formato
    que usa el resto del pipeline). Un (alumno, nivel) sin ningún éxito
    entre sus intentos elegibles no aparece en el resultado: no hay
    "primer éxito" del que partir.
    """
    solutions = reconstruct_attempt_solutions(df)
    if solutions.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    quality_lookup = _completed_extensions_lookup(df)

    eligible = solutions[solutions["pairing_status"].isin(_ELIGIBLE_STATUSES)].copy()
    rows: list[dict[str, Any]] = []

    for (student_id, level_name), group in eligible.groupby(["student_id", "level_name"], sort=False):
        ordered = group.sort_values("attempt_idx", kind="mergesort")
        successes = ordered[ordered["success"] == True]  # noqa: E712 (columna con None mezclado)
        if successes.empty:
            continue
        first_success = successes.iloc[0]
        retries = ordered[ordered["attempt_idx"] > first_success["attempt_idx"]]
        if retries.empty:
            continue

        fs_quality = _quality_for(quality_lookup, student_id, level_name, first_success["t_fin"])

        for sequence_number, (_, retry) in enumerate(retries.iterrows(), start=1):
            rows.append(
                _build_row(
                    student_id=student_id,
                    level_name=level_name,
                    block=first_success["block"],
                    first_success=first_success,
                    retry=retry,
                    sequence_number=sequence_number,
                    fs_quality=fs_quality,
                    retry_quality=_quality_for(quality_lookup, student_id, level_name, retry["t_fin"]),
                )
            )

    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


def _build_row(
    *,
    student_id: str,
    level_name: str,
    block: str,
    first_success: pd.Series,
    retry: pd.Series,
    sequence_number: int,
    fs_quality: dict[str, Any],
    retry_quality: dict[str, Any],
) -> dict[str, Any]:
    limitations: list[str] = []

    retry_timestamp = retry["t_fin"]
    if pd.isna(retry_timestamp):
        retry_timestamp = retry["t_inicio"]
        limitations.append(
            "reintento incompleto: no hay evento completed, se usa el inicio del intento "
            "como referencia temporal"
        )

    first_success_timestamp = first_success["t_fin"]
    elapsed_seconds = None
    if pd.notna(first_success_timestamp) and pd.notna(retry_timestamp):
        elapsed_seconds = (retry_timestamp - first_success_timestamp).total_seconds()

    same_session = _same_session(first_success["session_idx"], retry["session_idx"])
    if same_session is None:
        limitations.append("sesión no disponible para el primer éxito o el reintento")

    if not first_success["solution_available"]:
        limitations.append("solución del primer éxito no disponible")
    elif not _is_true(first_success["parse_ok"]):
        limitations.append("solución del primer éxito no se pudo interpretar (XML no comparable)")
    if not retry["solution_available"]:
        limitations.append("solución del reintento no disponible")
    elif not _is_true(retry["parse_ok"]):
        limitations.append("solución del reintento no se pudo interpretar (XML no comparable)")

    retry_success = retry["success"]
    if not _is_true(retry_success):
        limitations.append(
            "el reintento no tiene éxito registrado: no se comparan pasos ni estrellas de forma "
            "significativa (siguen mostrándose si la traza los trajera, pero no se esperan)"
        )

    solution_change_status = _classify_solution_change(
        fs_available=bool(first_success["solution_available"]),
        retry_available=bool(retry["solution_available"]),
        fs_parse_ok=first_success["parse_ok"],
        retry_parse_ok=retry["parse_ok"],
        fs_exact=first_success["exact_solution_hash"],
        retry_exact=retry["exact_solution_hash"],
        fs_structural=first_success["structural_solution_hash"],
        retry_structural=retry["structural_solution_hash"],
    )
    exact_solution_same = (
        first_success["exact_solution_hash"] == retry["exact_solution_hash"]
        if first_success["exact_solution_hash"] is not None and retry["exact_solution_hash"] is not None
        else None
    )
    structural_solution_same = (
        first_success["structural_solution_hash"] == retry["structural_solution_hash"]
        if first_success["structural_solution_hash"] is not None
        and retry["structural_solution_hash"] is not None
        else None
    )

    fs_steps, retry_steps = fs_quality["steps"], retry_quality["steps"]
    steps_delta = retry_steps - fs_steps if fs_steps is not None and retry_steps is not None else None

    fs_stars, retry_stars = fs_quality["stars"], retry_quality["stars"]
    stars_delta = retry_stars - fs_stars if fs_stars is not None and retry_stars is not None else None
    comparison_status = _star_comparison_status(fs_stars, retry_stars)

    minimum_steps_change = _criterion_change(fs_quality["minimum_steps"], retry_quality["minimum_steps"])
    special_block_change = _criterion_change(fs_quality["special_block"], retry_quality["special_block"])
    no_hanging_code_change = _criterion_change(
        fs_quality["no_hanging_code"], retry_quality["no_hanging_code"]
    )

    return {
        "student_id": student_id,
        "level_name": level_name,
        "block": block,
        "first_success_attempt_idx": first_success["attempt_idx"],
        "retry_attempt_idx": retry["attempt_idx"],
        "retry_sequence_number": sequence_number,
        "first_success_timestamp": first_success_timestamp,
        "retry_timestamp": retry_timestamp,
        "elapsed_seconds": elapsed_seconds,
        "same_session": same_session,
        "retry_success": retry_success,
        "first_success_solution_available": bool(first_success["solution_available"]),
        "retry_solution_available": bool(retry["solution_available"]),
        "first_success_exact_hash": first_success["exact_solution_hash"],
        "retry_exact_hash": retry["exact_solution_hash"],
        "first_success_structural_hash": first_success["structural_solution_hash"],
        "retry_structural_hash": retry["structural_solution_hash"],
        "exact_solution_same": exact_solution_same,
        "structural_solution_same": structural_solution_same,
        "solution_change_status": solution_change_status,
        "first_success_steps": fs_steps,
        "retry_steps": retry_steps,
        "steps_delta": steps_delta,
        "first_success_stars": fs_stars,
        "retry_stars": retry_stars,
        "stars_delta": stars_delta,
        "first_success_minimum_steps": fs_quality["minimum_steps"],
        "first_success_special_block": fs_quality["special_block"],
        "first_success_no_hanging_code": fs_quality["no_hanging_code"],
        "retry_minimum_steps": retry_quality["minimum_steps"],
        "retry_special_block": retry_quality["special_block"],
        "retry_no_hanging_code": retry_quality["no_hanging_code"],
        "minimum_steps_change": minimum_steps_change,
        "special_block_change": special_block_change,
        "no_hanging_code_change": no_hanging_code_change,
        "comparison_status": comparison_status,
        "limitations": "; ".join(limitations),
    }
