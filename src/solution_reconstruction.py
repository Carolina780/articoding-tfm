"""Reconstrucción de la solución evaluada en cada intento de Articoding.

Fase 1 del rediseño hacia preguntas docentes (ver auditoría previa): antes
de poder describir cómo cambia la solución de un alumno entre intentos, o
qué ocurre cuando repite un nivel ya superado, hace falta poder asociar,
de forma fiable, una única solución (o ninguna, si no existe) a cada
intento reconstruido. Este módulo hace SOLO eso. No compara intentos entre
sí, no calcula diffs, no compara con el solucionario docente y no
interpreta dificultad, comprensión ni intención del alumno.

Relación con el pipeline existente
-----------------------------------
Reutiliza sin modificar `LEVEL_TYPE`, `INIT`, `COMPLETED`, `assign_block`,
`build_sessions` y `assign_attempts_to_sessions` de `src.xapi_report`
(mismo criterio de qué es un nivel, mismas sesiones que ya usa el resto
del informe). NO reutiliza `build_attempts`: esa función colapsa cada
(alumno, nivel) con un `merge` por `attempt_idx` que asume una única
apertura (`initialized`) y un único cierre (`completed`) por intento, y
no distingue intentos huérfanos o duplicados de los normales (los ignora
o los fusiona en silencio). La reconstrucción de intentos "de producción"
(`build_attempts`, y por tanto todas las métricas e informes actuales) no
se toca en esta fase.

En su lugar, esta lógica recorre los eventos de cada (alumno, nivel) en
orden cronológico con una máquina de estados explícita, para poder
declarar honestamente los casos irregulares en vez de asimilarlos a un
intento normal.

`pairing_status`
-----------------
- `matched`: intento con `initialized` y `completed` bien emparejados, con
  una única solución elegible (o varias, pero sin ambigüedad real: ver
  `ambiguous`).
- `missing_solution`: `initialized`/`completed` bien emparejados, pero
  ningún evento `progressed` con código en la ventana del intento.
- `ambiguous`: `initialized`/`completed` bien emparejados, pero dos o más
  snapshots de código *distintos* comparten el timestamp más cercano al
  `completed` (empate real, no solo dos eventos duplicados con el mismo
  contenido). Se elige de forma determinista el último en orden de
  aparición, pero se señala la ambigüedad.
- `incomplete`: se abrió un `initialized` que nunca llegó a un
  `completed` (bien porque el alumno reabrió el nivel sin terminar el
  intento anterior, bien porque no hay más eventos después). Si había
  algún snapshot de código en la ventana, se conserva como referencia,
  pero `seconds_to_completed` es `None` (no hay `completed` con el que
  medir).
- `orphan_completed`: un `completed` sin ningún `initialized` que lo abra.
  No se le asocia el intento anterior (instrucción explícita de esta
  fase): no hay ventana temporal fiable para buscar candidatos, así que
  `solution_available` es siempre `False` para estos casos.
- `multiple_completed`: un `completed` adicional sobre un intento que ya
  se había cerrado con un `completed` previo, sin `initialized` de por
  medio. Los candidatos elegibles son los snapshots `progressed` con
  código que hayan llegado *después* del `completed` anterior y hasta
  este (si los hay).

`attempt_idx` es un contador continuo por (alumno, nivel) que aumenta en
cada fila emitida, en orden cronológico, incluidas las filas anómalas
(`orphan_completed`, `multiple_completed`). No está pensado para coincidir
numéricamente con el `attempt_idx` de `build_attempts`.

`session_idx` se asigna reutilizando `assign_attempts_to_sessions` sobre
las filas que sí tienen `t_inicio` (todas salvo `orphan_completed`, que no
tiene un evento de apertura del que partir). Las filas `orphan_completed`
quedan con `session_idx` vacío: es una limitación conocida, no un intento
de adivinar la sesión.

`solution_event_index` es la posición (0-index) del snapshot elegido
dentro de la lista de snapshots *elegibles* para ese intento (con
`timestamp` anterior o igual al `completed` correspondiente), ordenados
cronológicamente. Un snapshot posterior al `completed` correspondiente
nunca es elegible y no cuenta en este índice.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.blockly_parser import (
    BlocklyParseError,
    exact_solution_hash,
    parse_blockly_xml,
    structural_solution_hash,
    summarize_solution,
)
from src.xapi_report import (
    COMPLETED,
    INIT,
    LEVEL_TYPE,
    assign_attempts_to_sessions,
    assign_block,
    build_sessions,
)

# No existe una constante pública equivalente en src.xapi_report (el verbo
# "progressed" no se usa en ningún sitio del pipeline actual): se define
# aquí, local a este módulo, en vez de ampliar xapi_report.py.
PROGRESSED = "http://adlnet.gov/expapi/verbs/progressed"

PAIRING_STATUSES = (
    "matched",
    "incomplete",
    "orphan_completed",
    "multiple_completed",
    "missing_solution",
    "ambiguous",
)

OUTPUT_COLUMNS = [
    "student_id",
    "level_name",
    "block",
    "attempt_idx",
    "session_idx",
    "t_inicio",
    "t_fin",
    "success",
    "completed",
    "solution_timestamp",
    "solution_event_index",
    "seconds_to_completed",
    "solution_xml",
    "solution_available",
    "parse_ok",
    "pairing_status",
    "ambiguity_reason",
    # Columnas adicionales, más allá del mínimo pedido: no rompen ningún
    # contrato existente, y evitan tener que volver a parsear el XML en la
    # fase de validación.
    "num_candidates",
    "exact_solution_hash",
    "structural_solution_hash",
    "block_summary",
]


@dataclass
class _Candidate:
    timestamp: pd.Timestamp
    xml: str


@dataclass
class _OpenAttempt:
    t_inicio: pd.Timestamp
    candidates: list[_Candidate] = field(default_factory=list)
    closed_with_completed: bool = False
    last_completed_timestamp: pd.Timestamp | None = None
    candidates_since_last_completion: list[_Candidate] = field(default_factory=list)


def _extract_code(result: Any) -> str | None:
    if not isinstance(result, dict):
        return None
    extensions = result.get("extensions")
    if not isinstance(extensions, dict):
        return None
    code = extensions.get("code")
    return code if isinstance(code, str) else None


def _extract_success(result: Any) -> bool | None:
    if not isinstance(result, dict):
        return None
    value = result.get("success")
    return value if isinstance(value, bool) else None


def _select_solution(
    candidates: list[_Candidate], deadline: pd.Timestamp
) -> tuple[_Candidate | None, int | None, int, str, str | None]:
    """Elige el snapshot evaluado entre `candidates` con `timestamp <= deadline`.

    Devuelve (candidato_elegido_o_None, índice_0based_o_None,
    num_candidatos_elegibles, status_parcial, motivo_ambigüedad_o_None).
    `status_parcial` es `"matched"` o `"ambiguous"`; el llamador decide si
    se queda con ese estado o lo sustituye por `"missing_solution"` cuando
    no hay elegibles.
    """
    eligible = sorted(
        (c for c in candidates if c.timestamp <= deadline), key=lambda c: c.timestamp
    )
    if not eligible:
        return None, None, 0, "missing_solution", None

    max_ts = eligible[-1].timestamp
    tied = [c for c in eligible if c.timestamp == max_ts]
    distinct_xml = {c.xml for c in tied}
    if len(tied) > 1 and len(distinct_xml) > 1:
        chosen = tied[-1]
        reason = (
            f"{len(tied)} snapshots con contenido distinto comparten el timestamp "
            "más cercano al evento completed"
        )
        status = "ambiguous"
    else:
        chosen = eligible[-1]
        reason = None
        status = "matched"

    return chosen, eligible.index(chosen), len(eligible), status, reason


def _parse_and_enrich(xml_text: str) -> dict[str, Any]:
    try:
        parsed = parse_blockly_xml(xml_text)
    except BlocklyParseError:
        return {"parse_ok": False, "block_summary": None, "exact_hash": None, "structural_hash": None}
    return {
        "parse_ok": True,
        "block_summary": summarize_solution(parsed),
        "exact_hash": exact_solution_hash(parsed),
        "structural_hash": structural_solution_hash(parsed),
    }


def _finalize_row(
    *,
    student_id: str,
    level_name: str,
    attempt_idx: int,
    t_inicio: pd.Timestamp | None,
    t_fin: pd.Timestamp | None,
    success: bool | None,
    completed: bool,
    chosen: _Candidate | None,
    solution_event_index: int | None,
    num_candidates: int,
    pairing_status: str,
    ambiguity_reason: str | None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "student_id": student_id,
        "level_name": level_name,
        "block": assign_block(level_name),
        "attempt_idx": attempt_idx,
        "session_idx": pd.NA,
        "t_inicio": t_inicio,
        "t_fin": t_fin,
        "success": success,
        "completed": completed,
        "solution_timestamp": chosen.timestamp if chosen is not None else None,
        "solution_event_index": solution_event_index,
        "seconds_to_completed": None,
        "solution_xml": chosen.xml if chosen is not None else None,
        "solution_available": chosen is not None,
        "parse_ok": None,
        "pairing_status": pairing_status,
        "ambiguity_reason": ambiguity_reason,
        "num_candidates": num_candidates,
        "exact_solution_hash": None,
        "structural_solution_hash": None,
        "block_summary": None,
    }
    if chosen is not None and t_fin is not None:
        row["seconds_to_completed"] = (t_fin - chosen.timestamp).total_seconds()
    if chosen is not None:
        enrichment = _parse_and_enrich(chosen.xml)
        row["parse_ok"] = enrichment["parse_ok"]
        row["block_summary"] = enrichment["block_summary"]
        row["exact_solution_hash"] = enrichment["exact_hash"]
        row["structural_solution_hash"] = enrichment["structural_hash"]
    return row


def _reconstruct_for_level(student_id: str, level_name: str, events: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    attempt_idx = 0
    current: _OpenAttempt | None = None

    for _, event in events.iterrows():
        verb = event["verb_id"]
        ts = event["timestamp"]

        if verb == INIT:
            if current is not None and not current.closed_with_completed:
                # Se reabre el nivel sin haber llegado a `completed`: el
                # intento anterior se cierra como incompleto, con el
                # último snapshot visto (si lo hay) de referencia.
                attempt_idx += 1
                chosen = current.candidates[-1] if current.candidates else None
                rows.append(
                    _finalize_row(
                        student_id=student_id,
                        level_name=level_name,
                        attempt_idx=attempt_idx,
                        t_inicio=current.t_inicio,
                        t_fin=None,
                        success=None,
                        completed=False,
                        chosen=chosen,
                        solution_event_index=(len(current.candidates) - 1) if chosen else None,
                        num_candidates=len(current.candidates),
                        pairing_status="incomplete",
                        ambiguity_reason=None,
                    )
                )
            current = _OpenAttempt(t_inicio=ts)

        elif verb == PROGRESSED:
            code = _extract_code(event["result"])
            if code is not None and current is not None:
                candidate = _Candidate(timestamp=ts, xml=code)
                if current.closed_with_completed:
                    current.candidates_since_last_completion.append(candidate)
                else:
                    current.candidates.append(candidate)
            # Un `progressed` sin ningún `initialized` abierto no pertenece
            # a ningún intento reconstruible: se ignora (no genera fila).

        elif verb == COMPLETED:
            success = _extract_success(event["result"])
            if current is None:
                attempt_idx += 1
                rows.append(
                    _finalize_row(
                        student_id=student_id,
                        level_name=level_name,
                        attempt_idx=attempt_idx,
                        t_inicio=None,
                        t_fin=ts,
                        success=success,
                        completed=True,
                        chosen=None,
                        solution_event_index=None,
                        num_candidates=0,
                        pairing_status="orphan_completed",
                        ambiguity_reason=None,
                    )
                )
                continue

            if current.closed_with_completed:
                attempt_idx += 1
                deadline = ts
                pool = current.candidates_since_last_completion
                chosen, idx, n, _status, reason = _select_solution(pool, deadline)
                rows.append(
                    _finalize_row(
                        student_id=student_id,
                        level_name=level_name,
                        attempt_idx=attempt_idx,
                        t_inicio=current.last_completed_timestamp,
                        t_fin=ts,
                        success=success,
                        completed=True,
                        chosen=chosen,
                        solution_event_index=idx,
                        num_candidates=n,
                        pairing_status="multiple_completed",
                        ambiguity_reason=reason,
                    )
                )
                current.last_completed_timestamp = ts
                current.candidates_since_last_completion = []
                continue

            attempt_idx += 1
            chosen, idx, n, status, reason = _select_solution(current.candidates, ts)
            rows.append(
                _finalize_row(
                    student_id=student_id,
                    level_name=level_name,
                    attempt_idx=attempt_idx,
                    t_inicio=current.t_inicio,
                    t_fin=ts,
                    success=success,
                    completed=True,
                    chosen=chosen,
                    solution_event_index=idx,
                    num_candidates=n,
                    pairing_status=status,
                    ambiguity_reason=reason,
                )
            )
            current.closed_with_completed = True
            current.last_completed_timestamp = ts

    if current is not None and not current.closed_with_completed:
        attempt_idx += 1
        chosen = current.candidates[-1] if current.candidates else None
        rows.append(
            _finalize_row(
                student_id=student_id,
                level_name=level_name,
                attempt_idx=attempt_idx,
                t_inicio=current.t_inicio,
                t_fin=None,
                success=None,
                completed=False,
                chosen=chosen,
                solution_event_index=(len(current.candidates) - 1) if chosen else None,
                num_candidates=len(current.candidates),
                pairing_status="incomplete",
                ambiguity_reason=None,
            )
        )

    return rows


def _select_level_events(df: pd.DataFrame) -> pd.DataFrame:
    df_levels = df[df["object_type"] == LEVEL_TYPE].copy()
    if df_levels.empty:
        return df_levels
    df_levels["level_name"] = df_levels["object_id"].apply(
        lambda x: x.split("/")[-1] if isinstance(x, str) else None
    )
    df_levels = df_levels[~df_levels["level_name"].str.contains("editor_level", na=False)]
    return df_levels


def reconstruct_attempt_solutions(df: pd.DataFrame) -> pd.DataFrame:
    """Reconstruye, de forma independiente de `build_attempts`, una fila por

    intento (o evento anómalo) con la solución evaluada asociada.

    `df` debe venir ya de `prepare_events` (mismas columnas que usa el
    resto del pipeline: `student_id`, `timestamp`, `verb_id`,
    `object_type`, `object_id`, `result`). No modifica `df`.
    """
    df_levels = _select_level_events(df)
    if df_levels.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    rows: list[dict[str, Any]] = []
    for (student_id, level_name), group in df_levels.groupby(
        ["student_id", "level_name"], sort=False
    ):
        ordered = group.sort_values("timestamp", kind="mergesort")
        rows.extend(_reconstruct_for_level(student_id, level_name, ordered))

    result = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    return _attach_session_idx(result, df)


def _attach_session_idx(result: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Asigna `session_idx` reutilizando `build_sessions`/

    `assign_attempts_to_sessions` (sin tocarlas), sobre las filas que
    tienen `t_inicio`. Las filas sin `t_inicio` (`orphan_completed`) no
    tienen una sesión que se pueda derivar de forma fiable y quedan con
    `session_idx` vacío.
    """
    if result.empty:
        return result

    sessions = build_sessions(df)
    result = result.reset_index(drop=True)
    result["_row_id"] = result.index

    with_start = result[result["t_inicio"].notna()].copy()

    if not with_start.empty:
        # `assign_attempts_to_sessions` añade su propia columna
        # `session_idx`: se retira la nuestra (siempre vacía en este punto)
        # antes de llamarla para que no colisionen los nombres y pandas no
        # las renombre a `session_idx_x`/`session_idx_y`.
        with_start = with_start.drop(columns="session_idx")
        enriched = assign_attempts_to_sessions(with_start, sessions)
        enriched = enriched.set_index("_row_id")["session_idx"]
        result.loc[enriched.index, "session_idx"] = enriched

    result = result.drop(columns="_row_id")
    return result
