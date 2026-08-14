"""Normaliza exportaciones SIMVA (array JSON o JSON Lines) a JSON Lines canónico.

Preprocesador **reproducible y separado del pipeline de producción**. No
modifica `src/xapi_report.py` (`load_xapi_jsonl`, `prepare_events`,
`validate_xapi_dataframe`), ni ningún módulo de reconstrucción, evidencias
o recomendaciones: solo los IMPORTA, sin tocarlos, para validar que la
salida que genera es compatible con el cargador real.

Motivo (investigación previa, fase 10): `data/raw/traces.json` ya está en
JSON Lines con `actor.account.name` desde el primer commit del proyecto —
ese es el formato de diseño esperado por `load_xapi_jsonl`. Las
exportaciones SIMVA en bruto (`data/raw/additional_traces/*.json`) llegan
como un array JSON con `actor.account.username` en su lugar. Este script
hace exactamente esa traducción, nunca más.

Garantías:
- Nunca sobrescribe el archivo de entrada.
- Nunca toca `data/raw/traces.json`.
- Nunca sobrescribe una salida ya existente sin `--overwrite`.
- Nunca inventa `id`/`stored`/`authority`/`version`: si no estaban en la
  entrada, no están en la salida.
- Nunca elimina `actor.account.username` ni construye un mapa de
  correspondencia alumno-identidad separado.
- Nunca decide por adivinanza: si `actor.account.username` y `actor.name`
  no coinciden, o falta alguno de los dos y no hay `actor.account.name`
  previo, aborta ese archivo completo con un error claro.

Uso:
    python scripts/normalize_simva_export.py data/raw/additional_traces/*.json --out data/raw/normalized/
    python scripts/normalize_simva_export.py archivo.json --out data/raw/normalized/ --overwrite
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.xapi_report import (  # noqa: E402
    REQUIRED_XAPI_COLUMNS,
    load_xapi_jsonl,
    prepare_events,
)

SCHEMA_VERSION = "normalize_simva_export/1.0.0"

# Actividades observadas en las trazas SIMVA que no son niveles del
# catálogo pedagógico de Articoding (56 niveles en
# data/reference/articoding_level_catalog.json): "editor_level" es el modo
# de creación de niveles propios, "level_created_1" es un nivel creado por
# un alumno. Se REGISTRAN (frecuencia en el manifest), nunca se eliminan ni
# se filtran aquí — ese es un criterio de las funciones que consultan el
# catálogo (`src/articoding_pedagogy.py`), no de este preprocesador.
NON_CATALOG_ACTIVITY_IDS = {"editor_level", "level_created_1"}

_CHUNK_SIZE = 65536


class NormalizationError(Exception):
    """Error irrecuperable al normalizar un archivo: aborta ESE archivo por completo."""


class FormatDetectionError(NormalizationError):
    pass


class MissingIdentifierError(NormalizationError):
    pass


class ActorMismatchError(NormalizationError):
    pass


# --- Detección de formato y lectura incremental --------------------------


def detect_format(path: Path) -> str:
    """"json_array" o "jsonl", según el primer carácter no blanco del archivo.

    Solo lee un fragmento inicial (no todo el archivo)."""
    with open(path, "r", encoding="utf-8") as f:
        chunk = f.read(4096)
    stripped = chunk.lstrip()
    if not stripped:
        raise FormatDetectionError(f"{path.name}: archivo vacío, no se puede detectar el formato")
    first_char = stripped[0]
    if first_char == "[":
        return "json_array"
    if first_char == "{":
        return "jsonl"
    raise FormatDetectionError(
        f"{path.name}: no empieza por '[' ni '{{' (primer carácter no blanco: {first_char!r})"
    )


def _iter_json_array_elements(fileobj, chunk_size: int = _CHUNK_SIZE) -> Iterator[Any]:
    """Recorre un array JSON de nivel superior sin cargar el archivo completo.

    Lee en bloques, ampliando el búfer solo lo necesario para completar un
    elemento a la vez (`json.JSONDecoder.raw_decode`), y lo descarta en
    cuanto ese elemento se ha entregado: la memoria pico depende del
    tamaño del statement más grande, no del archivo entero.
    """
    decoder = json.JSONDecoder()
    buffer = ""
    idx = 0
    started = False

    while True:
        if not started:
            bracket_pos = buffer.find("[")
            if bracket_pos == -1:
                chunk = fileobj.read(chunk_size)
                if not chunk:
                    raise FormatDetectionError("no se encontró '[' inicial en el archivo")
                buffer += chunk
                continue
            idx = bracket_pos + 1
            started = True

        while idx < len(buffer) and buffer[idx] in " \t\r\n,":
            idx += 1

        if idx >= len(buffer):
            chunk = fileobj.read(chunk_size)
            if not chunk:
                raise NormalizationError("fin de archivo inesperado dentro del array JSON (¿falta ']'?)")
            buffer += chunk
            continue

        if buffer[idx] == "]":
            return

        try:
            obj, end_idx = decoder.raw_decode(buffer, idx)
        except json.JSONDecodeError:
            chunk = fileobj.read(chunk_size)
            if not chunk:
                raise NormalizationError(
                    "JSON malformado dentro del array (no se pudo completar el último elemento)"
                ) from None
            buffer += chunk
            continue

        yield obj
        idx = end_idx
        if idx > chunk_size:
            buffer = buffer[idx:]
            idx = 0


def _iter_jsonl_elements(fileobj) -> Iterator[Any]:
    for line_number, line in enumerate(fileobj, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            yield json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise NormalizationError(f"línea {line_number}: JSON inválido ({exc})") from exc


def iter_statements(path: Path, detected_format: str) -> Iterator[Any]:
    with open(path, "r", encoding="utf-8") as fileobj:
        if detected_format == "json_array":
            yield from _iter_json_array_elements(fileobj)
        else:
            yield from _iter_jsonl_elements(fileobj)


# --- Normalización del actor ---------------------------------------------


@dataclass
class ActorNormalizationResult:
    statement: dict
    outcome: str  # "already_present" | "normalized_from_username"


def normalize_actor(statement: Any, *, index: int) -> ActorNormalizationResult:
    """Aplica la regla de normalización de `actor.account.name` a UN statement.

    1. Si `actor.account.name` ya existe y no está vacío: se conserva tal cual.
    2. Si falta: exige `actor.account.username` == `actor.name` (ambos
       presentes) y copia ese valor a `actor.account.name`. Nunca elimina
       `username`.
    3. Si no coinciden, o falta alguno de los dos: aborta (nunca adivina).
    """
    if not isinstance(statement, dict):
        raise MissingIdentifierError(f"elemento #{index}: no es un objeto JSON")

    actor = statement.get("actor")
    if not isinstance(actor, dict):
        raise MissingIdentifierError(f"elemento #{index}: falta 'actor' o no es un objeto")

    account = actor.get("account")
    account = account if isinstance(account, dict) else None

    existing_name = account.get("name") if account else None
    if existing_name:
        return ActorNormalizationResult(statement=statement, outcome="already_present")

    username = account.get("username") if account else None
    actor_name = actor.get("name")

    if not username or not actor_name:
        raise MissingIdentifierError(
            f"elemento #{index}: no hay actor.account.name, y falta "
            f"actor.account.username ({username!r}) o actor.name ({actor_name!r}) "
            "para poder aplicar el fallback determinista"
        )
    if username != actor_name:
        raise ActorMismatchError(
            f"elemento #{index}: actor.account.username={username!r} no coincide "
            f"con actor.name={actor_name!r}; no se adivina, se aborta el archivo"
        )

    new_account = dict(account)
    new_account["name"] = username  # se conserva 'username': no se elimina nada
    new_actor = dict(actor)
    new_actor["account"] = new_account
    new_statement = dict(statement)
    new_statement["actor"] = new_actor
    return ActorNormalizationResult(statement=new_statement, outcome="normalized_from_username")


# --- Duplicados y actividades fuera de catálogo ---------------------------


def _canonical_digest(statement: dict) -> str:
    canonical = json.dumps(statement, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _non_catalog_activity_id(statement: dict) -> str | None:
    obj = statement.get("object")
    if not isinstance(obj, dict):
        return None
    object_id = obj.get("id")
    if not isinstance(object_id, str):
        return None
    last_segment = object_id.rstrip("/").split("/")[-1]
    return last_segment if last_segment in NON_CATALOG_ACTIVITY_IDS else None


# --- Validación con el cargador real (post-escritura) ---------------------


def validate_output(output_path: Path, expected_student_ids: set[str]) -> dict[str, Any]:
    """Ejecuta el cargador y `prepare_events` REALES sobre la salida escrita.

    No se reimplementa ninguna comprobación de `validate_xapi_dataframe`:
    `load_xapi_jsonl` ya la ejecuta internamente, tal cual está en
    producción.
    """
    validation: dict[str, Any] = {"passed": False, "checks": {}, "error": None}
    try:
        n_lines = 0
        columns_seen: set[str] = set()
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                obj = json.loads(stripped)
                if isinstance(obj, dict):
                    columns_seen.update(obj.keys())
                n_lines += 1
        validation["checks"]["each_line_is_independent_json"] = True
        validation["checks"]["required_xapi_columns_present"] = REQUIRED_XAPI_COLUMNS.issubset(columns_seen)

        df_raw = load_xapi_jsonl(str(output_path))
        validation["checks"]["load_xapi_jsonl_ok"] = True

        df_prepared = prepare_events(df_raw)
        validation["checks"]["prepare_events_ok"] = True

        prepared_students = {str(s) for s in df_prepared["student_id"].unique()}
        expected = {str(s) for s in expected_student_ids}
        validation["checks"]["no_students_lost"] = prepared_students == expected
        validation["checks"]["no_statements_lost_for_missing_identifier"] = (
            len(df_prepared) == len(df_raw) == n_lines
        )

        validation["n_lines"] = n_lines
        validation["n_statements_raw"] = int(len(df_raw))
        validation["n_statements_after_prepare_events"] = int(len(df_prepared))
        validation["n_students_after_prepare_events"] = len(prepared_students)
        validation["passed"] = all(validation["checks"].values())
    except Exception as exc:  # noqa: BLE001 - se registra en el manifest, no se relanza
        validation["error"] = f"{type(exc).__name__}: {exc}"
        validation["passed"] = False
    return validation


# --- Procesamiento de un archivo ------------------------------------------


@dataclass
class FileNormalizationOutcome:
    status: str  # "success" | "failed"
    input_path: Path
    output_path: Path | None
    manifest_path: Path
    manifest: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


def _new_manifest(input_path: Path, output_path: Path) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "input_file": str(input_path),
        "output_file": output_path.name,
        "detected_format": None,
        "statements_read": 0,
        "statements_written": 0,
        "unique_students": 0,
        "rows_with_original_account_name": 0,
        "rows_normalized_from_username": 0,
        "contradictions_detected": 0,
        "exact_duplicates": 0,
        "non_catalog_activities": {},
        "validation": None,
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "failed",
        "error": None,
    }


def normalize_file(input_path: Path, out_dir: Path, *, overwrite: bool) -> FileNormalizationOutcome:
    stem = input_path.stem  # "traces_2022" de "traces_2022.json"
    output_path = out_dir / f"{stem}.normalized.jsonl"
    manifest_path = out_dir / f"{stem}.normalized.manifest.json"

    if not overwrite and (output_path.exists() or manifest_path.exists()):
        error = (
            f"ya existe una salida para {input_path.name} "
            f"({output_path.name} o {manifest_path.name}); usa --overwrite para sobrescribirla"
        )
        return FileNormalizationOutcome(
            status="failed", input_path=input_path, output_path=None,
            manifest_path=manifest_path, manifest={}, error=error,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = out_dir / f".{stem}.normalized.jsonl.tmp{os.getpid()}"
    manifest = _new_manifest(input_path, output_path)

    seen_digests: set[str] = set()
    seen_student_ids: set[str] = set()
    non_catalog_counts: dict[str, int] = {}

    try:
        detected_format = detect_format(input_path)
        manifest["detected_format"] = detected_format

        with open(tmp_path, "w", encoding="utf-8") as fout:
            for index, statement in enumerate(iter_statements(input_path, detected_format)):
                manifest["statements_read"] += 1

                # Duplicados sobre el statement TAL CUAL llega (antes de
                # normalizar el actor): cuenta duplicados reales del
                # origen, no artefactos de esta normalización.
                digest = _canonical_digest(statement)
                if digest in seen_digests:
                    manifest["exact_duplicates"] += 1
                else:
                    seen_digests.add(digest)

                try:
                    result = normalize_actor(statement, index=index)
                except ActorMismatchError as exc:
                    manifest["contradictions_detected"] += 1
                    raise
                # MissingIdentifierError se deja propagar tal cual: no es
                # una "contradicción" (dato distinto), es ausencia de dato.

                if result.outcome == "already_present":
                    manifest["rows_with_original_account_name"] += 1
                else:
                    manifest["rows_normalized_from_username"] += 1

                student_id = result.statement["actor"]["account"]["name"]
                seen_student_ids.add(student_id)

                activity = _non_catalog_activity_id(result.statement)
                if activity:
                    non_catalog_counts[activity] = non_catalog_counts.get(activity, 0) + 1

                fout.write(json.dumps(result.statement, ensure_ascii=False) + "\n")
                manifest["statements_written"] += 1

        if output_path.exists():
            output_path.unlink()  # solo se llega aquí si overwrite=True (o no existía)
        tmp_path.rename(output_path)

    except Exception as exc:  # noqa: BLE001 - se documenta en el manifest y se relanza el mensaje
        if tmp_path.exists():
            tmp_path.unlink()
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        manifest["non_catalog_activities"] = non_catalog_counts
        manifest["unique_students"] = len(seen_student_ids)
        _write_manifest(manifest_path, manifest, overwrite=overwrite)
        return FileNormalizationOutcome(
            status="failed", input_path=input_path, output_path=None,
            manifest_path=manifest_path, manifest=manifest, error=manifest["error"],
        )

    manifest["unique_students"] = len(seen_student_ids)
    manifest["non_catalog_activities"] = non_catalog_counts

    validation = validate_output(output_path, expected_student_ids=seen_student_ids)
    manifest["validation"] = validation
    manifest["status"] = "success" if validation["passed"] else "failed"
    if not validation["passed"]:
        manifest["error"] = (
            "la salida se escribió pero no superó la validación con el cargador real: "
            f"{validation.get('error') or validation['checks']}"
        )

    _write_manifest(manifest_path, manifest, overwrite=overwrite)

    return FileNormalizationOutcome(
        status=manifest["status"], input_path=input_path, output_path=output_path,
        manifest_path=manifest_path, manifest=manifest, error=manifest.get("error"),
    )


def _write_manifest(path: Path, manifest: dict[str, Any], *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise NormalizationError(f"el manifest {path} ya existe y --overwrite no fue indicado")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


# --- CLI --------------------------------------------------------------


def _print_outcome(outcome: FileNormalizationOutcome) -> None:
    name = outcome.input_path.name
    if outcome.status == "success":
        m = outcome.manifest
        print(
            f"[OK] {name} -> {outcome.output_path.name}: "
            f"{m['statements_read']} leídos, {m['statements_written']} escritos, "
            f"{m['unique_students']} alumnos, {m['rows_normalized_from_username']} normalizados "
            f"desde username, {m['exact_duplicates']} duplicados exactos, "
            f"validación={'OK' if m['validation'] and m['validation']['passed'] else 'FALLO'}"
        )
    else:
        print(f"[ERROR] {name}: {outcome.error}", file=sys.stderr)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Normaliza exportaciones SIMVA (array JSON o JSON Lines) a JSON Lines "
            "canónico con actor.account.name, compatible con el cargador xAPI existente. "
            "No modifica el pipeline de producción ni los archivos de entrada."
        )
    )
    parser.add_argument("files", nargs="+", help="Uno o más archivos de entrada (array JSON o JSON Lines).")
    parser.add_argument("--out", required=True, help="Carpeta de salida (se crea si no existe).")
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Permite sobrescribir una salida (.jsonl y/o .manifest.json) ya existente.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    out_dir = Path(args.out)

    any_failed = False
    for file_arg in args.files:
        input_path = Path(file_arg)
        if not input_path.exists():
            print(f"[ERROR] {file_arg}: no existe", file=sys.stderr)
            any_failed = True
            continue
        outcome = normalize_file(input_path, out_dir, overwrite=args.overwrite)
        _print_outcome(outcome)
        if outcome.status != "success":
            any_failed = True

    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
