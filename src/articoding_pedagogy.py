"""Catálogo pedagógico mínimo de los 56 niveles de Articoding.

Este módulo NO analiza ni compara soluciones de alumnos. Su único propósito es
traducir un identificador técnico de nivel (tal y como aparece en las trazas
xAPI y en `assign_block` de `src/xapi_report.py`, p.ej. "conditionals_3") a
metadatos pedagógicos verificables: categoría, código documental del
solucionario, título, concepto principal y objetivo documentado, cuando la
Guía Docente o el índice del Solucionario de Articoding lo permiten.

Los datos viven en `data/reference/articoding_level_catalog.json` (dato puro).
Este módulo solo carga, valida y consulta ese catálogo; no contiene lógica
pedagógica adicional ni deduce información no presente en el JSON.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

CATALOG_PATH = Path(__file__).resolve().parent.parent / "data" / "reference" / "articoding_level_catalog.json"

REQUIRED_LEVEL_FIELDS = (
    "level_id",
    "document_code",
    "category_id",
    "category_name",
    "level_number",
    "title",
    "main_concept",
    "documented_objective",
    "special_block",
    "guide_page",
    "solution_manual_page",
    "source_status",
    "limitations",
)

VALID_SOURCE_STATUSES = {"verified", "partially_verified", "manual_review_required"}

EXPECTED_CATEGORY_COUNTS = {
    "tutorials": 7,
    "variables": 10,
    "types": 9,
    "basic_operators": 9,
    "loops": 9,
    "conditionals": 9,
    "procedures": 3,
}

_cached_catalog: list[dict[str, Any]] | None = None


def load_level_catalog(path: Path | str | None = None) -> list[dict[str, Any]]:
    """Carga el catálogo de niveles desde disco (con caché en memoria).

    Devuelve una copia profunda: modificar el resultado no afecta al catálogo
    cargado en memoria ni a llamadas posteriores.
    """
    global _cached_catalog
    if path is not None:
        return _load_from_disk(Path(path))
    if _cached_catalog is None:
        _cached_catalog = _load_from_disk(CATALOG_PATH)
    return copy.deepcopy(_cached_catalog)


def _load_from_disk(path: Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    levels = data["levels"]
    if not isinstance(levels, list):
        raise ValueError(f"El catálogo en {path} no contiene una lista de niveles válida.")
    return levels


def validate_level_catalog(levels: list[dict[str, Any]] | None = None) -> list[str]:
    """Valida la estructura del catálogo y devuelve una lista de problemas encontrados.

    Una lista vacía significa que el catálogo es válido. No lanza excepciones
    por sí misma: quien la use decide si un catálogo con problemas es
    aceptable o no.
    """
    if levels is None:
        levels = load_level_catalog()

    problems: list[str] = []

    seen_ids: set[str] = set()
    seen_codes: set[str] = set()
    category_counts: dict[str, int] = {}

    for idx, level in enumerate(levels):
        prefix = f"nivel #{idx}"
        missing = [field for field in REQUIRED_LEVEL_FIELDS if field not in level]
        if missing:
            problems.append(f"{prefix}: faltan campos {missing}")
            continue

        level_id = level["level_id"]
        prefix = f"nivel '{level_id}'"

        if level_id in seen_ids:
            problems.append(f"{prefix}: level_id duplicado")
        seen_ids.add(level_id)

        document_code = level["document_code"]
        if document_code in seen_codes:
            problems.append(f"{prefix}: document_code duplicado ({document_code})")
        seen_codes.add(document_code)

        if not level["category_id"]:
            problems.append(f"{prefix}: category_id vacío")
        if not level["category_name"]:
            problems.append(f"{prefix}: category_name vacío")
        if not level["title"]:
            problems.append(f"{prefix}: title vacío")
        if not isinstance(level["level_number"], int) or level["level_number"] <= 0:
            problems.append(f"{prefix}: level_number debe ser un entero positivo")

        for page_field in ("guide_page", "solution_manual_page"):
            value = level[page_field]
            if value is not None and (not isinstance(value, int) or value <= 0):
                problems.append(f"{prefix}: {page_field} debe ser null o un entero positivo (es {value!r})")

        if level["source_status"] not in VALID_SOURCE_STATUSES:
            problems.append(
                f"{prefix}: source_status inválido ({level['source_status']!r}), "
                f"debe ser uno de {sorted(VALID_SOURCE_STATUSES)}"
            )

        category_counts[level["category_id"]] = category_counts.get(level["category_id"], 0) + 1

    if len(levels) != 56:
        problems.append(f"se esperaban 56 niveles en total, hay {len(levels)}")

    for category_id, expected_count in EXPECTED_CATEGORY_COUNTS.items():
        actual_count = category_counts.get(category_id, 0)
        if actual_count != expected_count:
            problems.append(
                f"categoría '{category_id}': se esperaban {expected_count} niveles, hay {actual_count}"
            )

    return problems


def get_level_metadata(level_id: str) -> dict[str, Any]:
    """Devuelve una copia de los metadatos de un nivel por su level_id técnico.

    Lanza KeyError con un mensaje claro si el level_id no existe en el catálogo.
    """
    levels = load_level_catalog()
    for level in levels:
        if level["level_id"] == level_id:
            return copy.deepcopy(level)
    raise KeyError(f"level_id desconocido en el catálogo pedagógico: {level_id!r}")


def get_level_by_document_code(document_code: str) -> dict[str, Any]:
    """Devuelve una copia de los metadatos de un nivel por su código documental (p.ej. '6-3').

    Lanza KeyError con un mensaje claro si el código no existe en el catálogo.
    """
    levels = load_level_catalog()
    for level in levels:
        if level["document_code"] == document_code:
            return copy.deepcopy(level)
    raise KeyError(f"document_code desconocido en el catálogo pedagógico: {document_code!r}")


def list_levels_by_category(category_id: str) -> list[dict[str, Any]]:
    """Devuelve copias de los niveles de una categoría, ordenados por level_number.

    Devuelve una lista vacía si la categoría no existe o no tiene niveles
    (no lanza excepción: una categoría vacía es un resultado válido de una
    consulta, no un identificador desconocido).
    """
    levels = load_level_catalog()
    matches = [level for level in levels if level["category_id"] == category_id]
    matches.sort(key=lambda level: level["level_number"])
    return matches


def map_trace_level_to_document_code(level_id: str) -> str | None:
    """Traduce un level_id de las trazas (p.ej. 'conditionals_3') a su código documental ('6-3').

    Devuelve None si el nivel no está en el catálogo, en lugar de lanzar
    excepción: las trazas pueden referenciar identificadores no pedagógicos
    (pantallas de menú, tips, niveles de creación propia) que no deben hacer
    fallar una traducción best-effort.
    """
    levels = load_level_catalog()
    for level in levels:
        if level["level_id"] == level_id:
            return level["document_code"]
    return None
