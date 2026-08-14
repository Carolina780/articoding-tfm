"""Tests del catálogo pedagógico mínimo de Articoding (fase 4, alcance reducido).

La mayoría de estos tests validan la ESTRUCTURA del catálogo estático
(`data/reference/articoding_level_catalog.json`) y no dependen de
`data/raw/traces.json`. Solo un test (cobertura frente a las trazas reales)
usa ese fichero, y se omite automáticamente si no está disponible (es un
fichero local excluido de git), siguiendo el mismo patrón que
`tests/test_recommendation_benchmark.py`.

No se prueba aquí ninguna comparación entre soluciones de alumnos y el
solucionario, ninguna clasificación de soluciones como correctas/incorrectas/
óptimas, ni ninguna recomendación docente: ese trabajo queda fuera de esta
fase.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from src.articoding_pedagogy import (
    EXPECTED_CATEGORY_COUNTS,
    get_level_by_document_code,
    get_level_metadata,
    list_levels_by_category,
    load_level_catalog,
    map_trace_level_to_document_code,
    validate_level_catalog,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
TRACES_PATH = REPO_ROOT / "data" / "raw" / "traces.json"

FORBIDDEN_VOCABULARY = [
    "correcta",
    "incorrecta",
    "óptima",
    "optima",
    "comprendió",
    "comprendio",
    "dominó",
    "domino",
    "error del alumno",
]


# --- 1. Hay exactamente 56 niveles ---------------------------------------


def test_catalog_has_exactly_56_levels():
    levels = load_level_catalog()
    assert len(levels) == 56


# --- 2. La distribución es 7, 10, 9, 9, 9, 9 y 3 --------------------------


def test_category_distribution_matches_expected_counts():
    levels = load_level_catalog()
    assert EXPECTED_CATEGORY_COUNTS == {
        "tutorials": 7,
        "variables": 10,
        "types": 9,
        "basic_operators": 9,
        "loops": 9,
        "conditionals": 9,
        "procedures": 3,
    }
    counts: dict[str, int] = {}
    for level in levels:
        counts[level["category_id"]] = counts.get(level["category_id"], 0) + 1
    assert counts == EXPECTED_CATEGORY_COUNTS


# --- 3. No hay IDs duplicados ----------------------------------------------


def test_no_duplicate_level_ids():
    levels = load_level_catalog()
    ids = [level["level_id"] for level in levels]
    assert len(ids) == len(set(ids))


# --- 4. No hay códigos documentales duplicados -----------------------------


def test_no_duplicate_document_codes():
    levels = load_level_catalog()
    codes = [level["document_code"] for level in levels]
    assert len(codes) == len(set(codes))


# --- 5. Todos los niveles tienen categoría, número y título -----------------


def test_all_levels_have_category_number_and_title():
    levels = load_level_catalog()
    for level in levels:
        assert level["category_id"], level["level_id"]
        assert level["category_name"], level["level_id"]
        assert isinstance(level["level_number"], int) and level["level_number"] > 0, level["level_id"]
        assert level["title"], level["level_id"]


# --- 6. tutorials_1 corresponde a 1-1 ---------------------------------------


def test_tutorials_1_maps_to_document_code_1_1():
    level = get_level_metadata("tutorials_1")
    assert level["document_code"] == "1-1"
    assert map_trace_level_to_document_code("tutorials_1") == "1-1"


# --- 7. El último nivel de cada categoría tiene la correspondencia correcta -


@pytest.mark.parametrize(
    "level_id,expected_document_code",
    [
        ("tutorials_7", "1-7"),
        ("variables_10", "2-10"),
        ("types_9", "3-9"),
        ("basic_operators_9", "4-9"),
        ("loops_9", "5-9"),
        ("conditionals_9", "6-9"),
        ("procedures_3", "7-3"),
    ],
)
def test_last_level_of_each_category_has_correct_document_code(level_id, expected_document_code):
    level = get_level_metadata(level_id)
    assert level["document_code"] == expected_document_code
    levels_in_category = list_levels_by_category(level["category_id"])
    assert levels_in_category[-1]["level_id"] == level_id


# --- 8. Las consultas por ID y código funcionan -----------------------------


def test_get_level_metadata_and_get_level_by_document_code_work():
    by_id = get_level_metadata("conditionals_3")
    by_code = get_level_by_document_code("6-3")
    assert by_id == by_code
    assert by_id["level_id"] == "conditionals_3"
    assert by_id["document_code"] == "6-3"
    assert by_id["category_name"] == "Condicionales"


def test_list_levels_by_category_returns_all_levels_sorted():
    levels = list_levels_by_category("loops")
    assert len(levels) == 9
    assert [level["level_number"] for level in levels] == list(range(1, 10))
    assert all(level["category_id"] == "loops" for level in levels)


# --- 9. Los IDs inexistentes producen un error claro ------------------------


def test_unknown_level_id_raises_clear_error():
    with pytest.raises(KeyError, match="no_existe_este_nivel"):
        get_level_metadata("no_existe_este_nivel")


def test_unknown_document_code_raises_clear_error():
    with pytest.raises(KeyError, match=re.escape("99-99")):
        get_level_by_document_code("99-99")


def test_unknown_trace_level_maps_to_none_not_exception():
    # Las trazas pueden referenciar pantallas de menú, tips o niveles del modo
    # creación que no son niveles pedagógicos del catálogo: una traducción
    # best-effort debe devolver None, no fallar.
    assert map_trace_level_to_document_code("tip_0_bienvenido") is None
    assert map_trace_level_to_document_code("editor_level_abc123") is None


def test_list_levels_by_category_unknown_category_returns_empty_list():
    assert list_levels_by_category("no_existe_esta_categoria") == []


# --- 10. Todos los niveles presentes en las trazas actuales aparecen en el catálogo


_skip_without_real_traces = pytest.mark.skipif(
    not TRACES_PATH.exists(),
    reason=(
        "data/raw/traces.json no esta disponible en este entorno (fichero local, "
        "excluido de git): omite la comprobacion de cobertura frente a trazas reales."
    ),
)


@_skip_without_real_traces
def test_all_trace_levels_are_present_in_catalog():
    import app
    from src.xapi_report import LEVEL_TYPE, assign_block, prepare_events

    df_raw = app.load_xapi_jsonl(str(TRACES_PATH))
    df = prepare_events(df_raw)
    df_levels = df[df["object_type"] == LEVEL_TYPE].copy()
    df_levels["level_name"] = df_levels["object_id"].apply(
        lambda x: x.split("/")[-1] if isinstance(x, str) else None
    )
    df_levels = df_levels[~df_levels["level_name"].astype(str).str.contains("editor_level", na=False)]
    trace_level_names = set(df_levels["level_name"].dropna().unique().tolist())

    catalog_level_ids = {level["level_id"] for level in load_level_catalog()}

    pedagogical_trace_levels = {
        name for name in trace_level_names if assign_block(name) != "Otro"
    }
    missing = pedagogical_trace_levels - catalog_level_ids
    assert not missing, f"Niveles presentes en las trazas pero ausentes del catálogo: {sorted(missing)}"


# --- 11. Las páginas, cuando existen, son positivas -------------------------


def test_pages_are_positive_when_present():
    levels = load_level_catalog()
    for level in levels:
        for page_field in ("guide_page", "solution_manual_page"):
            value = level[page_field]
            assert value is None or (isinstance(value, int) and value > 0), (
                f"{level['level_id']}.{page_field} = {value!r}"
            )


# --- 12. Los datos desconocidos se representan con null, no con información inventada


def test_special_block_is_null_when_not_documented():
    levels = load_level_catalog()
    # La Guía Docente confirma que el bloque especial se señaliza visualmente
    # en el juego pero no lo enumera por nivel en el texto: debe quedar como
    # null para todos los niveles, no como un valor adivinado.
    for level in levels:
        assert level["special_block"] is None, level["level_id"]


def test_validate_level_catalog_reports_no_structural_problems():
    problems = validate_level_catalog()
    assert problems == []


def test_validate_level_catalog_detects_injected_problems():
    levels = load_level_catalog()
    levels[0] = dict(levels[0])
    levels[0]["level_id"] = levels[1]["level_id"]
    problems = validate_level_catalog(levels)
    assert any("duplicado" in p for p in problems)


# --- 13. No aparece vocabulario evaluativo prohibido -------------------------


def test_no_forbidden_evaluative_vocabulary_in_text_fields():
    levels = load_level_catalog()
    for level in levels:
        for field in ("title", "main_concept", "documented_objective", "limitations"):
            value = level[field]
            if not value:
                continue
            lowered = value.lower()
            for term in FORBIDDEN_VOCABULARY:
                assert term not in lowered, (
                    f"{level['level_id']}.{field} contiene el término prohibido {term!r}: {value!r}"
                )


# --- 14. Las consultas devuelven copias, no referencias al catálogo original


def test_load_level_catalog_returns_independent_copies():
    first = load_level_catalog()
    first[0]["title"] = "MUTADO"
    second = load_level_catalog()
    assert second[0]["title"] != "MUTADO"


def test_get_level_metadata_returns_independent_copy():
    level = get_level_metadata("tutorials_1")
    level["title"] = "MUTADO"
    level_again = get_level_metadata("tutorials_1")
    assert level_again["title"] != "MUTADO"


def test_get_level_by_document_code_returns_independent_copy():
    level = get_level_by_document_code("1-1")
    level["title"] = "MUTADO"
    level_again = get_level_by_document_code("1-1")
    assert level_again["title"] != "MUTADO"


def test_list_levels_by_category_returns_independent_copies():
    levels = list_levels_by_category("tutorials")
    levels[0]["title"] = "MUTADO"
    levels_again = list_levels_by_category("tutorials")
    assert levels_again[0]["title"] != "MUTADO"
