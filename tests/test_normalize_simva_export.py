"""Tests del preprocesador `scripts/normalize_simva_export.py`.

Todos los escenarios son sintéticos: no dependen de
`data/raw/additional_traces/` (privado, fuera de Git) ni fijan ningún
identificador de alumno real. La normalización REAL de los cuatro
archivos privados es un paso manual aparte, descrito en el informe de
esta fase, no en la suite de tests.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.normalize_simva_export import (
    ActorMismatchError,
    MissingIdentifierError,
    NormalizationError,
    detect_format,
    main as normalize_main,
    normalize_actor,
    normalize_file,
)


def _stmt(
    *,
    account_name: str | None = None,
    account_username: str | None = None,
    actor_name: str | None = None,
    level: str = "tutorials_1",
    verb: str = "initialized",
    include_result: bool = True,
    extra_top_level: dict | None = None,
) -> dict:
    account: dict = {"homePage": "https://example.org"}
    if account_name is not None:
        account["name"] = account_name
    if account_username is not None:
        account["username"] = account_username
    actor: dict = {"account": account}
    if actor_name is not None:
        actor["name"] = actor_name
    stmt: dict = {
        "actor": actor,
        "verb": {"id": f"http://adlnet.gov/expapi/verbs/{verb}"},
        "object": {
            "definition": {"type": "https://w3id.org/xapi/seriousgames/activity-types/level"},
            "id": f"https://example.org/activities/demo/{level}",
        },
        "timestamp": "2024-01-01T00:00:00.000Z",
    }
    if include_result:
        stmt["result"] = {}
    if extra_top_level:
        stmt.update(extra_top_level)
    return stmt


def _write_array(path: Path, statements: list[dict]) -> None:
    path.write_text(json.dumps(statements, ensure_ascii=False), encoding="utf-8")


def _write_jsonl(path: Path, statements: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(s, ensure_ascii=False) for s in statements) + "\n", encoding="utf-8"
    )


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _read_manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# --- 1. Array JSON válido --------------------------------------------------


def test_valid_json_array_is_normalized(tmp_path):
    src = tmp_path / "in.json"
    _write_array(src, [_stmt(account_username="abcd", actor_name="abcd")])
    out_dir = tmp_path / "out"

    outcome = normalize_file(src, out_dir, overwrite=False)

    assert outcome.status == "success"
    assert outcome.manifest["detected_format"] == "json_array"
    rows = _read_jsonl(outcome.output_path)
    assert rows[0]["actor"]["account"]["name"] == "abcd"


# --- 2. JSON Lines válido ---------------------------------------------------


def test_valid_jsonl_is_normalized_without_being_broken(tmp_path):
    src = tmp_path / "in.jsonl"
    _write_jsonl(src, [_stmt(account_name="ya_presente")])
    out_dir = tmp_path / "out"

    outcome = normalize_file(src, out_dir, overwrite=False)

    assert outcome.status == "success"
    assert outcome.manifest["detected_format"] == "jsonl"
    rows = _read_jsonl(outcome.output_path)
    assert rows[0]["actor"]["account"]["name"] == "ya_presente"


# --- 3. Varios archivos en una ejecución (a través de main()) --------------


def test_main_processes_several_files_in_one_run(tmp_path):
    src1 = tmp_path / "a.json"
    src2 = tmp_path / "b.json"
    _write_array(src1, [_stmt(account_username="uno", actor_name="uno")])
    _write_array(src2, [_stmt(account_username="dos", actor_name="dos")])
    out_dir = tmp_path / "out"

    code = normalize_main([str(src1), str(src2), "--out", str(out_dir)])

    assert code == 0
    assert (out_dir / "a.normalized.jsonl").exists()
    assert (out_dir / "b.normalized.jsonl").exists()


# --- 4. actor.account.name ya presente --------------------------------------


def test_actor_account_name_already_present_is_preserved_untouched():
    stmt = _stmt(account_name="ya_estaba", account_username="otro_valor", actor_name="otro_valor")
    result = normalize_actor(stmt, index=0)
    assert result.outcome == "already_present"
    assert result.statement["actor"]["account"]["name"] == "ya_estaba"
    # username no se toca ni se elimina, aunque no coincida con el nombre ya presente
    assert result.statement["actor"]["account"]["username"] == "otro_valor"


# --- 5. Fallback válido mediante username -----------------------------------


def test_fallback_via_matching_username_and_actor_name():
    stmt = _stmt(account_username="xyz", actor_name="xyz")
    result = normalize_actor(stmt, index=0)
    assert result.outcome == "normalized_from_username"
    assert result.statement["actor"]["account"]["name"] == "xyz"
    # username se conserva, no se elimina
    assert result.statement["actor"]["account"]["username"] == "xyz"


# --- 6. Coincidencia obligatoria con actor.name -----------------------------


def test_fallback_requires_username_to_equal_actor_name():
    stmt = _stmt(account_username="mismo", actor_name="mismo")
    # No debe lanzar
    result = normalize_actor(stmt, index=0)
    assert result.outcome == "normalized_from_username"


# --- 7. Contradicción entre ambos identificadores ---------------------------


def test_mismatch_between_username_and_actor_name_aborts():
    stmt = _stmt(account_username="uno", actor_name="otro")
    with pytest.raises(ActorMismatchError):
        normalize_actor(stmt, index=0)


def test_file_with_mismatch_aborts_and_leaves_no_partial_output(tmp_path):
    src = tmp_path / "in.json"
    _write_array(
        src,
        [
            _stmt(account_username="ok", actor_name="ok"),
            _stmt(account_username="uno", actor_name="otro"),
        ],
    )
    out_dir = tmp_path / "out"

    outcome = normalize_file(src, out_dir, overwrite=False)

    assert outcome.status == "failed"
    assert not (out_dir / "in.normalized.jsonl").exists()
    manifest = _read_manifest(out_dir / "in.normalized.manifest.json")
    assert manifest["contradictions_detected"] == 1
    assert manifest["status"] == "failed"


# --- 8. Falta de ambos identificadores --------------------------------------


def test_missing_both_username_and_actor_name_aborts():
    stmt = _stmt()  # sin account.name, sin username, sin actor.name
    with pytest.raises(MissingIdentifierError):
        normalize_actor(stmt, index=0)


def test_missing_actor_name_only_aborts():
    stmt = _stmt(account_username="solo_username")
    with pytest.raises(MissingIdentifierError):
        normalize_actor(stmt, index=0)


# --- 9. Duplicados detectados y conservados ---------------------------------


def test_exact_duplicates_are_counted_and_kept(tmp_path):
    src = tmp_path / "in.json"
    dup = _stmt(account_username="dup", actor_name="dup")
    _write_array(src, [dup, dict(dup), _stmt(account_username="otro", actor_name="otro")])
    out_dir = tmp_path / "out"

    outcome = normalize_file(src, out_dir, overwrite=False)

    assert outcome.status == "success"
    assert outcome.manifest["exact_duplicates"] == 1
    rows = _read_jsonl(outcome.output_path)
    assert len(rows) == 3  # no se elimina ninguna fila


# --- 10. Orden de statements conservado -------------------------------------


def test_statement_order_is_preserved(tmp_path):
    src = tmp_path / "in.json"
    statements = [
        _stmt(account_username="a", actor_name="a", level="tutorials_1"),
        _stmt(account_username="a", actor_name="a", level="tutorials_2"),
        _stmt(account_username="a", actor_name="a", level="tutorials_3"),
    ]
    _write_array(src, statements)
    out_dir = tmp_path / "out"

    outcome = normalize_file(src, out_dir, overwrite=False)

    rows = _read_jsonl(outcome.output_path)
    levels = [r["object"]["id"].split("/")[-1] for r in rows]
    assert levels == ["tutorials_1", "tutorials_2", "tutorials_3"]


# --- 11. Campos adicionales conservados -------------------------------------


def test_extra_fields_are_preserved(tmp_path):
    src = tmp_path / "in.json"
    stmt = _stmt(account_username="a", actor_name="a", extra_top_level={"_id": "mongo123"})
    _write_array(src, [stmt])
    out_dir = tmp_path / "out"

    outcome = normalize_file(src, out_dir, overwrite=False)

    rows = _read_jsonl(outcome.output_path)
    assert rows[0]["_id"] == "mongo123"
    assert "object" in rows[0] and "verb" in rows[0]


# --- 12. No se inventan campos xAPI ausentes --------------------------------


def test_absent_xapi_fields_are_never_invented(tmp_path):
    src = tmp_path / "in.json"
    stmt = _stmt(account_username="a", actor_name="a")
    assert "id" not in stmt and "stored" not in stmt and "authority" not in stmt and "version" not in stmt
    _write_array(src, [stmt])
    out_dir = tmp_path / "out"

    outcome = normalize_file(src, out_dir, overwrite=False)

    rows = _read_jsonl(outcome.output_path)
    for key in ("id", "stored", "authority", "version"):
        assert key not in rows[0]


# --- 13. Archivo vacío -------------------------------------------------------


def test_empty_file_fails_format_detection(tmp_path):
    src = tmp_path / "in.json"
    src.write_text("", encoding="utf-8")
    out_dir = tmp_path / "out"

    outcome = normalize_file(src, out_dir, overwrite=False)

    assert outcome.status == "failed"
    assert "vacío" in outcome.error or "vacio" in outcome.error.lower()


# --- 14. JSON inválido -------------------------------------------------------


def test_invalid_json_array_fails_cleanly(tmp_path):
    src = tmp_path / "in.json"
    src.write_text('[{"actor": {"account": {"name": "a"}}', encoding="utf-8")  # sin cerrar
    out_dir = tmp_path / "out"

    outcome = normalize_file(src, out_dir, overwrite=False)

    assert outcome.status == "failed"
    assert not (out_dir / "in.normalized.jsonl").exists()


def test_invalid_jsonl_line_fails_cleanly(tmp_path):
    src = tmp_path / "in.jsonl"
    src.write_text('{"actor": {"account": {"name": "a"}}}\nnot json at all\n', encoding="utf-8")
    out_dir = tmp_path / "out"

    outcome = normalize_file(src, out_dir, overwrite=False)

    assert outcome.status == "failed"


# --- 15. Columnas obligatorias ausentes -------------------------------------


def test_missing_required_xapi_columns_fails_validation(tmp_path):
    src = tmp_path / "in.json"
    # Sin 'object' en ningun statement: falta una columna obligatoria.
    stmt = {
        "actor": {"account": {"name": "a"}},
        "verb": {"id": "http://adlnet.gov/expapi/verbs/initialized"},
        "result": {},
        "timestamp": "2024-01-01T00:00:00.000Z",
    }
    _write_array(src, [stmt])
    out_dir = tmp_path / "out"

    outcome = normalize_file(src, out_dir, overwrite=False)

    assert outcome.status == "failed"
    assert outcome.manifest["validation"] is not None
    assert outcome.manifest["validation"]["passed"] is False


# --- 16. Salida existente sin --overwrite -----------------------------------


def test_existing_output_without_overwrite_is_not_touched(tmp_path):
    src = tmp_path / "in.json"
    _write_array(src, [_stmt(account_username="a", actor_name="a")])
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    existing = out_dir / "in.normalized.jsonl"
    existing.write_text("contenido previo\n", encoding="utf-8")

    outcome = normalize_file(src, out_dir, overwrite=False)

    assert outcome.status == "failed"
    assert existing.read_text(encoding="utf-8") == "contenido previo\n"


# --- 17. Sobrescritura explícita --------------------------------------------


def test_overwrite_flag_replaces_existing_output(tmp_path):
    src = tmp_path / "in.json"
    _write_array(src, [_stmt(account_username="nuevo", actor_name="nuevo")])
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "in.normalized.jsonl").write_text("contenido previo\n", encoding="utf-8")
    (out_dir / "in.normalized.manifest.json").write_text("{}", encoding="utf-8")

    outcome = normalize_file(src, out_dir, overwrite=True)

    assert outcome.status == "success"
    rows = _read_jsonl(outcome.output_path)
    assert rows[0]["actor"]["account"]["name"] == "nuevo"


# --- 18. Limpieza del temporal tras un fallo --------------------------------


def test_temp_file_is_removed_after_failure(tmp_path):
    src = tmp_path / "in.json"
    _write_array(
        src,
        [
            _stmt(account_username="ok", actor_name="ok"),
            _stmt(account_username="uno", actor_name="otro"),  # provoca el fallo
        ],
    )
    out_dir = tmp_path / "out"

    normalize_file(src, out_dir, overwrite=False)

    leftovers = list(out_dir.glob("*.tmp*")) if out_dir.exists() else []
    assert leftovers == []


# --- 19. Manifest sin identificadores de alumnos ----------------------------


def test_manifest_never_contains_student_ids(tmp_path):
    src = tmp_path / "in.json"
    _write_array(
        src,
        [
            _stmt(account_username="alumno_secreto_1", actor_name="alumno_secreto_1"),
            _stmt(account_username="alumno_secreto_2", actor_name="alumno_secreto_2"),
        ],
    )
    out_dir = tmp_path / "out"

    outcome = normalize_file(src, out_dir, overwrite=False)

    manifest_text = (out_dir / "in.normalized.manifest.json").read_text(encoding="utf-8")
    assert "alumno_secreto_1" not in manifest_text
    assert "alumno_secreto_2" not in manifest_text
    assert outcome.manifest["unique_students"] == 2


# --- 20-21. Compatibilidad con load_xapi_jsonl y prepare_events ------------


def test_output_is_compatible_with_real_loader_and_prepare_events(tmp_path):
    from src.xapi_report import load_xapi_jsonl, prepare_events

    src = tmp_path / "in.json"
    _write_array(
        src,
        [
            _stmt(account_username="a", actor_name="a", level="tutorials_1"),
            _stmt(account_username="b", actor_name="b", level="tutorials_2"),
        ],
    )
    out_dir = tmp_path / "out"

    outcome = normalize_file(src, out_dir, overwrite=False)
    assert outcome.status == "success"
    assert outcome.manifest["validation"]["passed"] is True

    df_raw = load_xapi_jsonl(str(outcome.output_path))
    df = prepare_events(df_raw)
    assert set(df["student_id"].unique()) == {"a", "b"}
    assert len(df) == 2


# --- 22. Conservación de editor_level y level_created_1 ---------------------


def test_editor_level_and_level_created_1_are_preserved(tmp_path):
    src = tmp_path / "in.json"
    _write_array(
        src,
        [
            _stmt(account_username="a", actor_name="a", level="editor_level"),
            _stmt(account_username="a", actor_name="a", level="level_created_1"),
            _stmt(account_username="a", actor_name="a", level="tutorials_1"),
        ],
    )
    out_dir = tmp_path / "out"

    outcome = normalize_file(src, out_dir, overwrite=False)

    assert outcome.status == "success"
    rows = _read_jsonl(outcome.output_path)
    levels = [r["object"]["id"].split("/")[-1] for r in rows]
    assert "editor_level" in levels
    assert "level_created_1" in levels
    assert outcome.manifest["non_catalog_activities"] == {"editor_level": 1, "level_created_1": 1}


# --- Extra: detección de formato --------------------------------------------


def test_detect_format_json_array(tmp_path):
    src = tmp_path / "a.json"
    _write_array(src, [_stmt(account_name="x")])
    assert detect_format(src) == "json_array"


def test_detect_format_jsonl(tmp_path):
    src = tmp_path / "a.jsonl"
    _write_jsonl(src, [_stmt(account_name="x")])
    assert detect_format(src) == "jsonl"


# --- Extra: integración opcional con las trazas privadas (skip si no están) -


def test_optional_integration_with_real_additional_traces_if_present():
    """Si `data/raw/additional_traces/` existe localmente (privado, no

    versionado), comprueba en modo humo que el normalizador la procesa sin
    excepciones. Se salta explícitamente si el directorio no existe (p.
    ej. en CI o en una copia limpia del repositorio): esta integración
    nunca debe hacer fallar la suite por la ausencia de datos privados.
    """
    repo_root = Path(__file__).resolve().parent.parent
    additional_dir = repo_root / "data" / "raw" / "additional_traces"
    if not additional_dir.exists():
        pytest.skip("data/raw/additional_traces/ no está presente en esta copia del repositorio")

    candidates = sorted(additional_dir.glob("*.json"))
    if not candidates:
        pytest.skip("data/raw/additional_traces/ no contiene archivos .json")

    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        outcome = normalize_file(candidates[0], Path(tmp), overwrite=False)
        assert outcome.status == "success"
        assert outcome.manifest["statements_read"] > 0
