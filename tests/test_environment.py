from __future__ import annotations

import pandas as pd

from src.environment import (
    get_ollama_environment_info,
    get_package_versions,
    get_python_environment_info,
    hash_dataframe,
    hash_file,
    hash_json_value,
)


def test_get_python_environment_info_has_expected_keys():
    info = get_python_environment_info()
    assert "python_version" in info
    assert "sistema_operativo" in info
    assert "paquetes" in info
    assert isinstance(info["paquetes"], dict)


def test_get_package_versions_reports_installed_packages():
    versions = get_package_versions(["pandas", "numpy"])
    assert versions["pandas"] != "no instalado"
    assert versions["numpy"] != "no instalado"


def test_get_package_versions_handles_missing_package_gracefully():
    versions = get_package_versions(["este-paquete-no-existe-seguro"])
    assert versions["este-paquete-no-existe-seguro"] == "no instalado"


def test_get_ollama_environment_info_degrades_gracefully_when_unreachable():
    # Puerto que casi con toda seguridad no tiene nada escuchando: no debe
    # lanzar una excepcion, solo reportar que no esta disponible.
    info = get_ollama_environment_info(base_url="http://localhost:1", timeout=0.5)
    assert info["disponible"] is False
    assert info["digest"] is None


def test_hash_file_is_deterministic_and_detects_changes(tmp_path):
    file_a = tmp_path / "a.txt"
    file_a.write_text("contenido de prueba", encoding="utf-8")
    file_b = tmp_path / "b.txt"
    file_b.write_text("contenido de prueba", encoding="utf-8")
    file_c = tmp_path / "c.txt"
    file_c.write_text("contenido distinto", encoding="utf-8")

    assert hash_file(file_a) == hash_file(file_b)
    assert hash_file(file_a) != hash_file(file_c)


def test_hash_json_value_is_order_independent_for_dict_keys():
    value_a = {"b": 2, "a": 1}
    value_b = {"a": 1, "b": 2}
    assert hash_json_value(value_a) == hash_json_value(value_b)


def test_hash_json_value_detects_value_changes():
    assert hash_json_value({"a": 1}) != hash_json_value({"a": 2})


def test_hash_dataframe_is_deterministic_and_detects_changes():
    df_a = pd.DataFrame({"x": [1, 2, 3]})
    df_b = pd.DataFrame({"x": [1, 2, 3]})
    df_c = pd.DataFrame({"x": [1, 2, 4]})

    assert hash_dataframe(df_a) == hash_dataframe(df_b)
    assert hash_dataframe(df_a) != hash_dataframe(df_c)
