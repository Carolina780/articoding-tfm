from __future__ import annotations

import run_pipeline
from src.config import DEFAULT_CONFIG, FAST_CONFIG


def test_parse_args_defaults_match_default_config():
    args = run_pipeline.parse_args([])
    assert args.seed == DEFAULT_CONFIG.seed
    assert args.input == str(DEFAULT_CONFIG.input_path)
    assert args.output_dir == str(DEFAULT_CONFIG.output_dir)
    assert args.fast is False
    assert args.skip_llm is False


def test_build_config_from_args_default_matches_default_config():
    args = run_pipeline.parse_args([])
    config = run_pipeline.build_config_from_args(args)
    assert config.seed == DEFAULT_CONFIG.seed
    assert config.n_bootstrap == DEFAULT_CONFIG.n_bootstrap
    assert config.n_permutations == DEFAULT_CONFIG.n_permutations


def test_build_config_from_args_fast_uses_fast_config_repetitions():
    args = run_pipeline.parse_args(["--fast"])
    config = run_pipeline.build_config_from_args(args)
    assert config.n_bootstrap == FAST_CONFIG.n_bootstrap
    assert config.n_bootstrap < DEFAULT_CONFIG.n_bootstrap


def test_build_config_from_args_explicit_overrides_win_over_fast():
    args = run_pipeline.parse_args(["--fast", "--n-bootstrap", "17"])
    config = run_pipeline.build_config_from_args(args)
    assert config.n_bootstrap == 17
    # el resto de repeticiones "fast" no cambiadas explicitamente se mantienen
    assert config.n_permutations == FAST_CONFIG.n_permutations


def test_build_config_from_args_seed_override():
    args = run_pipeline.parse_args(["--seed", "123"])
    config = run_pipeline.build_config_from_args(args)
    assert config.seed == 123


def test_build_config_from_args_custom_input_and_output_dir():
    args = run_pipeline.parse_args(["--input", "otro.json", "--output-dir", "otra_carpeta"])
    config = run_pipeline.build_config_from_args(args)
    assert str(config.input_path) == "otro.json"
    assert str(config.output_dir) == "otra_carpeta"


def test_build_manifest_has_expected_top_level_keys():
    fake_result = {
        "config": DEFAULT_CONFIG,
        "stages_completed": ["carga_validacion"],
        "artifacts": {},
        "numeric_hashes": {},
        "counts": {"num_alumnos": 1},
        "ollama": {"info": {"disponible": False}, "usado": False, "mensaje": "no probado"},
        "resultados_clave": {},
    }
    manifest = run_pipeline.build_manifest(fake_result, started_at=0.0, status="ok", error=None)
    expected_keys = {
        "fecha_hora_utc", "estado", "error", "duracion_segundos", "entrada", "parametros",
        "entorno", "conteos", "etapas_completadas", "etapas_totales", "artefactos_generados",
        "hashes_artefactos_numericos", "ollama", "resultados_clave",
    }
    assert expected_keys.issubset(manifest.keys())
    assert manifest["estado"] == "ok"
    assert manifest["error"] is None


def test_build_manifest_records_error_status():
    fake_result = {
        "config": DEFAULT_CONFIG,
        "stages_completed": [],
        "artifacts": {},
        "numeric_hashes": {},
        "counts": None,
        "ollama": None,
        "resultados_clave": None,
    }
    manifest = run_pipeline.build_manifest(fake_result, started_at=0.0, status="error", error="ValueError: algo fallo")
    assert manifest["estado"] == "error"
    assert "ValueError" in manifest["error"]


def test_pipeline_stages_list_has_ten_stages_in_expected_order():
    assert run_pipeline.PIPELINE_STAGES == [
        "carga_validacion",
        "reconstruccion_intentos_sesiones",
        "agregaciones",
        "calidad_senal_apoyo",
        "arbol_sustituto",
        "modelo_sesion",
        "clustering",
        "sensibilidad_robustez",
        "evaluacion_fidelidad_llm",
        "artefactos_principales",
    ]
