"""Tests de la bateria de evaluacion ampliada y dinamica de modelos Ollama
(`scripts/synthetic_recommendation_candidates.py` y
`scripts/benchmark_recommendation_models.py`).

Ningun test de este fichero llama a Ollama ni a un servidor remoto: las
llamadas a `generate_with_ollama` se sustituyen por dobles de prueba
(monkeypatch), igual que en el resto de la suite. Cubren exactamente lo que
pide la bateria de evaluacion: generacion sintetica dinamica y determinista,
variacion de hechos esperados al cambiar alumno/nivel/bloque/cifra, ausencia
de reglas especiales para los alumnos/candidatos reales actuales, que un
fallback nunca cuenta como respuesta valida del modelo, y que el texto
aceptado de Ollama nunca se reescribe ni se reensambla despues.
"""

from __future__ import annotations

import inspect
import json

import pytest

import app
import scripts.benchmark_recommendation_models as benchmark
import scripts.synthetic_recommendation_candidates as synthetic
from scripts.synthetic_recommendation_candidates import (
    expected_facts,
    generate_directed_battery_cases,
    generate_synthetic_candidates,
    generate_synthetic_candidates_with_shapes,
)
from src.config import DEFAULT_CONFIG
from src.ollama_runtime import OllamaRuntimeConfig
from src.xapi_report import RecommendationCandidate, _render_candidate_fallback_sentence

_REAL_KNOWN_IDENTIFIERS = ("alu_a", "alu_b", "alu_c", "alu_d", "alu_e", "alu_f", "alu_g", "alu_h", "types_6")

_FAKE_RUNTIME_CONFIG = OllamaRuntimeConfig(
    model="fake-model", base_url="http://localhost:11434", min_available_ram_gb=0.0, keep_alive=0
)


def _as_json(texto: str) -> str:
    return json.dumps({"recomendacion": texto})


# --- 1. Generacion sintetica: dinamica, determinista, sin lista manual ---


def test_generate_synthetic_candidates_default_count_is_within_required_range():
    candidates = generate_synthetic_candidates()
    assert 30 <= len(candidates) <= 50


def test_generate_synthetic_candidates_is_deterministic_for_the_same_seed():
    first = generate_synthetic_candidates(40, seed=123)
    second = generate_synthetic_candidates(40, seed=123)
    assert [c.candidate_id for c in first] == [c.candidate_id for c in second]
    assert [c.evidencia_principal for c in first] == [c.evidencia_principal for c in second]


def test_generate_synthetic_candidates_changes_with_a_different_seed():
    first = generate_synthetic_candidates(40, seed=1)
    second = generate_synthetic_candidates(40, seed=2)
    assert [c.evidencia_principal for c in first] != [c.evidencia_principal for c in second]


def test_generate_synthetic_candidates_respects_requested_count():
    assert len(generate_synthetic_candidates(35)) == 35
    assert len(generate_synthetic_candidates(50)) == 50


def test_generate_synthetic_candidates_covers_bloque_nivel_and_alumno_scopes():
    candidates = generate_synthetic_candidates(40)
    alcances = {c.alcance for c in candidates}
    assert alcances == {"bloque", "nivel", "alumno"}
    # Nunca "grupo": ni la produccion real lo asigna nunca (confirmado por
    # inspeccion de `select_global_recommendation_candidates`/
    # `select_individual_recommendation_candidates`).
    assert "grupo" not in alcances


def test_generate_synthetic_candidates_covers_individual_and_global_shapes():
    candidates = generate_synthetic_candidates(40)
    assert any(c.alumno is None for c in candidates), "faltan candidatos de grupo (sin alumno)"
    assert any(c.alumno is not None for c in candidates), "faltan candidatos individuales (con alumno)"


def test_generate_synthetic_candidates_covers_unit_and_plural_quantities():
    candidates = generate_synthetic_candidates(40)
    valores = {c.valor_numerico for c in candidates if c.valor_numerico is not None}
    assert 1.0 in valores, "falta el caso critico de cantidad unitaria (=1)"
    assert any(v is not None and v > 1 for v in valores), "faltan cantidades mayores que 1"
    assert any(v is not None and v != int(v) for v in valores), "faltan cantidades decimales (medianas no enteras)"


def test_generate_synthetic_candidates_never_reuses_a_real_pseudonym():
    candidates = generate_synthetic_candidates(40)
    identificadores = {(c.identificador_tecnico or c.entidad).lower() for c in candidates}
    identificadores |= {a.lower() for c in candidates if c.alumno for a in [c.alumno]}
    for real_id in _REAL_KNOWN_IDENTIFIERS:
        assert real_id not in identificadores


def test_generate_synthetic_candidates_rejects_count_below_minimum_shapes():
    with pytest.raises(ValueError):
        generate_synthetic_candidates(3)


def test_generate_synthetic_candidates_produces_unique_candidate_ids():
    candidates = generate_synthetic_candidates(50)
    ids = [c.candidate_id for c in candidates]
    assert len(ids) == len(set(ids))


def test_generate_synthetic_candidates_produces_unique_level_identifiers_across_shapes():
    """Dos formas distintas (p.ej. nivel de grupo y nivel individual) nunca
    deben compartir el mismo identificador de nivel sintetico: si lo
    hicieran, la comprobacion de produccion "entidad de otro candidato"
    generaria falsos positivos al evaluar el lote completo junto (ver
    `generate_synthetic_candidates.__doc__`).
    """
    candidates = generate_synthetic_candidates(50)
    niveles = [c.identificador_tecnico for c in candidates if c.alcance == "nivel"]
    assert len(niveles) == len(set(niveles))


# --- 2. Cambiar alumno/nivel/bloque/cifra cambia los hechos esperados ---


def test_expected_facts_differ_when_underlying_candidate_fields_differ():
    candidates = generate_synthetic_candidates(40)
    seen_entities = {c.entidad for c in candidates}
    seen_students = {c.alumno for c in candidates if c.alumno}
    seen_figures = {tuple(expected_facts(c)["cifras_esperadas"]) for c in candidates}
    # Si el generador fuera realmente estatico, todas estas variarian a 1
    # solo valor: comprobamos que hay variedad real en cada eje.
    assert len(seen_entities) > 5
    assert len(seen_students) > 5
    assert len(seen_figures) > 5


def test_expected_facts_track_candidate_bloque_and_alumno_fields():
    a = RecommendationCandidate(
        candidate_id="a", alcance="nivel", entidad="NivelA", identificador_tecnico="NivelA",
        estado="intentado y no superado", evidencia_principal="1 intento registrado",
        referencia_comparacion=None, motivo_seleccion="m", clasificacion="revisión prioritaria",
        acciones_permitidas=("revisar el intento registrado",), finalidad_observable="f",
        inferencias_prohibidas=(), valor_numerico=1.0, bloque="Bucles", alumno="AlumnoUno",
    )
    b = a._replace(
        candidate_id="b", entidad="NivelB", identificador_tecnico="NivelB", bloque="Variables",
        alumno="AlumnoDos", evidencia_principal="3 intentos registrados", valor_numerico=3.0,
    )
    facts_a, facts_b = expected_facts(a), expected_facts(b)
    assert facts_a["entidad"] != facts_b["entidad"]
    assert facts_a["identificador_tecnico"] != facts_b["identificador_tecnico"]
    assert facts_a["bloque"] != facts_b["bloque"]
    assert facts_a["alumno"] != facts_b["alumno"]
    assert facts_a["cifras_esperadas"] != facts_b["cifras_esperadas"]


# --- 3. Sin reglas especiales para los alumnos/candidatos reales actuales ---


def test_no_source_file_hardcodes_current_real_student_or_level_identifiers():
    modules_source = "\n".join(
        [inspect.getsource(synthetic), inspect.getsource(benchmark)]
    ).lower()
    for real_id in _REAL_KNOWN_IDENTIFIERS:
        assert real_id not in modules_source, f"'{real_id}' no debe aparecer hardcodeado en el codigo del benchmark"


def test_build_real_candidates_never_names_a_specific_student_in_its_own_source():
    """`build_real_candidates` debe descubrir los alumnos dinamicamente desde
    `resumen_alumno`: su codigo fuente no debe contener ningun identificador
    de alumno concreto, solo el bucle generico.
    """
    source = inspect.getsource(benchmark.build_real_candidates)
    for real_id in _REAL_KNOWN_IDENTIFIERS:
        assert real_id not in source.lower()
    assert "for student_id in resumen_alumno" in source


_skip_without_real_data = pytest.mark.skipif(
    not DEFAULT_CONFIG.input_path.exists(),
    reason=(
        "data/raw/traces.json no esta disponible en este entorno (fichero local, "
        "excluido de git): omite la construccion de candidatos reales."
    ),
)


@_skip_without_real_data
def test_build_real_candidates_returns_global_and_individual_candidates():
    tagged = benchmark.build_real_candidates(DEFAULT_CONFIG.input_path)
    assert len(tagged) > 0
    candidates = [c for c, _shape, _group in tagged]
    assert any(c.alumno is None for c in candidates), "deberia incluir candidatos de grupo"
    assert any(c.alumno is not None for c in candidates), "deberia incluir candidatos individuales"


@_skip_without_real_data
def test_build_real_candidates_tags_every_candidate_with_a_known_shape():
    tagged = benchmark.build_real_candidates(DEFAULT_CONFIG.input_path)
    shapes_seen = {shape for _c, shape, _group in tagged}
    assert shapes_seen, "no se genero ningun candidato real en este dataset"
    assert shapes_seen <= set(synthetic.ALL_SHAPES)


@_skip_without_real_data
def test_build_real_candidates_groups_global_candidates_together_and_individual_by_student():
    tagged = benchmark.build_real_candidates(DEFAULT_CONFIG.input_path)
    global_shapes = {synthetic.SHAPE_BLOQUE_GLOBAL, synthetic.SHAPE_NIVEL_GLOBAL, synthetic.SHAPE_ALUMNO_NIVEL_GLOBAL, synthetic.SHAPE_ALUMNO_SOLO_GLOBAL}
    groups_global = {group for _c, shape, group in tagged if shape in global_shapes}
    assert groups_global == {"real:global"}, (
        "todos los candidatos del informe global (incluido el compuesto alumno+nivel) deben compartir un unico grupo"
    )
    individual_shapes = {
        synthetic.SHAPE_NIVEL_INDIVIDUAL_PENDIENTE,
        synthetic.SHAPE_NIVEL_INDIVIDUAL_CONSOLIDACION,
        synthetic.SHAPE_BLOQUE_INDIVIDUAL,
    }
    individual_groups = {(c.alumno, group) for c, shape, group in tagged if shape in individual_shapes}
    for alumno, group in individual_groups:
        assert group == f"real:individual:{alumno}"


# --- Clasificacion de forma de candidatos REALES: fixtures puras, sin depender del dataset ---


def _make_candidate(
    alcance: str,
    alumno: str | None,
    estado: str | None = None,
    clasificacion: str = "revisión prioritaria",
) -> RecommendationCandidate:
    return RecommendationCandidate(
        candidate_id="x", alcance=alcance, entidad="E", identificador_tecnico="E" if alcance == "nivel" else None,
        estado=estado, evidencia_principal="3 intentos registrados", referencia_comparacion=None,
        motivo_seleccion="m", clasificacion=clasificacion, acciones_permitidas=("revisar",),
        finalidad_observable="f", inferencias_prohibidas=(), valor_numerico=3.0,
        bloque="Bucles" if alcance != "alumno" else None, alumno=alumno,
    )


@pytest.mark.parametrize(
    "alcance,alumno,estado,clasificacion,report_origin,expected_shape",
    [
        ("bloque", None, None, "revisión prioritaria", "global", synthetic.SHAPE_BLOQUE_GLOBAL),
        ("nivel", None, None, "revisión prioritaria", "global", synthetic.SHAPE_NIVEL_GLOBAL),
        ("nivel", "A", "intentado y no superado", "revisión prioritaria", "global", synthetic.SHAPE_ALUMNO_NIVEL_GLOBAL),
        ("alumno", "A", None, "revisión prioritaria", "global", synthetic.SHAPE_ALUMNO_SOLO_GLOBAL),
        ("nivel", "A", "intentado y no superado", "revisión prioritaria", "individual", synthetic.SHAPE_NIVEL_INDIVIDUAL_PENDIENTE),
        ("nivel", "A", "superado", "consolidación", "individual", synthetic.SHAPE_NIVEL_INDIVIDUAL_CONSOLIDACION),
        ("bloque", "A", None, "seguimiento", "individual", synthetic.SHAPE_BLOQUE_INDIVIDUAL),
    ],
)
def test_classify_real_candidate_shape_covers_all_seven_shapes(
    alcance, alumno, estado, clasificacion, report_origin, expected_shape
):
    candidate = _make_candidate(alcance, alumno, estado, clasificacion)
    assert benchmark.classify_real_candidate_shape(candidate, report_origin) == expected_shape


def test_classify_real_candidate_shape_rejects_unrecognized_combination():
    candidate = _make_candidate("nivel", None, estado="algo_inesperado")
    with pytest.raises(ValueError):
        benchmark.classify_real_candidate_shape(candidate, "individual")


# --- 4. Un fallback nunca cuenta como respuesta valida del modelo ---


def _fake_record(procedencia: str, motivo_fallback: str | None = None) -> dict:
    accepted_attempt = None
    if procedencia.startswith("ollama_intento_"):
        accepted_attempt = int(procedencia.rsplit("_", 1)[-1])
    return {
        "candidate_id": f"c-{procedencia}-{motivo_fallback}",
        "origin": "synthetic",
        "alcance": "nivel",
        "tiene_alumno": True,
        "modelo": "fake-model",
        "procedencia": procedencia,
        "accepted_attempt": accepted_attempt,
        "fallback_used": procedencia == "fallback",
        "motivo_fallback": motivo_fallback,
        "tiempo_segundos": 1.0,
        "texto_final": "texto",
        "intentos": [{"attempt": 1, "texto": "texto", "violaciones": []}],
        "expected_facts": {},
    }


def test_summarize_never_counts_a_fallback_as_valid_or_accepted():
    records = [
        _fake_record("ollama_intento_1"),
        _fake_record("fallback", motivo_fallback="validation_rejected"),
        _fake_record("fallback", motivo_fallback="timeout"),
    ]
    summary = benchmark.summarize(records)
    assert summary["fallback_count"] == 2
    assert summary["pct_fallback"] == pytest.approx(200 / 3, abs=0.01)
    # Solo 1 de 3 candidatos fue realmente aceptado por Ollama.
    assert summary["pct_aceptado_por_ollama"] == pytest.approx(100 / 3, abs=0.01)
    assert summary["pct_valido_primer_intento"] == pytest.approx(100 / 3, abs=0.01)


def test_summarize_treats_every_candidate_as_either_ollama_or_fallback_never_both():
    records = [_fake_record("ollama_intento_2"), _fake_record("fallback", motivo_fallback="connection_error")]
    summary = benchmark.summarize(records)
    assert summary["fallback_count"] + round(summary["pct_aceptado_por_ollama"] * summary["total"] / 100) == summary["total"]


def test_summarize_all_fallback_gives_zero_percent_accepted():
    records = [_fake_record("fallback", motivo_fallback="timeout") for _ in range(4)]
    summary = benchmark.summarize(records)
    assert summary["pct_aceptado_por_ollama"] == 0.0
    assert summary["pct_fallback"] == 100.0


# --- 5. El texto aceptado de Ollama nunca se reescribe ni se reensambla ---


def _shapes_for(candidates):
    tagged = {c.candidate_id: shape for c, shape in generate_synthetic_candidates_with_shapes(40)}
    return [tagged[c.candidate_id] for c in candidates]


def _groups_for(candidates):
    """Cada candidato sintetico es su propio grupo aislado (ver `report_group_id`)."""
    return [benchmark.report_group_id(c, "synthetic") for c in candidates]


def test_run_benchmark_stores_the_exact_literal_ollama_text_when_accepted(monkeypatch, tmp_path):
    candidates = generate_synthetic_candidates(7)
    drafts = {c.candidate_id: _render_candidate_fallback_sentence(c) for c in candidates}

    def fake_generate_with_ollama(prompt, model, url, timeout, num_predict=None, keep_alive=None, response_format=None, num_ctx=None):
        for candidate_id, draft in drafts.items():
            if draft in prompt:
                return _as_json(draft)
        raise AssertionError("prompt no contiene ningun borrador conocido")

    monkeypatch.setattr(app, "generate_with_ollama", fake_generate_with_ollama)

    origins = ["synthetic"] * len(candidates)
    records = benchmark.run_benchmark(
        candidates, origins, _shapes_for(candidates), _groups_for(candidates), model="fake-model", timeout=(1, 1),
        runtime_config=_FAKE_RUNTIME_CONFIG, jsonl_path=tmp_path / "run.jsonl",
    )

    accepted = [r for r in records if not r["fallback_used"]]
    assert accepted, "se esperaba al menos un candidato aceptado por Ollama en este escenario"
    for record in accepted:
        assert record["texto_final"] == drafts[record["candidate_id"]]


def test_run_benchmark_never_edits_or_trims_the_accepted_text(monkeypatch, tmp_path):
    candidate = generate_synthetic_candidates(7)[0]
    literal_text = "Realizar una revision breve del nivel indicado, con el fin de observar el avance del alumno."

    def fake_generate_with_ollama(prompt, model, url, timeout, num_predict=None, keep_alive=None, response_format=None, num_ctx=None):
        return _as_json(literal_text)

    monkeypatch.setattr(app, "generate_with_ollama", fake_generate_with_ollama)

    # Forzamos que este candidato concreto acepte cualquier texto sin violaciones,
    # sustituyendo el validador para aislar SOLO la propagacion literal del texto
    # (ya cubierta end-to-end, con el validador real, por el test anterior).
    monkeypatch.setattr(app, "find_rewrite_violations", lambda *a, **kw: [])

    records = benchmark.run_benchmark(
        [candidate], ["synthetic"], _shapes_for([candidate]), _groups_for([candidate]), model="fake-model", timeout=(1, 1),
        runtime_config=_FAKE_RUNTIME_CONFIG, jsonl_path=tmp_path / "run.jsonl",
    )
    assert records[0]["texto_final"] == literal_text
    assert records[0]["procedencia"] == "ollama_intento_1"


def test_write_summary_artifacts_never_writes_the_ollama_base_url(tmp_path):
    records = [_fake_record("ollama_intento_1")]
    paths = benchmark.write_summary_artifacts(records, model="fake-model", run_dir=tmp_path, slug="s")
    for path in paths.values():
        content = path.read_text(encoding="utf-8")
        assert "localhost" not in content
        assert "11434" not in content
        assert "runpod" not in content.lower()


def test_build_run_config_never_includes_the_ollama_base_url():
    config = benchmark.build_run_config(
        model="fake-model", mode="pilot", seed=1, synthetic_count=40, pilot_size=12, limit=None,
        timeout_connect=10, timeout_read=400, keep_alive="30m", total_candidates=12,
        real_count=5, synthetic_pool_count=40,
    )
    dumped = json.dumps(config).lower()
    assert "localhost" not in dumped
    assert "11434" not in dumped
    assert "runpod" not in dumped
    assert "base_url" not in dumped
    assert config["keep_alive"] == "30m"
    assert config["modelo"] == "fake-model"
    assert config["semilla"] == 1


# --- Persistencia incremental: cada candidato se escribe de inmediato, una interrupcion no pierde nada ---


def test_run_benchmark_writes_each_record_to_jsonl_incrementally(monkeypatch, tmp_path):
    candidates = generate_synthetic_candidates(7)
    jsonl_path = tmp_path / "run.jsonl"
    written_after_each_call = []

    def fake_generate_with_ollama(prompt, model, url, timeout, num_predict=None, keep_alive=None, response_format=None, num_ctx=None):
        written_after_each_call.append(len(benchmark.load_records_from_jsonl(jsonl_path)))
        return "not json, forces a quick fallback after retries"

    monkeypatch.setattr(app, "generate_with_ollama", fake_generate_with_ollama)
    origins = ["synthetic"] * len(candidates)
    list(
        benchmark.iter_benchmark_records(
            candidates, origins, _shapes_for(candidates), _groups_for(candidates), model="fake-model", timeout=(1, 1),
            runtime_config=_FAKE_RUNTIME_CONFIG, jsonl_path=jsonl_path,
        )
    )
    # En la primera llamada a Ollama del PRIMER candidato, el fichero aun no
    # deberia tener ningun registro escrito todavia (nada persistido antes
    # de que termine el primer candidato).
    assert written_after_each_call[0] == 0
    # Al terminar, debe haber exactamente un registro por candidato.
    assert len(benchmark.load_records_from_jsonl(jsonl_path)) == len(candidates)


def test_an_interruption_never_deletes_already_persisted_records(monkeypatch, tmp_path):
    candidates = generate_synthetic_candidates(7)
    jsonl_path = tmp_path / "run.jsonl"

    def fake_generate_crash(prompt, model, url, timeout, num_predict=None, keep_alive=None, response_format=None, num_ctx=None):
        raise RuntimeError("simulated interruption (network cut / GPU balance exhausted)")

    monkeypatch.setattr(app, "generate_with_ollama", fake_generate_crash)
    origins = ["synthetic"] * len(candidates)

    with pytest.raises(RuntimeError):
        list(
            benchmark.iter_benchmark_records(
                candidates, origins, _shapes_for(candidates), _groups_for(candidates), model="fake-model", timeout=(1, 1),
                runtime_config=_FAKE_RUNTIME_CONFIG, jsonl_path=jsonl_path,
            )
        )
    # `_generate_recommendation_for_candidate` solo propaga OllamaGenerateError
    # o sus subclases como fallback interno; un error inesperado (como este
    # RuntimeError simulado) SI se propaga, y en ese punto el fichero debe
    # seguir existiendo con exactamente 0 lineas completas escritas para ese
    # candidato en curso (ninguna, porque fallo en el primer candidato).
    assert jsonl_path.exists()
    assert benchmark.load_records_from_jsonl(jsonl_path) == []


def test_resume_skips_already_completed_candidates_without_calling_ollama_again(monkeypatch, tmp_path):
    candidates = generate_synthetic_candidates(7)
    jsonl_path = tmp_path / "run.jsonl"
    drafts = {c.candidate_id: _render_candidate_fallback_sentence(c) for c in candidates}
    origins = ["synthetic"] * len(candidates)
    shapes = _shapes_for(candidates)
    groups = _groups_for(candidates)

    def fake_generate_ok(prompt, model, url, timeout, num_predict=None, keep_alive=None, response_format=None, num_ctx=None):
        for candidate_id, draft in drafts.items():
            if draft in prompt:
                return _as_json(draft)
        raise AssertionError("prompt desconocido")

    monkeypatch.setattr(app, "generate_with_ollama", fake_generate_ok)

    # Primera "ejecucion": solo se completan los 3 primeros candidatos
    # (simula una interrupcion tras el tercero).
    partial = candidates[:3]
    benchmark.run_benchmark(
        partial, origins[:3], shapes[:3], groups[:3], model="fake-model", timeout=(1, 1),
        runtime_config=_FAKE_RUNTIME_CONFIG, jsonl_path=jsonl_path,
    )
    done_ids = frozenset(r["candidate_id"] for r in benchmark.load_records_from_jsonl(jsonl_path))
    assert len(done_ids) == 3

    calls_for_done = []

    def fake_generate_tracking(prompt, model, url, timeout, num_predict=None, keep_alive=None, response_format=None, num_ctx=None):
        for candidate_id, draft in drafts.items():
            if draft in prompt:
                if candidate_id in done_ids:
                    calls_for_done.append(candidate_id)
                return _as_json(draft)
        raise AssertionError("prompt desconocido")

    monkeypatch.setattr(app, "generate_with_ollama", fake_generate_tracking)

    # "Reanudacion": pasamos la lista COMPLETA de candidatos otra vez (igual
    # que hara `main()` al reconstruir el lote de forma deterministica), y
    # `already_done_ids` debe bastar para no repetir los 3 ya completados.
    new_records = benchmark.run_benchmark(
        candidates, origins, shapes, groups, model="fake-model", timeout=(1, 1),
        runtime_config=_FAKE_RUNTIME_CONFIG, jsonl_path=jsonl_path, already_done_ids=done_ids,
    )
    assert len(new_records) == len(candidates) - len(done_ids)
    assert calls_for_done == [], f"se ha vuelto a llamar a Ollama para candidatos ya completados: {calls_for_done}"

    final_records = benchmark.load_records_from_jsonl(jsonl_path)
    assert len(final_records) == len(candidates)
    assert len({r["candidate_id"] for r in final_records}) == len(candidates), "candidate_id duplicado tras reanudar"


def test_load_records_from_jsonl_returns_empty_list_for_missing_file(tmp_path):
    assert benchmark.load_records_from_jsonl(tmp_path / "no-existe.jsonl") == []


def test_summary_can_be_rebuilt_purely_from_the_jsonl(monkeypatch, tmp_path):
    """El resumen (CSV/Markdown) debe poder reconstruirse leyendo SOLO el
    `.jsonl`, sin volver a llamar a Ollama en ningun momento.
    """
    candidates = generate_synthetic_candidates(7)
    jsonl_path = tmp_path / "run.jsonl"

    def fake_generate_ok(prompt, model, url, timeout, num_predict=None, keep_alive=None, response_format=None, num_ctx=None):
        return "texto no valido, provoca fallback tras los reintentos"

    monkeypatch.setattr(app, "generate_with_ollama", fake_generate_ok)
    origins = ["synthetic"] * len(candidates)
    benchmark.run_benchmark(
        candidates, origins, _shapes_for(candidates), _groups_for(candidates), model="fake-model", timeout=(1, 1),
        runtime_config=_FAKE_RUNTIME_CONFIG, jsonl_path=jsonl_path,
    )

    def fail_if_called(*a, **kw):
        raise AssertionError("reconstruir el resumen no debe llamar a Ollama")

    monkeypatch.setattr(app, "generate_with_ollama", fail_if_called)
    records_from_disk = benchmark.load_records_from_jsonl(jsonl_path)
    assert len(records_from_disk) == len(candidates)
    paths = benchmark.write_summary_artifacts(records_from_disk, model="fake-model", run_dir=tmp_path, slug="rebuild")
    assert paths["csv"].exists()
    assert paths["md"].exists()
    assert "fake-model" in paths["md"].read_text(encoding="utf-8")


# --- Seleccion piloto: 12 candidatos, deterministas, equilibrados (real+sintetico, 7 formas, cantidades, singular/plural) ---


def _dummy_real_pool_for_pilot():
    """Un candidato real por forma (fixtures minimas, no el dataset real):
    basta para probar que `select_pilot_candidates` mezcla origenes cuando
    hay candidatos reales disponibles para una forma. Cada candidato lleva
    tambien su `report_group_id` (como ya hace `build_real_candidates`).
    """
    shapes_and_kwargs = [
        (synthetic.SHAPE_BLOQUE_GLOBAL, dict(alcance="bloque", alumno=None), "global"),
        (synthetic.SHAPE_NIVEL_GLOBAL, dict(alcance="nivel", alumno=None), "global"),
        (synthetic.SHAPE_ALUMNO_NIVEL_GLOBAL, dict(alcance="nivel", alumno="A", estado="intentado y no superado"), "global"),
        (synthetic.SHAPE_NIVEL_INDIVIDUAL_PENDIENTE, dict(alcance="nivel", alumno="B", estado="intentado y no superado"), "individual"),
        (synthetic.SHAPE_NIVEL_INDIVIDUAL_CONSOLIDACION, dict(alcance="nivel", alumno="C", clasificacion="consolidación"), "individual"),
        (synthetic.SHAPE_BLOQUE_INDIVIDUAL, dict(alcance="bloque", alumno="D"), "individual"),
    ]
    pool = []
    for i, (shape, kwargs, report_origin) in enumerate(shapes_and_kwargs):
        candidate = RecommendationCandidate(
            candidate_id=f"real:{shape}:{i}", entidad="E",
            identificador_tecnico="E" if kwargs["alcance"] == "nivel" else None,
            estado=kwargs.get("estado"), evidencia_principal="3 intentos registrados", referencia_comparacion=None,
            motivo_seleccion="m", clasificacion=kwargs.get("clasificacion", "revisión prioritaria"),
            acciones_permitidas=("revisar",), finalidad_observable="f", inferencias_prohibidas=(),
            valor_numerico=3.0, bloque="Bucles" if kwargs["alcance"] != "alumno" else None,
            alcance=kwargs["alcance"], alumno=kwargs["alumno"],
        )
        group = benchmark.report_group_id(candidate, "real", report_origin)
        pool.append((candidate, shape, group))
    return pool


def test_select_pilot_candidates_returns_exactly_the_requested_size():
    synthetic_pool = generate_synthetic_candidates_with_shapes(40, seed=1)
    selection = benchmark.select_pilot_candidates(_dummy_real_pool_for_pilot(), synthetic_pool, seed=1, size=12)
    assert len(selection) == 12
    ids = [c.candidate_id for c, _o, _s, _g in selection]
    assert len(ids) == len(set(ids))


def test_select_pilot_candidates_covers_all_seven_shapes():
    synthetic_pool = generate_synthetic_candidates_with_shapes(40, seed=1)
    selection = benchmark.select_pilot_candidates(_dummy_real_pool_for_pilot(), synthetic_pool, seed=1, size=12)
    assert {shape for _c, _o, shape, _g in selection} == set(synthetic.ALL_SHAPES)


def test_select_pilot_candidates_includes_both_real_and_synthetic_origins():
    synthetic_pool = generate_synthetic_candidates_with_shapes(40, seed=1)
    selection = benchmark.select_pilot_candidates(_dummy_real_pool_for_pilot(), synthetic_pool, seed=1, size=12)
    origins = {origin for _c, origin, _s, _g in selection}
    assert origins == {"real", "synthetic"}


def test_select_pilot_candidates_assigns_a_report_group_to_every_candidate():
    synthetic_pool = generate_synthetic_candidates_with_shapes(40, seed=1)
    selection = benchmark.select_pilot_candidates(_dummy_real_pool_for_pilot(), synthetic_pool, seed=1, size=12)
    for candidate, origin, _shape, group in selection:
        assert group, f"{candidate.candidate_id} no tiene report_group"
        if origin == "real":
            assert group.startswith("real:")
        else:
            assert group.startswith("synthetic:")


def test_select_pilot_candidates_covers_quantities_and_plurality():
    synthetic_pool = generate_synthetic_candidates_with_shapes(40, seed=1)
    selection = benchmark.select_pilot_candidates(_dummy_real_pool_for_pilot(), synthetic_pool, seed=1, size=12)
    quantities = {benchmark._quantity_class(c) for c, _o, _s, _g in selection} - {None}
    assert quantities == {"unidad", "dos", "mayor", "decimal"}
    assert any(benchmark._has_singular_count_phrase(c.evidencia_principal or "") for c, _o, _s, _g in selection)
    assert any(benchmark._has_plural_count_phrase(c.evidencia_principal or "") for c, _o, _s, _g in selection)


def test_select_pilot_candidates_is_deterministic_for_the_same_seed():
    synthetic_pool = generate_synthetic_candidates_with_shapes(40, seed=1)
    real_pool = _dummy_real_pool_for_pilot()
    first = benchmark.select_pilot_candidates(real_pool, synthetic_pool, seed=7, size=12)
    second = benchmark.select_pilot_candidates(real_pool, synthetic_pool, seed=7, size=12)
    assert [c.candidate_id for c, _o, _s, _g in first] == [c.candidate_id for c, _o, _s, _g in second]


def test_select_pilot_candidates_falls_back_to_synthetic_when_no_real_candidates_exist():
    """Sin ningun candidato real, el piloto debe poder completarse igualmente
    (solo con sinteticos), ya que estos cubren siempre las 7 formas.
    """
    synthetic_pool = generate_synthetic_candidates_with_shapes(40, seed=1)
    selection = benchmark.select_pilot_candidates([], synthetic_pool, seed=1, size=12)
    assert len(selection) == 12
    assert {origin for _c, origin, _s, _g in selection} == {"synthetic"}


def test_no_source_file_names_a_current_real_pseudonym_inside_pilot_selection_logic():
    source = inspect.getsource(benchmark.select_pilot_candidates)
    for real_id in _REAL_KNOWN_IDENTIFIERS:
        assert real_id not in source.lower()


# --- run_slug: nombre de fichero determinista, base para --resume/--rebuild-summary ---


def test_run_slug_is_stable_for_the_same_parameters():
    assert benchmark.run_slug("qwen2.5:7b-instruct", "pilot", 1, 40) == benchmark.run_slug(
        "qwen2.5:7b-instruct", "pilot", 1, 40
    )


def test_run_slug_differs_when_a_parameter_changes():
    base = benchmark.run_slug("qwen2.5:7b-instruct", "pilot", 1, 40)
    assert base != benchmark.run_slug("qwen2.5:14b-instruct", "pilot", 1, 40)
    assert base != benchmark.run_slug("qwen2.5:7b-instruct", "all", 1, 40)
    assert base != benchmark.run_slug("qwen2.5:7b-instruct", "pilot", 2, 40)
    assert base != benchmark.run_slug("qwen2.5:7b-instruct", "pilot", 1, 50)


# --- Directorio de resultados dedicado, ignorado por git ---


def test_gitignore_excludes_the_dedicated_benchmark_results_directory():
    gitignore_content = (benchmark.REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "outputs/benchmark_ollama/" in gitignore_content


def test_benchmark_output_dir_is_a_dedicated_subdirectory():
    assert benchmark.BENCHMARK_OUTPUT_DIR.name == "benchmark_ollama"


# --- keep_alive: se lee de OLLAMA_KEEP_ALIVE y se reenvia en cada llamada a Ollama ---


def test_keep_alive_from_runtime_config_is_forwarded_to_every_ollama_call(monkeypatch, tmp_path):
    candidates = generate_synthetic_candidates(7)[:2]
    keep_alives_seen = []

    def fake_generate_with_ollama(prompt, model, url, timeout, num_predict=None, keep_alive=None, response_format=None, num_ctx=None):
        keep_alives_seen.append(keep_alive)
        return "texto no valido"  # fuerza reintentos, para ver keep_alive en varios intentos

    monkeypatch.setattr(app, "generate_with_ollama", fake_generate_with_ollama)
    runtime_config_30m = OllamaRuntimeConfig(
        model="fake-model", base_url="http://localhost:11434", min_available_ram_gb=0.0, keep_alive="30m"
    )
    origins = ["synthetic"] * len(candidates)
    benchmark.run_benchmark(
        candidates, origins, _shapes_for(candidates), _groups_for(candidates), model="fake-model", timeout=(1, 1),
        runtime_config=runtime_config_30m, jsonl_path=tmp_path / "run.jsonl",
    )
    assert keep_alives_seen, "no se realizo ninguna llamada a Ollama"
    assert all(ka == "30m" for ka in keep_alives_seen), f"keep_alive no propagado a todas las llamadas: {keep_alives_seen}"


# --- Errores criticos destacados en el resumen (cifra, entidad, tipo bloque/nivel, alumno, finalidad) ---


def test_summarize_groups_critical_violations_by_type():
    record = _fake_record("fallback", motivo_fallback="validation_rejected")
    record["intentos"] = [
        {
            "attempt": 1,
            "texto": "x",
            "violaciones": [
                {"motivo": "cifra_ajena_al_candidato", "detalle": "d"},
                {"motivo": "alumno_no_literal", "detalle": "d"},
                {"motivo": "recomendacion_incompleta", "detalle": "d"},
            ],
        }
    ]
    summary = benchmark.summarize([record])
    assert summary["errores_criticos_por_tipo"]["cifra"] == 1
    assert summary["errores_criticos_por_tipo"]["alumno"] == 1
    assert summary["errores_criticos_por_tipo"]["entidad"] == 0
    # "recomendacion_incompleta" no es un error CRITICO de esta clasificacion.
    assert "recomendacion_incompleta" not in benchmark._CRITICAL_VIOLATION_GROUPS


def test_render_summary_markdown_states_automatic_validation_is_not_enough():
    md = benchmark.render_summary_markdown([_fake_record("ollama_intento_1")], "fake-model")
    lowered = md.lower()
    assert "revision manual" in lowered or "revisión manual" in lowered
    assert "no se integra" in lowered or "no modifica" in lowered or "produccion" in lowered


# --- report_group_id: acota "entidad de otro candidato" al informe real, no al lote completo ---


def test_report_group_id_puts_all_global_real_candidates_in_one_group():
    c1 = RecommendationCandidate(
        candidate_id="a", alcance="bloque", entidad="Bucles", identificador_tecnico=None, estado=None,
        evidencia_principal="e", referencia_comparacion=None, motivo_seleccion="m", clasificacion="c",
        acciones_permitidas=(), finalidad_observable="f", inferencias_prohibidas=(), valor_numerico=None,
        bloque="Bucles", alumno=None,
    )
    c2 = c1._replace(candidate_id="b", entidad="Condicionales", bloque="Condicionales")
    assert benchmark.report_group_id(c1, "real", "global") == benchmark.report_group_id(c2, "real", "global") == "real:global"


def test_report_group_id_groups_individual_real_candidates_by_student():
    c_alu_b_1 = RecommendationCandidate(
        candidate_id="a", alcance="nivel", entidad="types_6", identificador_tecnico="types_6", estado=None,
        evidencia_principal="e", referencia_comparacion=None, motivo_seleccion="m", clasificacion="c",
        acciones_permitidas=(), finalidad_observable="f", inferencias_prohibidas=(), valor_numerico=None,
        bloque="Tipos de datos", alumno="alu_b",
    )
    c_alu_b_2 = c_alu_b_1._replace(candidate_id="b", entidad="variables_10", identificador_tecnico="variables_10", bloque="Variables")
    c_other_student = c_alu_b_1._replace(candidate_id="c", alumno="alu_a")
    assert benchmark.report_group_id(c_alu_b_1, "real", "individual") == benchmark.report_group_id(c_alu_b_2, "real", "individual")
    assert benchmark.report_group_id(c_alu_b_1, "real", "individual") != benchmark.report_group_id(c_other_student, "real", "individual")


def test_report_group_id_isolates_each_synthetic_candidate():
    candidates = generate_synthetic_candidates(10)
    groups = {benchmark.report_group_id(c, "synthetic") for c in candidates}
    assert len(groups) == len(candidates), "cada candidato sintetico deberia ser su propio grupo aislado"


# --- Caso dirigido: variables_10 no debe colisionar con "Variables" de OTRO informe ---


def _variables_10_like_candidate(bloque_name: str, alumno: str) -> RecommendationCandidate:
    """Candidato de nivel cuyo identificador empieza como el nombre de su
    bloque en minusculas (misma FORMA que el hallazgo real `variables_10`,
    nunca ese identificador concreto)."""
    nivel = f"{bloque_name.lower()}_test_10"
    return RecommendationCandidate(
        candidate_id=f"nivel:{nivel}", alcance="nivel", entidad=nivel, identificador_tecnico=nivel,
        estado="superado", evidencia_principal="4 intentos hasta superarlo", referencia_comparacion=None,
        motivo_seleccion="m", clasificacion="consolidación",
        acciones_permitidas=("comparar el primer intento con la solución final",),
        finalidad_observable="comprobar qué cambio permitió alcanzar la solución",
        inferencias_prohibidas=(), valor_numerico=4.0, bloque=bloque_name, alumno=alumno,
    )


def _bloque_candidate(bloque_name: str) -> RecommendationCandidate:
    return RecommendationCandidate(
        candidate_id=f"bloque:{bloque_name}", alcance="bloque", entidad=bloque_name, identificador_tecnico=None,
        estado=None, evidencia_principal="mediana de 2 intentos por nivel", referencia_comparacion=None,
        motivo_seleccion="m", clasificacion="revisión prioritaria",
        acciones_permitidas=("seleccionar uno de los niveles de este bloque con más repetición de intentos",),
        finalidad_observable="observar en qué paso concreto aparecen las dudas del grupo en este bloque",
        inferencias_prohibidas=(), valor_numerico=2.0, bloque=bloque_name, alumno=None,
    )


def test_nivel_like_variables_10_does_not_collide_with_bloque_of_a_different_report(monkeypatch, tmp_path):
    """Reproduce, con identificadores sinteticos, el hallazgo real de
    `variables_10`: un candidato real de nivel (`bloque_test_10`) y un
    candidato de bloque del mismo nombre (`bloque_test`) que pertenece a un
    informe DISTINTO no deben colisionar tras la correccion.
    """
    nivel_candidate = _variables_10_like_candidate("Variables", "DirStudent01")
    bloque_candidate_other_report = _bloque_candidate("Variables")

    texto = (
        "Revisar con DirStudent01 el nivel variables_test_10, superado tras 4 intentos, y comparar el "
        "primer intento con la solución final para comprobar qué cambio permitió alcanzar la solución."
    )

    def fake_generate(prompt, model, url, timeout, num_predict=None, keep_alive=None, response_format=None, num_ctx=None):
        return _as_json(texto)

    monkeypatch.setattr(app, "generate_with_ollama", fake_generate)

    candidates = [nivel_candidate, bloque_candidate_other_report]
    origins = ["real", "real"]
    shapes = ["nivel_individual_consolidacion", "bloque_global"]
    report_groups = [
        benchmark.report_group_id(nivel_candidate, "real", "individual"),
        "real:global",  # informe DISTINTO: candidato de bloque, no del alumno DirStudent01
    ]
    assert report_groups[0] != report_groups[1]

    records = benchmark.run_benchmark(
        candidates, origins, shapes, report_groups, model="fake-model", timeout=(1, 1),
        runtime_config=_FAKE_RUNTIME_CONFIG, jsonl_path=tmp_path / "run.jsonl",
    )
    nivel_record = next(r for r in records if r["candidate_id"] == nivel_candidate.candidate_id)
    assert not nivel_record["fallback_used"], (
        "un candidato de nivel prefijado como un bloque no debe caer en fallback por la sola presencia de "
        "un candidato de ese bloque en OTRO informe del mismo lote"
    )
    assert nivel_record["procedencia"] == "ollama_intento_1"


def test_nivel_like_variables_10_still_detects_real_cross_mention_in_the_same_report(monkeypatch, tmp_path):
    """La misma pareja de candidatos, pero en el MISMO informe: aqui SI debe
    seguir detectandose la mencion cruzada real (no se ha perdido cobertura,
    solo se ha acotado el falso positivo entre informes distintos)."""
    nivel_candidate = _variables_10_like_candidate("Variables", "DirStudent02")
    bloque_candidate_same_report = _bloque_candidate("Variables")

    texto = (
        "Revisar con DirStudent02 el nivel variables_test_10, superado tras 4 intentos, y comparar el "
        "primer intento con la solución final para comprobar qué cambio permitió alcanzar la solución."
    )

    def fake_generate(prompt, model, url, timeout, num_predict=None, keep_alive=None, response_format=None, num_ctx=None):
        return _as_json(texto)

    monkeypatch.setattr(app, "generate_with_ollama", fake_generate)

    same_group = benchmark.report_group_id(nivel_candidate, "real", "individual")
    candidates = [nivel_candidate, bloque_candidate_same_report]
    origins = ["real", "real"]
    shapes = ["nivel_individual_consolidacion", "bloque_individual"]
    report_groups = [same_group, same_group]

    records = benchmark.run_benchmark(
        candidates, origins, shapes, report_groups, model="fake-model", timeout=(1, 1),
        runtime_config=_FAKE_RUNTIME_CONFIG, jsonl_path=tmp_path / "run.jsonl",
    )
    nivel_record = next(r for r in records if r["candidate_id"] == nivel_candidate.candidate_id)
    assert nivel_record["fallback_used"], "dentro del MISMO informe, la mencion cruzada real debe seguir detectandose"


# --- Bateria dirigida offline (--only directed) ---


def test_directed_battery_covers_all_six_required_categories():
    cases = generate_directed_battery_cases()
    labels = {label for _c, label, _g in cases}
    required_substrings = (
        "alumno_solo",
        "bloque_individual",
        "nivel_individual",
        "nivel_vs_bloque",
        "singular",
        "plural",
        "nombres_parecidos",
    )
    for required in required_substrings:
        assert any(required in label for label in labels), f"falta la categoria '{required}' en la bateria dirigida"


def test_directed_battery_has_unique_candidate_ids():
    cases = generate_directed_battery_cases()
    ids = [c.candidate_id for c, _l, _g in cases]
    assert len(ids) == len(set(ids))


def test_directed_battery_nivel_vs_bloque_pair_has_matching_and_distinct_groups():
    cases = generate_directed_battery_cases()
    distintos = [(c, g) for c, label, g in cases if label == "nivel_vs_bloque_informes_distintos"]
    mismo = [(c, g) for c, label, g in cases if label == "nivel_vs_bloque_mismo_informe"]
    assert len(distintos) == 2 and distintos[0][1] != distintos[1][1]
    assert len(mismo) == 2 and mismo[0][1] == mismo[1][1]


def test_directed_battery_never_hardcodes_a_real_identifier():
    source = inspect.getsource(generate_directed_battery_cases)
    for real_id in _REAL_KNOWN_IDENTIFIERS:
        assert real_id not in source.lower()
    assert "alu_legacy01" not in source.lower()


def test_only_directed_cli_flag_runs_the_directed_battery(monkeypatch, tmp_path):
    def fake_generate(prompt, model, url, timeout, num_predict=None, keep_alive=None, response_format=None, num_ctx=None):
        return "texto no valido, provoca fallback"

    monkeypatch.setattr(app, "generate_with_ollama", fake_generate)
    exit_code = benchmark.main(
        ["--only", "directed", "--run-dir", str(tmp_path), "--timeout-connect", "1", "--timeout-read", "1", "--model", "fake-directed"]
    )
    assert exit_code == 0
    jsonl_files = list(tmp_path.glob("*.jsonl"))
    assert len(jsonl_files) == 1
    records = benchmark.load_records_from_jsonl(jsonl_files[0])
    expected_count = len(generate_directed_battery_cases())
    assert len(records) == expected_count
    assert all(r["origin"] == "directed" for r in records)
