"""Tests de la estrategia de reescritura controlada (cierre de producción).

Cubre la representación dinámica de conteos unitarios (`_unit_count_facts`),
el prompt de reescritura (`build_prompt_recomendacion_reescritura`), la
extracción y validación del JSON devuelto por Ollama
(`extract_rewrite_recomendacion`, `find_rewrite_violations`), y la
integración completa en `app._generate_recommendation_for_candidate`: hasta
tres intentos, salida JSON estructurada, y que el texto final mostrado sea
siempre la respuesta íntegra de Ollama cuando se acepta (nunca un ensamblaje
posterior de fragmentos).
"""

from __future__ import annotations

import json
from unittest import mock

import app
from src.ollama_runtime import OllamaRuntimeConfig
from src.xapi_report import (
    OllamaGenerateError,
    RecommendationCandidate,
    _entity_type_contradiction_for_alumno,
    _mandatory_entity_prompt_text,
    _render_candidate_fallback_sentence,
    _unit_count_facts,
    build_prompt_recomendacion_reescritura,
    extract_rewrite_recomendacion,
    find_individual_recommendation_violations,
    find_rewrite_violations,
)


def _make_candidate(
    entidad: str = "basic_operators_1",
    alcance: str = "nivel",
    bloque: str | None = "Operadores",
    alumno: str | None = None,
    estado: str | None = None,
    acciones: tuple[str, ...] = (
        "resolver el nivel en clase paso a paso",
        "comparar dos soluciones reales para identificar en qué se diferencian",
    ),
    finalidad: str = "comprobar si el grupo reduce el número de intentos en niveles similares posteriores",
    valor_numerico: float | None = 2.0,
    evidencia: str = "mediana de 2 intentos entre los alumnos que lo intentaron",
    referencia: str = "mediana del grupo: 1,5 intentos",
) -> RecommendationCandidate:
    return RecommendationCandidate(
        candidate_id=f"{alcance}:{entidad}",
        alcance=alcance,
        entidad=entidad,
        identificador_tecnico=entidad if alcance == "nivel" else None,
        estado=estado,
        evidencia_principal=evidencia,
        referencia_comparacion=referencia,
        motivo_seleccion="repetición de intentos por encima de la referencia del grupo",
        clasificacion="revisión prioritaria",
        acciones_permitidas=acciones,
        finalidad_observable=finalidad,
        inferencias_prohibidas=("afirmar una causa concreta",),
        valor_numerico=valor_numerico,
        bloque=bloque,
        alumno=alumno,
    )


def _as_json(texto: str) -> str:
    return json.dumps({"recomendacion": texto})


# --- 1. Representación dinámica del conteo unitario ---


def test_unit_count_facts_returns_none_for_non_unit_evidence():
    candidate = _make_candidate(evidencia="mediana de 2 intentos entre los alumnos que lo intentaron")
    assert _unit_count_facts(candidate) is None


def test_unit_count_facts_returns_none_when_evidence_has_no_leading_number():
    candidate = _make_candidate(evidencia="el alumno no ha superado este nivel todavía")
    assert _unit_count_facts(candidate) is None


def test_unit_count_facts_detects_unit_count_dynamically():
    candidate = _make_candidate(
        entidad="types_6", alumno="alu_b", estado="intentado y no superado", valor_numerico=1.0,
        evidencia="1 intento registrado",
    )
    result = _unit_count_facts(candidate)
    assert result is not None
    concepto, formas = result
    assert concepto == "intento registrado"
    assert formas == ("1 intento registrado", "un intento registrado")


def test_unit_count_facts_uses_feminine_article_for_concepts_ending_in_a():
    """La heurística de género es deliberadamente simple (termina en "a" en

    minúsculas -> "una"): no cubre todas las terminaciones femeninas del
    español (p.ej. "-dad", "-ción"), a propósito, para no convertirse en un
    analizador gramatical general.
    """
    candidate = _make_candidate(evidencia="1 nota registrada")
    concepto, formas = _unit_count_facts(candidate)
    assert formas == ("1 nota registrada", "una nota registrada")


def test_unit_count_facts_is_reusable_for_a_different_concept_without_hardcoding():
    """La regla no depende de ningún alumno, nivel o concepto concreto: cambia

    solo el texto de `evidencia_principal`, sin tocar la función. El artículo
    se decide por la terminación de la primera palabra del concepto
    ("sesión" no termina en "a" en minúsculas -> "un").
    """
    candidate = _make_candidate(evidencia="1 sesión detectada")
    concepto, formas = _unit_count_facts(candidate)
    assert concepto == "sesión detectada"
    assert formas == ("1 sesión detectada", "un sesión detectada")


def test_unit_count_facts_no_hardcoded_dataset_identifiers():
    import inspect

    source = inspect.getsource(_unit_count_facts).lower()
    for token in ("alu_b", "alu_a", "types_6", "conditionals_9"):
        assert token not in source


# --- 2. Prompt de reescritura controlada ---


def test_rewrite_prompt_includes_draft_and_entity_and_facts():
    candidate = _make_candidate()
    draft = _render_candidate_fallback_sentence(candidate)
    prompt = build_prompt_recomendacion_reescritura(candidate, draft)

    assert draft in prompt
    assert '"nivel basic_operators_1"' in prompt
    assert candidate.evidencia_principal in prompt
    assert candidate.finalidad_observable in prompt
    assert "reformúlalo" in prompt.lower() or "reformular" in prompt.lower()
    assert '{"recomendacion":' in prompt


def test_rewrite_prompt_includes_unit_count_fragment_only_when_applicable():
    unit_candidate = _make_candidate(
        entidad="types_6", alumno="alu_b", estado="intentado y no superado", valor_numerico=1.0,
        evidencia="1 intento registrado",
    )
    draft = _render_candidate_fallback_sentence(unit_candidate)
    prompt = build_prompt_recomendacion_reescritura(unit_candidate, draft)
    assert "FRAGMENTO DE EVIDENCIA OBLIGATORIO" in prompt
    assert "un intento registrado" in prompt

    regular_candidate = _make_candidate()
    draft2 = _render_candidate_fallback_sentence(regular_candidate)
    prompt2 = build_prompt_recomendacion_reescritura(regular_candidate, draft2)
    assert "FRAGMENTO DE EVIDENCIA OBLIGATORIO" not in prompt2


def test_rewrite_prompt_includes_retry_reasons_when_provided():
    candidate = _make_candidate()
    draft = _render_candidate_fallback_sentence(candidate)
    prompt = build_prompt_recomendacion_reescritura(candidate, draft, retry_reasons=["falta la cifra exacta"])
    assert "ATENCIÓN" in prompt
    assert "falta la cifra exacta" in prompt


# --- 3. Extracción del JSON ---


def test_extract_rewrite_recomendacion_accepts_valid_json():
    texto, error = extract_rewrite_recomendacion(_as_json("Resolver el nivel X paso a paso."))
    assert error is None
    assert texto == "Resolver el nivel X paso a paso."


def test_extract_rewrite_recomendacion_rejects_invalid_json():
    texto, error = extract_rewrite_recomendacion("Resolver el nivel X paso a paso.")
    assert texto is None
    assert error is not None


def test_extract_rewrite_recomendacion_rejects_extra_keys():
    texto, error = extract_rewrite_recomendacion(json.dumps({"recomendacion": "x", "nota": "y"}))
    assert texto is None
    assert "recomendacion" in error


def test_extract_rewrite_recomendacion_rejects_empty_value():
    texto, error = extract_rewrite_recomendacion(_as_json("   "))
    assert texto is None
    assert error is not None


# --- 4. Validación de la reescritura ---


def test_find_rewrite_violations_accepts_a_faithful_rewrite():
    candidate = _make_candidate()
    draft = _render_candidate_fallback_sentence(candidate)
    texto = (
        "Resolver el nivel basic_operators_1 en clase paso a paso, comparando dos soluciones "
        "reales para identificar en qué se diferencian, dado que presenta una mediana de 2 "
        "intentos frente a la mediana del grupo de 1,5 intentos, con el fin de comprobar si el "
        "grupo reduce el número de intentos en niveles similares posteriores."
    )
    assert find_rewrite_violations(texto, candidate, draft) == []


def test_find_rewrite_violations_rejects_more_than_two_sentences():
    candidate = _make_candidate()
    draft = _render_candidate_fallback_sentence(candidate)
    texto = (
        "Resolver el nivel basic_operators_1 en clase paso a paso. Presenta una mediana de 2 "
        "intentos frente a la mediana del grupo de 1,5 intentos. Con el fin de comprobar si el "
        "grupo reduce el número de intentos en niveles similares posteriores."
    )
    infracciones = find_rewrite_violations(texto, candidate, draft)
    assert any(i["motivo"] == "demasiadas_frases" for i in infracciones)


def test_find_rewrite_violations_rejects_meta_description_phrases():
    candidate = _make_candidate()
    draft = _render_candidate_fallback_sentence(candidate)
    texto = (
        "Resolver el nivel basic_operators_1 es una acción docente eficaz, dado que presenta una "
        "mediana de 2 intentos frente a la mediana del grupo de 1,5 intentos, con el fin de "
        "comprobar si el grupo reduce el número de intentos en niveles similares posteriores."
    )
    infracciones = find_rewrite_violations(texto, candidate, draft)
    assert any(i["motivo"] == "expresion_meta" for i in infracciones)


def test_find_rewrite_violations_rejects_quotes_around_identifiers():
    candidate = _make_candidate(alumno="alu_b", entidad="types_6", evidencia="1 intento registrado", valor_numerico=1.0)
    draft = _render_candidate_fallback_sentence(candidate)
    texto = (
        'Revisar el intento registrado del alumno "alu_b" en el nivel types_6, con un intento '
        "registrado, con el fin de observar hasta qué paso puede avanzar sin ayuda."
    )
    infracciones = find_rewrite_violations(texto, candidate, draft)
    assert any(i["motivo"] == "comillas_en_texto" for i in infracciones)


def test_find_rewrite_violations_rejects_omitted_figures_from_the_draft():
    candidate = _make_candidate()
    draft = _render_candidate_fallback_sentence(candidate)
    texto = (
        "Resolver el nivel basic_operators_1 en clase paso a paso, comparando dos soluciones "
        "reales para identificar en qué se diferencian, con el fin de comprobar si el grupo "
        "reduce el número de intentos en niveles similares posteriores."
    )
    infracciones = find_rewrite_violations(texto, candidate, draft)
    assert any(i["motivo"] == "cifra_omitida_del_borrador" for i in infracciones)


def test_find_rewrite_violations_accepts_digit_form_for_unit_count():
    candidate = _make_candidate(
        entidad="types_6", alumno="alu_b", estado="intentado y no superado", valor_numerico=1.0,
        evidencia="1 intento registrado", finalidad="observar hasta qué paso puede avanzar sin ayuda",
    )
    draft = _render_candidate_fallback_sentence(candidate)
    texto = (
        "Revisar con alu_b el nivel types_6, dado que se ha registrado 1 intento registrado, con "
        "el fin de observar hasta qué paso puede avanzar sin ayuda."
    )
    infracciones = find_rewrite_violations(texto, candidate, draft)
    assert not any(i["motivo"] in ("cifra_omitida_del_borrador", "cantidad_unitaria_no_explicita") for i in infracciones)


def test_find_rewrite_violations_accepts_word_form_for_unit_count():
    candidate = _make_candidate(
        entidad="types_6", alumno="alu_b", estado="intentado y no superado", valor_numerico=1.0,
        evidencia="1 intento registrado", finalidad="observar hasta qué paso puede avanzar sin ayuda",
    )
    draft = _render_candidate_fallback_sentence(candidate)
    texto = (
        "Revisar con alu_b el nivel types_6, dado que ha realizado un intento registrado, con el "
        "fin de observar hasta qué paso puede avanzar sin ayuda."
    )
    infracciones = find_rewrite_violations(texto, candidate, draft)
    assert not any(i["motivo"] in ("cifra_omitida_del_borrador", "cantidad_unitaria_no_explicita") for i in infracciones)


def test_find_rewrite_violations_rejects_implicit_unit_count():
    """"el intento registrado" NO expresa la cantidad de forma explícita: debe rechazarse,

    tal como confirmó la evaluación con qwen2.5:32b-instruct.
    """
    candidate = _make_candidate(
        entidad="types_6", alumno="alu_b", estado="intentado y no superado", valor_numerico=1.0,
        evidencia="1 intento registrado", finalidad="observar hasta qué paso puede avanzar sin ayuda",
    )
    draft = _render_candidate_fallback_sentence(candidate)
    texto = (
        "Revisar el progreso del alumno alu_b en el nivel types_6, teniendo en cuenta que ha "
        "realizado el intento registrado, con el objetivo de observar hasta qué punto puede "
        "avanzar sin ayuda."
    )
    infracciones = find_rewrite_violations(texto, candidate, draft)
    assert any(i["motivo"] == "cantidad_unitaria_no_explicita" for i in infracciones)


def test_find_rewrite_violations_still_checks_entity_block_and_student_from_production_validator():
    """Reutiliza `find_individual_recommendation_violations` sin cambios: las

    comprobaciones ya existentes (entidad, bloque/nivel, alumno) siguen activas.
    """
    candidate = _make_candidate(alumno="alu_a", entidad="conditionals_9", estado="superado", valor_numerico=7.0,
                                 evidencia="7 intentos hasta superarlo", referencia="")
    draft = _render_candidate_fallback_sentence(candidate)
    texto_sin_alumno = (
        "Revisar el nivel conditionals_9 en clase, dado que se han registrado 7 intentos hasta "
        "superarlo, con el fin de comprobar qué cambio permitió alcanzar la solución."
    )
    infracciones = find_rewrite_violations(texto_sin_alumno, candidate, draft)
    assert any(i["motivo"] == "alumno_no_literal" for i in infracciones)


# --- 5. Integración completa en app.py: hasta tres intentos, JSON, sin ensamblaje posterior ---


def test_generate_recommendation_for_candidate_accepts_ollama_text_verbatim_on_first_attempt():
    candidate = _make_candidate()
    texto_ollama = (
        "Resolver el nivel basic_operators_1 en clase paso a paso, comparando dos soluciones "
        "reales para identificar en qué se diferencian, dado que presenta una mediana de 2 "
        "intentos frente a la mediana del grupo de 1,5 intentos, con el fin de comprobar si el "
        "grupo reduce el número de intentos en niveles similares posteriores."
    )
    with mock.patch("app.generate_with_ollama", return_value=_as_json(texto_ollama)) as mocked, mock.patch(
        "app.available_ram_gb", return_value=64.0
    ):
        texto, log = app._generate_recommendation_for_candidate(candidate, model="fake", timeout=(10, 30))

    mocked.assert_called_once()
    assert texto == texto_ollama
    assert log["procedencia"] == "ollama_intento_1"
    assert log["intento_1_texto"] == texto_ollama


def test_generate_recommendation_for_candidate_allows_up_to_three_attempts():
    candidate = _make_candidate()
    texto_valido = (
        "Resolver el nivel basic_operators_1 en clase paso a paso, comparando dos soluciones "
        "reales para identificar en qué se diferencian, dado que presenta una mediana de 2 "
        "intentos frente a la mediana del grupo de 1,5 intentos, con el fin de comprobar si el "
        "grupo reduce el número de intentos en niveles similares posteriores."
    )
    responses = iter([
        _as_json("Texto que nunca menciona la entidad correcta."),
        _as_json("Texto que tampoco la menciona."),
        _as_json(texto_valido),
    ])

    def fake_generate(prompt, model="x", **kwargs):
        return next(responses)

    with mock.patch("app.generate_with_ollama", side_effect=fake_generate), mock.patch(
        "app.available_ram_gb", return_value=64.0
    ):
        texto, log = app._generate_recommendation_for_candidate(candidate, model="fake", timeout=(10, 30))

    assert texto == texto_valido
    assert log["procedencia"] == "ollama_intento_3"
    assert log["intento_1_infracciones"]
    assert log["intento_2_infracciones"]
    assert log["intento_3_infracciones"] == []


def test_generate_recommendation_for_candidate_falls_back_to_draft_after_three_failed_attempts():
    candidate = _make_candidate()
    draft = _render_candidate_fallback_sentence(candidate)

    with mock.patch(
        "app.generate_with_ollama", return_value=_as_json("Texto que nunca menciona la entidad correcta.")
    ) as mocked, mock.patch("app.available_ram_gb", return_value=64.0):
        texto, log = app._generate_recommendation_for_candidate(candidate, model="fake", timeout=(10, 30))

    assert mocked.call_count == 3
    assert texto == draft
    assert log["procedencia"] == "fallback"
    assert log["motivo_fallback"] == "validation_rejected"


def test_generate_recommendation_for_candidate_never_reassembles_the_accepted_text():
    """El texto final debe ser EXACTAMENTE la cadena que Ollama devolvió (tras el

    saneamiento de formato ya existente), nunca una recombinación con el
    borrador ni con fragmentos de otros intentos.
    """
    candidate = _make_candidate()
    texto_ollama = (
        "Resolver el nivel basic_operators_1 en clase paso a paso, comparando dos soluciones "
        "reales para identificar en qué se diferencian, dado que presenta una mediana de 2 "
        "intentos frente a la mediana del grupo de 1,5 intentos, con el fin de comprobar si el "
        "grupo reduce el número de intentos en niveles similares posteriores."
    )
    draft = _render_candidate_fallback_sentence(candidate)
    assert texto_ollama != draft  # deben ser cadenas distintas para que la prueba sea significativa

    with mock.patch("app.generate_with_ollama", return_value=_as_json(texto_ollama)), mock.patch(
        "app.available_ram_gb", return_value=64.0
    ):
        texto, _ = app._generate_recommendation_for_candidate(candidate, model="fake", timeout=(10, 30))

    assert texto == texto_ollama
    assert draft not in texto or draft == texto_ollama


def test_generate_recommendation_for_candidate_sends_json_response_format():
    candidate = _make_candidate()
    captured = {}

    def fake_generate(prompt, model="x", **kwargs):
        captured.update(kwargs)
        return _as_json(
            "Resolver el nivel basic_operators_1 en clase paso a paso, comparando dos soluciones "
            "reales para identificar en qué se diferencian, dado que presenta una mediana de 2 "
            "intentos frente a la mediana del grupo de 1,5 intentos, con el fin de comprobar si "
            "el grupo reduce el número de intentos en niveles similares posteriores."
        )

    with mock.patch("app.generate_with_ollama", side_effect=fake_generate), mock.patch(
        "app.available_ram_gb", return_value=64.0
    ):
        app._generate_recommendation_for_candidate(candidate, model="fake", timeout=(10, 30))

    assert captured.get("response_format") == app._RECOMENDACION_JSON_SCHEMA
    assert captured.get("num_ctx") == app._REWRITE_NUM_CTX


# --- 6. Título de la sección: genérico para cualquier proveedor ---


def test_recommendations_heading_is_generic_for_localhost():
    config = OllamaRuntimeConfig(model="llama3:latest", base_url="http://localhost:11434", min_available_ram_gb=6.0, keep_alive=0)
    assert app._recommendations_heading(config) == "## Recomendaciones"


def test_recommendations_heading_is_generic_for_remote_server():
    """El título nunca menciona el proveedor concreto (Ollama u otro), el

    modelo, ni si el servidor es local o remoto: es idéntico para
    cualquier `runtime_config` (sección de generalización del origen).
    """
    config = OllamaRuntimeConfig(model="qwen2.5:32b-instruct", base_url="http://192.0.2.10:11434", min_available_ram_gb=6.0, keep_alive=0)
    heading = app._recommendations_heading(config)
    assert heading == "## Recomendaciones"
    assert "local" not in heading.lower()
    assert "Ollama" not in heading


# --- 7. `generate_with_ollama`: response_format y num_ctx llegan al payload ---


def test_generate_with_ollama_sends_response_format_and_num_ctx_in_payload():
    from src.xapi_report import generate_with_ollama

    captured_payloads = []

    class FakeResponse:
        def raise_for_status(self):
            return None

        def iter_lines(self, decode_unicode=True):
            yield json.dumps({"response": _as_json("Resolver el nivel X."), "done": True})

    def fake_post(url, json, timeout, stream):
        captured_payloads.append(json)
        return FakeResponse()

    schema = {"type": "object", "properties": {"recomendacion": {"type": "string"}}}
    with mock.patch("src.xapi_report.requests.post", side_effect=fake_post):
        generate_with_ollama("prompt", model="llama3:latest", response_format=schema, num_ctx=4096)

    assert captured_payloads[0]["format"] == schema
    assert captured_payloads[0]["options"]["num_ctx"] == 4096


def test_generate_with_ollama_omits_format_and_num_ctx_by_default():
    from src.xapi_report import generate_with_ollama

    captured_payloads = []

    class FakeResponse:
        def raise_for_status(self):
            return None

        def iter_lines(self, decode_unicode=True):
            yield json.dumps({"response": "Resolver el nivel X.", "done": True})

    def fake_post(url, json, timeout, stream):
        captured_payloads.append(json)
        return FakeResponse()

    with mock.patch("src.xapi_report.requests.post", side_effect=fake_post):
        generate_with_ollama("prompt", model="llama3:latest")

    assert "format" not in captured_payloads[0]
    assert "num_ctx" not in captured_payloads[0]["options"]


def _make_alumno_candidate(entidad: str = "SynTest01") -> RecommendationCandidate:
    """Candidato de `alcance == \"alumno\"` (la forma \"alumno_solo_global\"):
    el identificador ES el propio alumno; no hay nivel ni bloque asociados.
    """
    return RecommendationCandidate(
        candidate_id=f"alumno:{entidad}",
        alcance="alumno",
        entidad=entidad,
        identificador_tecnico=None,
        estado=None,
        evidencia_principal="progreso por debajo de la referencia del grupo",
        referencia_comparacion=None,
        motivo_seleccion="alumno priorizado según el criterio operativo de la señal de apoyo",
        clasificacion="revisión prioritaria",
        acciones_permitidas=(
            "revisar oralmente con el alumno un nivel reciente",
            "contrastar su estrategia con los datos disponibles",
        ),
        finalidad_observable="detectar en qué paso necesita apoyo",
        inferencias_prohibidas=("aplicar esta conclusión al grupo o a otro alumno",),
        valor_numerico=None,
        bloque=None,
        alumno=entidad,
    )


def _make_bloque_individual_candidate(entidad: str = "Bucles", alumno: str = "SynTest02") -> RecommendationCandidate:
    """Candidato de la forma \"bloque_individual\" (acción compuesta: pedir
    que identifique una mejora Y aplicarla/revisarla)."""
    return RecommendationCandidate(
        candidate_id=f"bloque:{entidad}:{alumno}",
        alcance="bloque",
        entidad=entidad,
        identificador_tecnico=None,
        estado=None,
        evidencia_principal="calidad media de 1,5 sobre 3 estrellas en este bloque",
        referencia_comparacion=f"calidad media de {alumno}: 2,0 sobre 3 estrellas",
        motivo_seleccion="bloque con calidad relativa por debajo de la propia referencia de este alumno",
        clasificacion="seguimiento",
        acciones_permitidas=(
            "revisar con el alumno una solución de este bloque",
            "pedir que identifique una mejora concreta en su código",
        ),
        finalidad_observable="comprobar si aplica la mejora identificada en un nivel posterior del mismo bloque",
        inferencias_prohibidas=("extender la revisión a otro bloque",),
        valor_numerico=1.5,
        bloque=entidad,
        alumno=alumno,
    )


# --- 8. Candidatos de alcance "alumno": el prompt no debe pedir "nivel <alumno>" ---


def test_mandatory_entity_prompt_text_for_alumno_no_longer_requires_a_nivel():
    """Regresion del hallazgo real: antes de la correccion, esta rama caia
    en el `if candidate.alumno:` generico, que exige mencionar 'y "nivel
    <clave>"' como parte de la entidad OBLIGATORIA. Ahora no debe exigirlo
    (solo debe aparecer, mas abajo, dentro de la lista de formas
    PROHIBIDAS, ver el siguiente test)."""
    candidate = _make_alumno_candidate("SynTest01")
    texto = _mandatory_entity_prompt_text(candidate)
    assert 'y "nivel SynTest01"' not in texto
    assert "el alumno" in texto
    assert "SynTest01" in texto


def test_mandatory_entity_prompt_text_for_alumno_explicitly_forbids_other_labels():
    candidate = _make_alumno_candidate("SynTest01")
    texto = _mandatory_entity_prompt_text(candidate)
    for palabra in ("nivel", "bloque", "actividad", "ejercicio"):
        assert f'"{palabra} SynTest01"' in texto, f"el prompt deberia prohibir explicitamente '{palabra} SynTest01'"


def test_mandatory_entity_prompt_text_is_dynamic_across_different_alumno_entities():
    texto_a = _mandatory_entity_prompt_text(_make_alumno_candidate("SynAlpha"))
    texto_b = _mandatory_entity_prompt_text(_make_alumno_candidate("SynBeta"))
    assert "SynAlpha" in texto_a and "SynBeta" not in texto_a
    assert "SynBeta" in texto_b and "SynAlpha" not in texto_b


def test_mandatory_entity_prompt_text_unchanged_for_bloque_and_nivel_candidates():
    """Regresion: la correccion de `alcance == \"alumno\"` no debe afectar a
    las demas ramas (bloque, nivel, alumno+nivel compuesto)."""
    bloque = _make_candidate(alcance="bloque", entidad="Condicionales", alumno=None)
    assert _mandatory_entity_prompt_text(bloque) == '"bloque Condicionales" (nunca "nivel de Condicionales")'

    nivel = _make_candidate(alcance="nivel", entidad="basic_operators_9", alumno=None)
    assert _mandatory_entity_prompt_text(nivel) == '"nivel basic_operators_9" (exactamente con esas mayúsculas/minúsculas)'

    compuesto = _make_candidate(alcance="nivel", entidad="basic_operators_9", alumno="SynTest03")
    assert "SynTest03" in _mandatory_entity_prompt_text(compuesto)
    assert "nivel basic_operators_9" in _mandatory_entity_prompt_text(compuesto)


# --- 9. Nueva comprobación: contradicción de tipo de entidad para alumnos ---


def test_entity_type_contradiction_detects_alumno_labeled_as_nivel():
    candidate = _make_alumno_candidate("SynTest01")
    texto = "Revisar oralmente el nivel SynTest01 con el alumno SynTest01, para detectar en qué paso necesita apoyo."
    resultado = _entity_type_contradiction_for_alumno(texto, candidate)
    assert resultado is not None
    assert resultado["motivo"] == "tipo_entidad_incorrecto"


def test_entity_type_contradiction_detects_alumno_labeled_as_bloque_actividad_or_ejercicio():
    candidate = _make_alumno_candidate("SynTest01")
    for palabra in ("bloque", "actividad", "ejercicio"):
        texto = f"Revisar la {palabra} SynTest01 con el alumno SynTest01, para detectar en qué paso necesita apoyo."
        resultado = _entity_type_contradiction_for_alumno(texto, candidate)
        assert resultado is not None, f"deberia detectar '{palabra} SynTest01' como contradiccion"


def test_entity_type_contradiction_does_not_flag_generic_correct_usage():
    """No debe rechazar el uso genérico y correcto de "nivel"/"bloque" sin
    atribuirlo a la entidad (la propia acción permitida de este candidato)."""
    candidate = _make_alumno_candidate("SynTest01")
    texto = "Revisar oralmente con el alumno SynTest01 un nivel reciente, para detectar en qué paso necesita apoyo."
    assert _entity_type_contradiction_for_alumno(texto, candidate) is None


def test_entity_type_contradiction_is_inert_for_non_alumno_candidates():
    """Para candidatos de alcance "bloque"/"nivel" esta comprobación nunca
    se dispara (esos casos ya los cubren `bloque_llamado_nivel`/`nivel_llamado_bloque`)."""
    nivel = _make_candidate(alcance="nivel", entidad="basic_operators_9")
    assert _entity_type_contradiction_for_alumno("cualquier texto con nivel basic_operators_9", nivel) is None


def test_find_individual_recommendation_violations_reports_tipo_entidad_incorrecto():
    candidate = _make_alumno_candidate("SynTest01")
    texto = "Revisar oralmente el nivel SynTest01 con el alumno SynTest01, para detectar en qué paso necesita apoyo."
    incidencias = find_individual_recommendation_violations(texto, candidate)
    motivos = [i["motivo"] for i in incidencias]
    assert "tipo_entidad_incorrecto" in motivos


def test_find_individual_recommendation_violations_accepts_correct_alumno_solo_text():
    candidate = _make_alumno_candidate("SynTest01")
    texto = "Revisar oralmente con el alumno SynTest01 un nivel reciente, con el fin de detectar en qué paso necesita apoyo."
    incidencias = find_individual_recommendation_violations(texto, candidate)
    assert not any(i["motivo"] == "tipo_entidad_incorrecto" for i in incidencias)


def test_find_rewrite_violations_also_reports_tipo_entidad_incorrecto():
    """`find_rewrite_violations` reutiliza `find_individual_recommendation_violations`
    sin cambios: la nueva comprobación debe propagarse automáticamente."""
    candidate = _make_alumno_candidate("SynTest01")
    draft = _render_candidate_fallback_sentence(candidate)
    texto = "Revisar oralmente el nivel SynTest01 con el alumno SynTest01, con el fin de detectar en qué paso necesita apoyo."
    incidencias = find_rewrite_violations(texto, candidate, draft)
    assert any(i["motivo"] == "tipo_entidad_incorrecto" for i in incidencias)


# --- 10. Refuerzo dinámico de la acción compuesta en "bloque_individual" ---


def test_rewrite_prompt_includes_compound_action_reinforcement_for_bloque_individual():
    candidate = _make_bloque_individual_candidate()
    draft = _render_candidate_fallback_sentence(candidate)
    prompt = build_prompt_recomendacion_reescritura(candidate, draft)
    assert "DOS partes" in prompt
    assert "identifique una mejora" in prompt


def test_rewrite_prompt_omits_compound_action_reinforcement_for_bloque_global():
    """Regresion: un candidato de bloque SIN alumno (bloque_global) no debe
    recibir el refuerzo, que solo aplica a "bloque_individual"."""
    candidate = _make_candidate(alcance="bloque", entidad="Condicionales", alumno=None)
    draft = _render_candidate_fallback_sentence(candidate)
    prompt = build_prompt_recomendacion_reescritura(candidate, draft)
    assert "DOS partes" not in prompt


def test_rewrite_prompt_omits_compound_action_reinforcement_for_nivel_candidates():
    candidate = _make_candidate(alcance="nivel", alumno="SynTest04")
    draft = _render_candidate_fallback_sentence(candidate)
    prompt = build_prompt_recomendacion_reescritura(candidate, draft)
    assert "DOS partes" not in prompt


def test_rewrite_prompt_compound_action_reinforcement_is_dynamic_not_hardcoded():
    """El refuerzo debe aparecer para CUALQUIER candidato bloque+alumno,
    sin depender de un bloque o alumno concreto."""
    for bloque, alumno in (("Bucles", "SynX"), ("Funciones", "SynY"), ("Variables", "SynZ")):
        candidate = _make_bloque_individual_candidate(entidad=bloque, alumno=alumno)
        draft = _render_candidate_fallback_sentence(candidate)
        prompt = build_prompt_recomendacion_reescritura(candidate, draft)
        assert "DOS partes" in prompt, f"deberia incluir el refuerzo para bloque={bloque} alumno={alumno}"


# --- 11. Ausencia de hardcodeo en el código nuevo ---


def test_no_hardcoded_dataset_identifiers_in_rewrite_strategy_code():
    import inspect

    forbidden_tokens = ("alu_a", "alu_b", "alu_c", "alu_d", "alu_e", "alu_f", "alu_g", "alu_h", "alu_legacy01", "variables_10")
    combined = "\n".join(
        [
            inspect.getsource(build_prompt_recomendacion_reescritura),
            inspect.getsource(find_rewrite_violations),
            inspect.getsource(find_individual_recommendation_violations),
            inspect.getsource(_unit_count_facts),
            inspect.getsource(_mandatory_entity_prompt_text),
            inspect.getsource(_entity_type_contradiction_for_alumno),
            inspect.getsource(app._generate_recommendation_for_candidate),
        ]
    ).lower()
    for token in forbidden_tokens:
        assert token not in combined, f"identificador real hardcodeado: {token}"
