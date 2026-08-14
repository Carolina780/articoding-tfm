"""Tests de la generación INDEPENDIENTE de una recomendación por

`RecommendationCandidate` (corrección definitiva, P6, tercera ronda): una
llamada a Ollama por candidato, validación completa contra ese único
candidato (`find_individual_recommendation_violations`), un único reintento
correctivo y respaldo determinista solo para el candidato que falle dos
veces. Un fallo aislado nunca descarta las recomendaciones ya válidas de los
demás candidatos ni sustituye el informe entero.
"""

from __future__ import annotations

import inspect
import json
from unittest import mock

import app
from src.xapi_report import (
    RecommendationCandidate,
    build_prompt_recomendacion_individual,
    build_prompt_recomendacion_reescritura,
    find_individual_recommendation_violations,
    find_rewrite_violations,
)


def _as_json(texto: str) -> str:
    """Envuelve un texto en el JSON `{"recomendacion": "..."}` que espera

    la reescritura controlada (`extract_rewrite_recomendacion`): desde la
    integración de esta estrategia, la respuesta cruda de Ollama simulada
    en los tests debe ser JSON, igual que en producción.
    """
    return json.dumps({"recomendacion": texto})


def _make_candidate(
    entidad: str = "basic_operators_1",
    alcance: str = "nivel",
    bloque: str | None = "Operadores",
    alumno: str | None = None,
    estado: str | None = None,
    clasificacion: str = "revisión prioritaria",
    acciones: tuple[str, ...] = ("resolver el nivel en clase paso a paso", "comparar dos soluciones reales para identificar en qué se diferencian"),
    finalidad: str = "comprobar si el grupo reduce el número de intentos en niveles similares posteriores",
    valor_numerico: float | None = 2.0,
    evidencia: str = "mediana de 2 intentos entre los alumnos que lo intentaron",
    inferencias_prohibidas: tuple[str, ...] = ("afirmar una causa concreta",),
) -> RecommendationCandidate:
    return RecommendationCandidate(
        candidate_id=f"{alcance}:{entidad}",
        alcance=alcance,
        entidad=entidad,
        identificador_tecnico=entidad if alcance == "nivel" else None,
        estado=estado,
        evidencia_principal=evidencia,
        referencia_comparacion="mediana del grupo: 1,5 intentos",
        motivo_seleccion="repetición de intentos por encima de la referencia del grupo",
        clasificacion=clasificacion,
        acciones_permitidas=acciones,
        finalidad_observable=finalidad,
        inferencias_prohibidas=inferencias_prohibidas,
        valor_numerico=valor_numerico,
        bloque=bloque,
        alumno=alumno,
    )


_VALID_TEXT = (
    "Resolver el nivel basic_operators_1 en clase paso a paso, dado que presenta una mediana "
    "de 2 intentos frente a la mediana del grupo de 1,5 intentos, con el fin de comprobar si "
    "el grupo reduce el número de intentos en niveles similares posteriores."
)


# --- 1. Generación independiente por candidato ---


def test_generates_one_ollama_call_per_candidate():
    candidates = [
        _make_candidate(entidad="basic_operators_1"),
        _make_candidate(entidad="basic_operators_2"),
        _make_candidate(entidad="basic_operators_3"),
    ]
    call_count = {"n": 0}

    def fake_generate(prompt, model="x", **kwargs):
        call_count["n"] += 1
        entidad = candidates[(call_count["n"] - 1)].entidad
        return _as_json(_VALID_TEXT.replace("basic_operators_1", entidad))

    with mock.patch("app.generate_with_ollama", side_effect=fake_generate), mock.patch(
        "app.available_ram_gb", return_value=8.0
    ):
        texts, logs = app._generate_recommendations_per_candidate(candidates, model="fake", timeout=(10, 30))

    assert call_count["n"] == 3
    assert len(texts) == 3
    assert len(logs) == 3


# --- 2-3. Un fallo aislado no descarta las demás; fallback solo para ese candidato ---


def test_isolated_failure_does_not_discard_other_valid_recommendations():
    good_candidate = _make_candidate(entidad="basic_operators_1")
    bad_candidate = _make_candidate(entidad="basic_operators_9")

    def fake_generate(prompt, model="x", **kwargs):
        if "basic_operators_1" in prompt:
            return _as_json(_VALID_TEXT)
        return _as_json("Texto que nunca menciona la entidad correcta.")

    with mock.patch("app.generate_with_ollama", side_effect=fake_generate), mock.patch(
        "app.available_ram_gb", return_value=8.0
    ):
        texts, logs = app._generate_recommendations_per_candidate(
            [good_candidate, bad_candidate], model="fake", timeout=(10, 30)
        )

    assert logs[0]["procedencia"] == "ollama_intento_1"
    assert texts[0] == _VALID_TEXT
    assert logs[1]["procedencia"] == "fallback"
    assert "basic_operators_9" in texts[1]


# --- 4. Conservación del orden de los candidatos ---


def test_preserves_candidate_order_regardless_of_which_one_needed_a_retry():
    candidate_a = _make_candidate(entidad="basic_operators_1")
    candidate_b = _make_candidate(entidad="basic_operators_2")
    candidate_c = _make_candidate(entidad="basic_operators_3")
    seen_for_b = {"count": 0}

    def fake_generate(prompt, model="x", **kwargs):
        if "basic_operators_2" in prompt:
            seen_for_b["count"] += 1
            if seen_for_b["count"] == 1:
                return _as_json("Respuesta inválida sin la entidad correcta.")
            return _as_json(_VALID_TEXT.replace("basic_operators_1", "basic_operators_2"))
        entidad = "basic_operators_1" if "basic_operators_1" in prompt else "basic_operators_3"
        return _as_json(_VALID_TEXT.replace("basic_operators_1", entidad))

    with mock.patch("app.generate_with_ollama", side_effect=fake_generate), mock.patch(
        "app.available_ram_gb", return_value=8.0
    ):
        texts, logs = app._generate_recommendations_per_candidate(
            [candidate_a, candidate_b, candidate_c], model="fake", timeout=(10, 30)
        )

    assert [log["entidad"] for log in logs] == ["basic_operators_1", "basic_operators_2", "basic_operators_3"]
    assert "basic_operators_1" in texts[0]
    assert "basic_operators_2" in texts[1]
    assert "basic_operators_3" in texts[2]
    assert logs[1]["procedencia"] == "ollama_intento_2"


# --- 5. Conservación literal de la recomendación válida ---


def test_valid_recommendation_is_kept_verbatim():
    candidate = _make_candidate(entidad="basic_operators_1")

    with mock.patch("app.generate_with_ollama", return_value=_as_json(_VALID_TEXT)), mock.patch(
        "app.available_ram_gb", return_value=8.0
    ):
        texts, logs = app._generate_recommendations_per_candidate([candidate], model="fake", timeout=(10, 30))

    assert texts[0] == _VALID_TEXT
    assert logs[0]["intento_1_texto"] == _VALID_TEXT


# --- 6-7. Identificador/alumno exacto, sensible a mayúsculas y minúsculas ---


def test_exact_case_sensitive_identifier_is_required():
    candidate = _make_candidate(entidad="basic_operators_1", alumno="alu_a")
    texto_correcto = "Revisar con alu_a el nivel basic_operators_1 para comprobar su avance registrado."
    texto_incorrecto = "Revisar con alu_a el nivel Basic_Operators_1 para comprobar su avance registrado."
    assert find_individual_recommendation_violations(texto_correcto, candidate) == [] or not any(
        i["motivo"] == "identificador_no_literal"
        for i in find_individual_recommendation_violations(texto_correcto, candidate)
    )
    assert any(
        i["motivo"] == "identificador_no_literal"
        for i in find_individual_recommendation_violations(texto_incorrecto, candidate)
    )


def test_rejects_alu_a_capitalized_when_entity_is_lowercase_alu_a():
    candidate = _make_candidate(entidad="conditionals_9", alumno="alu_a", estado="superado", clasificacion="consolidación")
    texto = "Revisar con Alu_a el nivel conditionals_9, superado tras 2 intentos, comparando el primer intento con la solución final para comprobar qué cambio permitió alcanzar la solución."
    incidencias = find_individual_recommendation_violations(texto, candidate)
    assert any(i["motivo"] == "alumno_no_literal" for i in incidencias)


# --- 8. Rechazo de "necesita un ajuste en su comprensión" ---


def test_rejects_unjustified_comprehension_inference():
    candidate = _make_candidate(entidad="conditionals_9", alumno="alu_a", estado="superado", clasificacion="consolidación", valor_numerico=7.0)
    texto = (
        "Revisar con alu_a el nivel conditionals_9, dado que ha requerido 7 intentos, lo que "
        "sugiere que necesita un ajuste en su comprensión de las estructuras condicionales."
    )
    incidencias = find_individual_recommendation_violations(texto, candidate)
    assert any(i["motivo"] == "causa_no_evidenciada" for i in incidencias)


# --- 9. Rechazo de "identificar las causas" ---


def test_rejects_identificar_las_causas():
    candidate = _make_candidate(entidad="types_6", alumno="alu_b", estado="intentado y no superado", valor_numerico=1.0)
    texto = "Revisar con alu_b el nivel types_6 para identificar las causas de que no lo haya superado."
    incidencias = find_individual_recommendation_violations(texto, candidate)
    assert any(i["motivo"] == "causa_no_evidenciada" for i in incidencias)


# --- 10. Rechazo de "Entidad obligatoria" ---


def test_rejects_entidad_obligatoria_label():
    candidate = _make_candidate(entidad="basic_operators_1")
    texto = "Desarrollar la entidad obligatoria basic_operators_1 requiere una revisión en clase."
    incidencias = find_individual_recommendation_violations(texto, candidate)
    assert any(i["motivo"] == "texto_metalinguistico" for i in incidencias)


# --- 11. Rechazo de texto metalingüístico ---


def test_rejects_metalinguistic_text_about_the_candidate():
    candidate = _make_candidate(entidad="basic_operators_1")
    texto = "Redactar una recomendación basada en el candidato proporcionado sobre basic_operators_1."
    incidencias = find_individual_recommendation_violations(texto, candidate)
    assert any(i["motivo"] == "texto_metalinguistico" for i in incidencias)


# --- 12. Rechazo de primera persona ---


def test_rejects_first_person_gerund():
    candidate = _make_candidate(entidad="Condicionales", alcance="bloque", bloque="Condicionales")
    texto = (
        "Seleccionar un nivel del bloque Condicionales, deteniéndome después de cada paso para "
        "observar las dudas del grupo."
    )
    incidencias = find_individual_recommendation_violations(texto, candidate)
    assert any(i["motivo"] == "primera_persona" for i in incidencias)


def test_rejects_first_person_verb():
    candidate = _make_candidate(entidad="basic_operators_1")
    texto = "Propongo revisar el nivel basic_operators_1 para comprobar el avance registrado del grupo."
    incidencias = find_individual_recommendation_violations(texto, candidate)
    assert any(i["motivo"] == "primera_persona" for i in incidencias)


# --- 13-15. Evidencia, acción y finalidad obligatorias ---


def test_rejects_recommendation_without_evidence():
    candidate = _make_candidate(entidad="types_6", alumno="alu_b", estado="intentado y no superado", valor_numerico=1.0)
    texto = "Revisar con alu_b el nivel types_6 y proponer una actividad de repaso general."
    incidencias = find_individual_recommendation_violations(texto, candidate)
    assert any(i["motivo"] == "evidencia_ausente" for i in incidencias)


def test_rejects_recommendation_without_concrete_action():
    candidate = _make_candidate(entidad="basic_operators_1")
    texto = "Analizar basic_operators_1 con el grupo para comprobar si reduce el número de intentos en niveles similares posteriores."
    incidencias = find_individual_recommendation_violations(texto, candidate)
    assert any(i["motivo"] == "accion_no_concreta" for i in incidencias)


def test_rejects_recommendation_without_observable_purpose():
    candidate = _make_candidate(entidad="basic_operators_1")
    texto = "Resolver el nivel basic_operators_1 en clase paso a paso para mejorar la comprensión general."
    incidencias = find_individual_recommendation_violations(texto, candidate)
    assert any(i["motivo"] == "finalidad_no_observable" for i in incidencias)


# --- 16-17. Aceptación de acción/finalidad semánticamente equivalentes ---


def test_accepts_semantically_equivalent_action_phrasing():
    candidate = _make_candidate(
        entidad="types_6", alumno="alu_b", estado="intentado y no superado", valor_numerico=1.0,
        acciones=("pedir al alumno que explique el procedimiento seguido", "revisar el intento registrado"),
        finalidad="observar hasta qué paso puede avanzar sin ayuda",
    )
    texto = (
        "Revisar con alu_b el intento registrado en el nivel types_6, con el fin de observar "
        "hasta qué paso puede avanzar sin ayuda."
    )
    incidencias = find_individual_recommendation_violations(texto, candidate)
    assert not any(i["motivo"] == "accion_no_concreta" for i in incidencias)


def test_accepts_semantically_equivalent_finalidad_phrasing():
    candidate = _make_candidate(
        entidad="conditionals_9", alumno="alu_a", estado="superado", clasificacion="consolidación", valor_numerico=7.0,
        finalidad="comprobar qué cambio permitió alcanzar la solución",
    )
    texto = (
        "Revisar con alu_a el nivel conditionals_9, superado tras 7 intentos, comparando el "
        "primer intento con la solución final para comprobar qué modificación permitió "
        "alcanzar la solución del ejercicio."
    )
    incidencias = find_individual_recommendation_violations(texto, candidate)
    assert not any(i["motivo"] == "finalidad_no_observable" for i in incidencias)


# --- 18-20. Tipos de candidato: nivel pendiente, consolidación, bloque ---


def test_pending_level_with_one_attempt_validates_correctly():
    candidate = _make_candidate(
        entidad="types_6", alumno="alu_b", estado="intentado y no superado", valor_numerico=1.0,
        evidencia="1 intento registrado", finalidad="observar hasta qué paso puede avanzar sin ayuda",
    )
    prompt = build_prompt_recomendacion_individual(candidate)
    assert '"nivel types_6"' in prompt
    assert '"alu_b"' in prompt
    texto = "Revisar con alu_b el nivel types_6 (1 intento registrado) para observar hasta qué paso puede avanzar sin ayuda."
    incidencias = find_individual_recommendation_violations(texto, candidate)
    assert incidencias == []


def test_level_passed_after_several_attempts_validates_correctly():
    candidate = _make_candidate(
        entidad="conditionals_9", alumno="alu_a", estado="superado", clasificacion="consolidación", valor_numerico=7.0,
        acciones=("comparar el primer intento con la solución final",),
        finalidad="comprobar qué cambio permitió alcanzar la solución",
    )
    texto = (
        "Revisar con alu_a el nivel conditionals_9, superado tras 7 intentos, comparando el "
        "primer intento con la solución final para comprobar qué cambio permitió alcanzar la solución."
    )
    incidencias = find_individual_recommendation_violations(texto, candidate)
    assert incidencias == []


def test_block_with_repetition_above_reference_validates_correctly():
    candidate = _make_candidate(
        entidad="Condicionales", alcance="bloque", bloque="Condicionales", valor_numerico=3.0,
        evidencia="mediana de 3 intentos por nivel",
        acciones=("seleccionar uno de los niveles de este bloque con más repetición de intentos y realizar una resolución guiada en clase",),
        finalidad="observar en qué paso concreto aparecen las dudas del grupo en este bloque",
    )
    prompt = build_prompt_recomendacion_individual(candidate)
    assert '"bloque Condicionales"' in prompt
    texto = (
        "Seleccionar uno de los niveles del bloque Condicionales con una mediana de 3 intentos "
        "y realizar una resolución guiada en clase, con el fin de observar en qué paso concreto "
        "aparecen las dudas del grupo."
    )
    incidencias = find_individual_recommendation_violations(texto, candidate)
    assert incidencias == []


# --- 20b. Punto ciego corregido: variantes de "llamar nivel a un bloque"
# con comillas, contracción "del" y conectores "correspondiente/asociado al" ---


def test_rejects_nivel_de_bloque_variant():
    candidate = _make_candidate(entidad="Condicionales", alcance="bloque", bloque="Condicionales", valor_numerico=3.0)
    texto = (
        "Observar en qué paso concreto aparecen las dudas del grupo en el nivel de bloque "
        "Condicionales con mediana de 3 intentos."
    )
    incidencias = find_individual_recommendation_violations(texto, candidate)
    assert any(i["motivo"] == "bloque_llamado_nivel" for i in incidencias)


def test_rejects_nivel_del_bloque_variant_without_indefinite_article():
    candidate = _make_candidate(entidad="Condicionales", alcance="bloque", bloque="Condicionales", valor_numerico=3.0)
    texto = (
        "Observar en qué paso concreto aparecen las dudas del grupo en el nivel del bloque "
        "Condicionales con mediana de 3 intentos."
    )
    incidencias = find_individual_recommendation_violations(texto, candidate)
    assert any(i["motivo"] == "bloque_llamado_nivel" for i in incidencias)


def test_rejects_nivel_de_bloque_with_straight_double_quotes():
    candidate = _make_candidate(entidad="Condicionales", alcance="bloque", bloque="Condicionales", valor_numerico=3.0)
    texto = (
        'Observar en qué paso concreto aparecen las dudas del grupo en el nivel de "bloque '
        'Condicionales" con mediana de 3 intentos.'
    )
    incidencias = find_individual_recommendation_violations(texto, candidate)
    assert any(i["motivo"] == "bloque_llamado_nivel" for i in incidencias)


def test_rejects_nivel_de_bloque_with_straight_single_quotes():
    candidate = _make_candidate(entidad="Condicionales", alcance="bloque", bloque="Condicionales", valor_numerico=3.0)
    texto = (
        "Observar en qué paso concreto aparecen las dudas del grupo en el nivel de 'bloque "
        "Condicionales' con mediana de 3 intentos."
    )
    incidencias = find_individual_recommendation_violations(texto, candidate)
    assert any(i["motivo"] == "bloque_llamado_nivel" for i in incidencias)


def test_rejects_nivel_de_bloque_with_typographic_quotes():
    candidate = _make_candidate(entidad="Condicionales", alcance="bloque", bloque="Condicionales", valor_numerico=3.0)
    texto = (
        "Observar en qué paso concreto aparecen las dudas del grupo en el nivel de “bloque "
        "Condicionales” con mediana de 3 intentos."
    )
    incidencias = find_individual_recommendation_violations(texto, candidate)
    assert any(i["motivo"] == "bloque_llamado_nivel" for i in incidencias)


def test_rejects_nivel_correspondiente_al_bloque_variant():
    candidate = _make_candidate(entidad="Condicionales", alcance="bloque", bloque="Condicionales", valor_numerico=3.0)
    texto = (
        "Observar en qué paso concreto aparecen las dudas del grupo en el nivel correspondiente "
        "al bloque Condicionales con mediana de 3 intentos."
    )
    incidencias = find_individual_recommendation_violations(texto, candidate)
    assert any(i["motivo"] == "bloque_llamado_nivel" for i in incidencias)


def test_rejects_nivel_asociado_al_bloque_variant():
    candidate = _make_candidate(entidad="Condicionales", alcance="bloque", bloque="Condicionales", valor_numerico=3.0)
    texto = (
        "Observar en qué paso concreto aparecen las dudas del grupo en el nivel asociado al "
        "bloque Condicionales con mediana de 3 intentos."
    )
    incidencias = find_individual_recommendation_violations(texto, candidate)
    assert any(i["motivo"] == "bloque_llamado_nivel" for i in incidencias)


def test_accepts_un_nivel_del_bloque_singular_correct_phrasing():
    candidate = _make_candidate(
        entidad="Condicionales", alcance="bloque", bloque="Condicionales", valor_numerico=3.0,
        evidencia="mediana de 3 intentos por nivel",
        acciones=("seleccionar un nivel del bloque con más repetición de intentos y realizar una resolución guiada en clase",),
        finalidad="observar en qué paso concreto aparecen las dudas del grupo en este bloque",
    )
    texto = (
        "Seleccionar un nivel del bloque Condicionales con más repetición de intentos y "
        "realizar una resolución guiada en clase, con el fin de observar en qué paso concreto "
        "aparecen las dudas del grupo."
    )
    incidencias = find_individual_recommendation_violations(texto, candidate)
    assert not any(i["motivo"] == "bloque_llamado_nivel" for i in incidencias)


def test_accepts_uno_de_los_niveles_del_bloque_plural_correct_phrasing():
    candidate = _make_candidate(
        entidad="Condicionales", alcance="bloque", bloque="Condicionales", valor_numerico=3.0,
        evidencia="mediana de 3 intentos por nivel",
        acciones=("seleccionar uno de los niveles de este bloque con más repetición de intentos y realizar una resolución guiada en clase",),
        finalidad="observar en qué paso concreto aparecen las dudas del grupo en este bloque",
    )
    texto = (
        "Seleccionar uno de los niveles del bloque Condicionales con una mediana de 3 intentos "
        "y realizar una resolución guiada en clase, con el fin de observar en qué paso concreto "
        "aparecen las dudas del grupo."
    )
    incidencias = find_individual_recommendation_violations(texto, candidate)
    assert not any(i["motivo"] == "bloque_llamado_nivel" for i in incidencias)


def test_bloque_llamado_nivel_variants_are_dynamic_across_all_canonical_blocks():
    from src.xapi_report import _CANONICAL_BLOCKS

    for bloque_nombre in _CANONICAL_BLOCKS:
        candidate = _make_candidate(entidad=bloque_nombre, alcance="bloque", bloque=bloque_nombre, valor_numerico=3.0)
        texto_incorrecto = (
            f"Observar en qué paso concreto aparecen las dudas del grupo en el nivel del bloque "
            f"{bloque_nombre} con mediana de 3 intentos."
        )
        incidencias = find_individual_recommendation_violations(texto_incorrecto, candidate)
        assert any(i["motivo"] == "bloque_llamado_nivel" for i in incidencias), bloque_nombre

        texto_correcto = f"Seleccionar un nivel del bloque {bloque_nombre} con más repetición de intentos."
        incidencias_correctas = find_individual_recommendation_violations(texto_correcto, candidate)
        assert not any(i["motivo"] == "bloque_llamado_nivel" for i in incidencias_correctas), bloque_nombre


# --- 21. Ensamblaje mixto Ollama + fallback ---


def test_mixed_assembly_shows_both_ollama_and_fallback_recommendations_without_technical_details():
    good_candidate = _make_candidate(entidad="basic_operators_1")
    bad_candidate = _make_candidate(entidad="basic_operators_9")

    def fake_generate(prompt, model="x", **kwargs):
        if "basic_operators_1" in prompt:
            return _as_json(_VALID_TEXT)
        return _as_json("Respuesta que nunca menciona la entidad correcta ni una acción concreta.")

    with mock.patch("app.generate_with_ollama", side_effect=fake_generate), mock.patch(
        "app.available_ram_gb", return_value=8.0
    ):
        texts, logs = app._generate_recommendations_per_candidate(
            [good_candidate, bad_candidate], model="fake", timeout=(10, 30)
        )

    body = "\n".join(f"{i}. {texto}" for i, texto in enumerate(texts, start=1))
    assert "1. " in body and "2. " in body
    assert "Evidencia:" not in body
    assert "Acción:" not in body
    assert "procedencia" not in body.lower()
    assert "intento" not in body.lower().split(".")[0]  # sin metadatos de intentos en el propio texto mostrado


# --- 22. Mensaje docente correcto cuando existe fallback parcial ---


def test_generation_status_is_warning_when_partial_fallback_is_true():
    class FakeReport:
        llm_used = True
        partial_fallback = True

    assert app.generation_status_level(FakeReport()) == "warning"


def test_generation_status_is_success_when_no_fallback_at_all():
    class FakeReport:
        llm_used = True
        partial_fallback = False

    assert app.generation_status_level(FakeReport()) == "success"


# --- 23. Adaptación a nuevos alumnos y niveles ---


def test_validator_adapts_to_brand_new_student_and_level_ids():
    candidate = _make_candidate(
        entidad="brand_new_level_77", alumno="new_student_zz", estado="intentado y no superado", valor_numerico=1.0,
        evidencia="1 intento registrado", finalidad="observar hasta qué paso puede avanzar sin ayuda",
    )
    texto = (
        "Revisar con new_student_zz el nivel brand_new_level_77 (1 intento registrado) para "
        "observar hasta qué paso puede avanzar sin ayuda."
    )
    incidencias = find_individual_recommendation_violations(texto, candidate)
    assert incidencias == []


# --- 24. Ausencia de hardcodeo ---


def test_no_hardcoded_dataset_identifiers_in_new_production_code():
    forbidden_tokens = ("alu_a", "alu_b", "alu_c", "alu_d", "alu_e", "alu_f", "alu_g", "alu_h")
    from src.xapi_report import _mandatory_entity_prompt_text

    combined = "\n".join(
        [
            inspect.getsource(build_prompt_recomendacion_individual),
            inspect.getsource(build_prompt_recomendacion_reescritura),
            inspect.getsource(_mandatory_entity_prompt_text),
            inspect.getsource(find_individual_recommendation_violations),
            inspect.getsource(find_rewrite_violations),
            inspect.getsource(app._generate_recommendation_for_candidate),
            inspect.getsource(app._generate_recommendations_per_candidate),
        ]
    ).lower()
    for token in forbidden_tokens:
        assert token not in combined, f"identificador real hardcodeado: {token}"


# --- 25. Seguridad de memoria: umbral y motivo de respaldo ---


def test_generation_stops_to_fallback_when_local_memory_is_below_safety_threshold():
    candidate = _make_candidate(entidad="basic_operators_1")
    with mock.patch("app.generate_with_ollama", return_value=_as_json(_VALID_TEXT)) as mocked_generate, mock.patch(
        "app.available_ram_gb", return_value=1.0
    ):
        texto, log = app._generate_recommendation_for_candidate(candidate, model="fake", timeout=(10, 30))

    assert log["procedencia"] == "fallback"
    assert log["motivo_fallback"] == "insufficient_local_memory"
    mocked_generate.assert_not_called()


def test_remote_server_is_not_blocked_by_local_memory():
    from src.ollama_runtime import OllamaRuntimeConfig

    candidate = _make_candidate(entidad="basic_operators_1")
    remote_config = OllamaRuntimeConfig(
        model="fake", base_url="http://192.0.2.10:11434", min_available_ram_gb=6.0, keep_alive=0,
    )
    with mock.patch("app.generate_with_ollama", return_value=_as_json(_VALID_TEXT)) as mocked_generate, mock.patch(
        "app.available_ram_gb", return_value=0.1
    ):
        texto, log = app._generate_recommendation_for_candidate(
            candidate, model="fake", timeout=(10, 30), runtime_config=remote_config,
        )

    assert log["procedencia"] == "ollama_intento_1"
    mocked_generate.assert_called_once()
